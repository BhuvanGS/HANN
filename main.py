#!/usr/bin/env python3

import os
import argparse
import glob
import random
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, welch
from scipy import stats

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, classification_report

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint

# -----------------------------
# Config / Hyperparameters
# -----------------------------
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

FS = 1000  # sampling frequency (Hz). Change to your dataset's fs.
WINDOW_SIZE = 200  # samples per window
STEP_SIZE = 75     # stride
CHANNELS = 8       # number of EMG channels
PCA_COMPONENTS = 30
BATCH_SIZE = 64
EPOCHS = 10
N_SPLITS = 2

BANDPASS_LOW = 20.0
BANDPASS_HIGH = 450.0
NOTCH_FREQ = 50.0  # or 60.0 depending on mains

# -----------------------------
# Utilities: filters, normalization
# -----------------------------

def bandpass_filter(sig, fs=FS, lowcut=BANDPASS_LOW, highcut=BANDPASS_HIGH, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, sig, axis=0)


def notch_filter(sig, fs=FS, freq=NOTCH_FREQ, Q=30.0):
    # design notch at freq
    w0 = freq / (0.5 * fs)
    b, a = iirnotch(w0, Q)
    return filtfilt(b, a, sig, axis=0)


def normalize_window(win):
    # per-channel mean/std normalization
    mean = np.mean(win, axis=0, keepdims=True)
    std = np.std(win, axis=0, ddof=1, keepdims=True)
    std[std == 0] = 1.0
    return (win - mean) / std

# -----------------------------
# Feature extraction
# -----------------------------

def extract_time_features(win):
    # win: (T, C)
    rms = np.sqrt(np.mean(win ** 2, axis=0))
    mav = np.mean(np.abs(win), axis=0)
    var = np.var(win, axis=0)
    iqr = np.subtract(*np.percentile(win, [75, 25], axis=0))
    zc = np.sum(np.abs(np.diff(np.sign(win), axis=0)) > 0, axis=0).astype(float)
    # Hjorth parameters approximation per channel
    diff1 = np.diff(win, axis=0)
    diff2 = np.diff(diff1, axis=0)
    activity = np.var(win, axis=0)
    mobility = np.sqrt(np.var(diff1, axis=0) / (activity + 1e-9))
    complexity = np.sqrt(np.var(diff2, axis=0) / (np.var(diff1, axis=0) + 1e-9)) / (mobility + 1e-9)
    feats = np.concatenate([rms, mav, var, iqr, zc, mobility, complexity])
    # aggregate stats across channels
    agg = np.array([np.mean(rms), np.std(rms), np.mean(mav), np.std(mav)])
    return np.concatenate([feats, agg])


def band_powers(win, fs=FS, bands=[(20,50),(50,150),(150,300),(300,450)]):
    out = []
    T, C = win.shape
    for ch in range(C):
        f, Pxx = welch(win[:, ch], fs=fs, nperseg=min(256, T))
        total = np.trapz(Pxx, f) + 1e-9
        for (low, high) in bands:
            mask = (f >= low) & (f <= high)
            if np.any(mask):
                p = np.trapz(Pxx[mask], f[mask])
            else:
                p = 0.0
            out.append(p / total)
    return np.array(out)


def extract_features_for_window(win):
    # win: (T, C)
    tf = extract_time_features(win)
    bf = band_powers(win)
    return np.concatenate([tf, bf])

# -----------------------------
# Augmentations
# -----------------------------

def jitter(x, sigma=0.03):
    return x + np.random.normal(0, sigma, x.shape)


def scaling(x, sigma=0.1):
    factor = np.random.normal(1.0, sigma, (1, x.shape[1]))
    return x * factor


def random_crop(x, crop_pct=0.9):
    L = x.shape[0]
    newL = int(L * crop_pct)
    if newL >= L:
        return x
    start = np.random.randint(0, L - newL + 1)
    return x[start:start+newL]


def mixup(x1, y1, x2, y2, alpha=0.4):
    lam = np.random.beta(alpha, alpha)
    x = lam * x1 + (1-lam) * x2
    y = lam * y1 + (1-lam) * y2
    return x, y

# -----------------------------
# Data loading & windowing
# -----------------------------

def load_signal_files(data_dir):

    files = sorted(glob.glob(os.path.join(data_dir, '**', '*.*'), recursive=True))
    supported = [f for f in files if f.lower().endswith(('.csv', '.txt', '.tsv'))]
    data = []
    for fp in supported:
        try:
            # try tab separated first
            df = pd.read_csv(fp, sep='\t', engine='python')
        except Exception:
            try:
                df = pd.read_csv(fp)
            except Exception:
                continue
        if df.shape[1] < 2:
            continue
        cols = df.columns.tolist()
        # determine label column
        if 'label' in df.columns:
            label_col = 'label'
        else:
            label_col = cols[-1]
        subject = df['subject'].values[0] if 'subject' in df.columns else None
        # assume rest are EMG channels numeric
        emg_cols = [c for c in cols if c not in [label_col, 'subject']]
        sig = df[emg_cols].values.astype(float)
        lab = df[label_col].values[0]
        data.append((sig, lab, subject))
    return data


def window_signal(sig, label, subject=None, window_size=WINDOW_SIZE, step=STEP_SIZE, normalize=True, do_filter=True):
    # sig: (T, C)
    if do_filter:
        try:
            sig = notch_filter(sig)
        except Exception:
            pass
        try:
            sig = bandpass_filter(sig)
        except Exception:
            pass
    windows = []
    for start in range(0, sig.shape[0] - window_size + 1, step):
        win = sig[start:start+window_size]
        if normalize:
            win = normalize_window(win)
        windows.append((win.copy(), label, subject))
    return windows

# -----------------------------
# Model: Conv1D -> BiLSTM
# -----------------------------

def build_cnn_lstm(input_shape, l2=1e-4):
    inp = layers.Input(shape=input_shape)
    x = layers.Conv1D(64, kernel_size=7, padding='same', activation='relu', kernel_regularizer=regularizers.l2(l2))(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(128, kernel_size=5, padding='same', activation='relu', kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Bidirectional(layers.LSTM(128, return_sequences=False))(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Dense(64, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation='sigmoid')(x)

    model = models.Model(inp, out)
    opt = tf.keras.optimizers.Adam(learning_rate=1e-3)
    model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy', tf.keras.metrics.AUC()])
    return model

# -----------------------------
# Training & CV routines
# -----------------------------

def train_cv_cnn(X, y, groups=None, n_splits=N_SPLITS, epochs=EPOCHS, batch_size=BATCH_SIZE, out_dir='models'):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    models_list = []
    histories = []
    os.makedirs(out_dir, exist_ok=True)
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n=== Fold {fold+1}/{n_splits} ===")
        model = build_cnn_lstm(input_shape=X.shape[1:])
        ckpt_path = os.path.join(out_dir, f'best_fold_{fold}.h5')
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        early_stop = EarlyStopping(monitor='val_loss', patience=12, restore_best_weights=True)
        checkpoint = ModelCheckpoint(ckpt_path, monitor='val_loss', save_best_only=True)
        class_weights = None
        try:
            cw = compute_class_weight('balanced', classes=np.unique(y[tr_idx]), y=y[tr_idx])
            class_weights = {i: cw[i] for i in range(len(cw))}
        except Exception:
            class_weights = None
        hist = model.fit(X[tr_idx], y[tr_idx], validation_data=(X[val_idx], y[val_idx]),
                         epochs=epochs, batch_size=batch_size,
                         callbacks=[reduce_lr, early_stop, checkpoint], class_weight=class_weights, verbose=2)
        model.load_weights(ckpt_path)
        models_list.append(model)
        histories.append(hist)
    return models_list, histories


def ensemble_predict(models_list, X):
    preds = np.stack([m.predict(X, verbose=0).ravel() for m in models_list], axis=1)
    return np.mean(preds, axis=1)

# -----------------------------
# Full pipeline
# -----------------------------

def prepare_dataset_from_files(data_dir, max_files=None, do_windowing=True, extract_feats=True):
    items = load_signal_files(data_dir)
    if max_files:
        items = items[:max_files]
    windows = []
    for sig, lab, subj in items:
        windows.extend(window_signal(sig, lab, subject=subj))
    print(f"Total windows created: {len(windows)}")
    # X_raw: array of raw windows (T, C)
    X_raw = np.array([w[0] for w in windows])
    y = np.array([w[1] for w in windows])
    groups = np.array([w[2] if w[2] is not None else -1 for w in windows])
    # map labels to binary (if not already)
    # If labels are multi-class 0..6 as in user's original, map 0-2 -> 0, 3-6 -> 1
    if set(np.unique(y)).issuperset({0,1,2,3,4,5,6}) and set(np.unique(y)) - {0,1}:
        y = np.where(y <= 2, 0, 1)
    else:
        # attempt to binarize other labels
        uniques = np.unique(y)
        if len(uniques) > 2:
            # map majority class to 0 and others to 1
            counts = {u: np.sum(y==u) for u in uniques}
            sorted_u = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
            majority = sorted_u[0][0]
            y = np.where(y == majority, 0, 1)
    # extract features
    X_feats = None
    if extract_feats:
        feats = [extract_features_for_window(win) for win in X_raw]
        X_feats = np.vstack(feats)
    return X_raw, X_feats, y.astype(int), groups

# -----------------------------
# Baseline RandomForest
# -----------------------------

def train_rf_baseline(X_feats, y):
    print("\nTraining RandomForest baseline on engineered features...")
    rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf.fit(X_feats, y)
    return rf

# -----------------------------
# Main
# -----------------------------

def main(args):
    data_dir = args.data_dir
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    print("Loading and preparing dataset...")
    X_raw, X_feats, y, groups = prepare_dataset_from_files(data_dir)
    print("Shapes:", X_raw.shape, X_feats.shape if X_feats is not None else None, y.shape)

    # quick train/test split (stratified)
    X_train_raw, X_test_raw, X_train_feats, X_test_feats, y_train, y_test = train_test_split(
        X_raw, X_feats, y, test_size=0.2, random_state=SEED, stratify=y)

    # Standardize features for RF / PCA
    scaler = StandardScaler()
    X_train_feats_s = scaler.fit_transform(X_train_feats)
    X_test_feats_s = scaler.transform(X_test_feats)

    # PCA optional
    pca = PCA(n_components=min(PCA_COMPONENTS, X_train_feats_s.shape[1]))
    X_train_pca = pca.fit_transform(X_train_feats_s)
    X_test_pca = pca.transform(X_test_feats_s)

    # Baseline RF
    rf = train_rf_baseline(X_train_pca, y_train)
    rf_preds = rf.predict(X_test_pca)
    print('\nRandomForest baseline metrics:')
    print('Accuracy:', accuracy_score(y_test, rf_preds))
    print('F1:', f1_score(y_test, rf_preds))
    try:
        print('AUC:', roc_auc_score(y_test, rf.predict_proba(X_test_pca)[:,1]))
    except Exception:
        pass
    print(classification_report(y_test, rf_preds))

    # Prepare CNN input: ensure shape (N, T, C)
    X = X_train_raw
    X_test = X_test_raw

    # optionally apply on-the-fly augmentations inside generator (skipped here for simplicity)
    # Convert to float32
    X = X.astype('float32')
    X_test = X_test.astype('float32')

    # train with stratified K-Fold - on train set only
    print('\nStarting Stratified K-Fold training of CNN-LSTM...')
    models_list, histories = train_cv_cnn(X, y_train, n_splits=N_SPLITS, epochs=EPOCHS, batch_size=BATCH_SIZE, out_dir=out_dir)

    # ensemble predict on test set
    preds_prob = ensemble_predict(models_list, X_test)
    preds = (preds_prob > 0.5).astype(int)

    print('\nEnsemble CNN-LSTM metrics on held-out test:')
    print('Accuracy:', accuracy_score(y_test, preds))
    print('F1:', f1_score(y_test, preds))
    try:
        print('AUC:', roc_auc_score(y_test, preds_prob))
    except Exception:
        pass
    print('Confusion matrix:\n', confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds, target_names=['No Stress','Stress']))

    # save artifacts
    artifacts = {
        'scaler': 'scaler.pkl',
        'pca_components': int(pca.n_components_),
        'rf_model': 'rf_model.pkl',
    }
    try:
        import joblib
        joblib.dump(scaler, os.path.join(out_dir, artifacts['scaler']))
        joblib.dump(rf, os.path.join(out_dir, artifacts['rf_model']))
        joblib.dump(pca, os.path.join(out_dir, 'pca.pkl'))
        with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
            json.dump(artifacts, f)
        print('\nSaved artifacts to', out_dir)
    except Exception as e:
        print('Could not save artifacts (joblib missing?):', e)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='./data', help='Directory containing signal files')
    parser.add_argument('--out_dir', type=str, default='./models', help='Directory to save models/artifacts')
    args = parser.parse_args()
    main(args)
