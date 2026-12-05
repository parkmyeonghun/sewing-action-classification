"""영상별 40차원 손 형태 시계열 → BiLSTM 분류 (5-Fold, 영상 단위 분할).

입력: features_dir/*.csv  (영상 하나당 CSV 하나, 행 = SSIM으로 남긴 프레임, 열 = 40차원 피처)
라벨: 파일명에 포함된 작업 종류 (Assembly / Binding / Decorative). Decorative는 논문의 Computer(컴퓨터 장식 봉제) 클래스
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold

CLASSES = ["Assembly", "Binding", "Decorative"]


def label_from_name(path):
    name = os.path.basename(path)
    for i, c in enumerate(CLASSES):
        if c.lower() in name.lower():
            return i
    raise ValueError(f"라벨을 찾을 수 없음: {name}")


def load_sequences(features_dir, max_len=300):
    paths = sorted(glob.glob(os.path.join(features_dir, "*.csv")))
    seqs = [pd.read_csv(p).to_numpy(np.float32)[:max_len] for p in paths]
    y = np.array([label_from_name(p) for p in paths])
    return paths, seqs, y


def pad(seqs, max_len, dim):
    out = np.zeros((len(seqs), max_len, dim), np.float32)
    for i, s in enumerate(seqs):
        out[i, :len(s)] = s
    return out


def build_model(max_len, dim, n_classes=3, units=64, dropout=0.3):
    import tensorflow as tf
    inp = tf.keras.Input((max_len, dim))
    x = tf.keras.layers.Masking(0.0)(inp)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(units, return_sequences=True))(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(units // 2))(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    out = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def run_cv(features_dir, max_len=300, epochs=80, seed=42, out_dir="outputs"):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    paths, seqs, y = load_sequences(features_dir, max_len)
    dim = seqs[0].shape[1]
    oof = np.zeros(len(y), int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        # 정규화 통계는 학습 폴드에서만 계산
        stack = np.concatenate([seqs[i] for i in tr])
        mu, sd = stack.mean(0), stack.std(0) + 1e-6
        norm = [(s - mu) / sd for s in seqs]
        X_tr, X_te = pad([norm[i] for i in tr], max_len, dim), pad([norm[i] for i in te], max_len, dim)
        model = build_model(max_len, dim)
        model.fit(X_tr, y[tr], epochs=epochs, batch_size=16, validation_split=0.15, verbose=0,
                  callbacks=[tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)])
        oof[te] = model.predict(X_te, verbose=0).argmax(1)
        print(f"fold {fold}: acc {accuracy_score(y[te], oof[te]):.4f}")
    acc, f1 = accuracy_score(y, oof), f1_score(y, oof, average="macro")
    print(f"\n5-Fold accuracy {acc:.4f} | Macro-F1 {f1:.4f}")
    print(classification_report(y, oof, target_names=CLASSES, digits=4))
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"accuracy": acc, "macro_f1": f1}, open(os.path.join(out_dir, "cv_result.json"), "w"), indent=2)
    pd.DataFrame({"file": [os.path.basename(p) for p in paths], "y": y, "pred": oof}).to_csv(
        os.path.join(out_dir, "oof_predictions.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", default="features")
    ap.add_argument("--max_len", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=80)
    a = ap.parse_args()
    run_cv(a.features_dir, a.max_len, a.epochs)
