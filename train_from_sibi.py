#!/usr/bin/env python3
"""
Train classifier from SIBI image folders (A..Y)
- Reads dataset_dir/<label>/*.jpg|png
- Extracts MediaPipe Hands landmarks (21 points per hand)
- Builds feature vector (per-hand 21*(x,y,z), pad zeros up to MAX_HANDS)
- Normalizes landmarks relative to wrist and scale
- Trains a small MLP classifier and saves model + labels.json
Usage:
  python train_from_sibi.py --dataset SIBI --out model_from_sibi.h5 --epochs 40 --batch 32
"""
import os
import json
import argparse
from collections import Counter

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

# CONFIG
MAX_HANDS = 2           # pad up to 2 hands per image
USE_VELOCITY = False    # images are static -> no temporal delta
PER_HAND = 21 * 3       # x,y,z
FEAT_DIM = PER_HAND * MAX_HANDS
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def _hand_coords_to_array(landmarks):
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

def hands_to_feature(multi_hand_landmarks):
    """Return FEATURE vector length PER_HAND*MAX_HANDS (pad zeros if missing)"""
    feat = np.zeros(PER_HAND * MAX_HANDS, dtype=np.float32)
    if not multi_hand_landmarks:
        return feat
    hands = list(multi_hand_landmarks)
    # sort deterministically by wrist x
    def wrist_x(h):
        try:
            return h.landmark[0].x
        except Exception:
            return 0.0
    hands_sorted = sorted(hands, key=wrist_x)[:MAX_HANDS]
    for i, h in enumerate(hands_sorted):
        arr = _hand_coords_to_array(h.landmark)  # (21,3)
        origin = arr[0].copy()                   # wrist
        arr = arr - origin
        scale = np.max(np.linalg.norm(arr, axis=1))
        if scale > 0:
            arr /= scale
        feat[i * PER_HAND:(i + 1) * PER_HAND] = arr.flatten()
    return feat

def extract_features_from_image(image_path, hands_detector):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = hands_detector.process(img_rgb)
    multi = res.multi_hand_landmarks if res.multi_hand_landmarks else None
    feat = hands_to_feature(multi)
    # if all zeros -> likely no hand detected -> return None to skip
    if np.allclose(feat, 0.0):
        return None
    return feat

def build_model(input_dim, n_classes):
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dense(n_classes, activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    return model

def main(args):
    dataset_dir = args.dataset
    out_model = args.out
    labels_out = args.labels
    epochs = args.epochs
    batch = args.batch
    test_size = args.test_size
    random_state = args.seed

    if not os.path.isdir(dataset_dir):
        raise SystemExit(f"Dataset directory not found: {dataset_dir}")

    # gather label folders (only directories)
    label_names = sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))])
    if not label_names:
        raise SystemExit(f"No label folders found in {dataset_dir}")

    print("Found labels:", label_names)

    # prepare Mediapipe hands (static image mode for better accuracy on images)
    hands = mp_hands.Hands(static_image_mode=True, max_num_hands=MAX_HANDS,
                           min_detection_confidence=0.5)

    X_list = []
    y_list = []
    skipped = 0
    total = 0

    # allowed image extensions
    exts = {'.jpg', '.jpeg', '.png', '.bmp'}

    for label in label_names:
        label_dir = os.path.join(dataset_dir, label)
        files = [os.path.join(label_dir, f) for f in os.listdir(label_dir) if os.path.splitext(f.lower())[1] in exts]
        print(f"Processing label '{label}' -> {len(files)} files")
        for p in files:
            total += 1
            feat = extract_features_from_image(p, hands)
            if feat is None:
                skipped += 1
                continue
            X_list.append(feat)
            y_list.append(label)

    hands.close()
    print(f"Finished extraction. total images={total}, used={len(X_list)}, skipped(no-hand)={skipped}")

    if len(X_list) == 0:
        raise SystemExit("No valid samples found (MediaPipe failed to detect hands).")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list)

    # encode labels
    labels_sorted = sorted(list(set(y)))
    labels_map = {lab: i for i, lab in enumerate(labels_sorted)}
    y_idx = np.array([labels_map[l] for l in y], dtype=np.int32)
    n_classes = len(labels_map)

    # one-hot
    y_cat = tf.keras.utils.to_categorical(y_idx, num_classes=n_classes)

    # train/test split
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y_cat, np.arange(len(X)), test_size=test_size, random_state=random_state, stratify=y_idx)

    # compute class weights
    y_train_idx = np.argmax(y_train, axis=1)
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train_idx), y=y_train_idx)
    cw = {i: float(class_weights[i]) for i in range(len(class_weights))}
    print("Class distribution (train):", dict(Counter(y_train_idx)))
    print("Class weights:", cw)

    # build model
    model = build_model(input_dim=X.shape[1], n_classes=n_classes)

    # callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4, min_lr=1e-6)
    ]

    # flatten if necessary
    history = model.fit(X_train, y_train, validation_data=(X_test, y_test),
                        epochs=epochs, batch_size=batch, class_weight=cw, callbacks=callbacks)

    # evaluate
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test loss: {loss:.4f}, Test acc: {acc:.4f}")

    # save model + labels
    model.save(out_model)
    with open(labels_out, 'w') as f:
        json.dump(labels_map, f, indent=2)
    print(f"Saved model to {out_model} and labels to {labels_out}")

    # optional: save extracted features for future/analysis
    feat_path = os.path.splitext(out_model)[0] + "_features.npz"
    np.savez_compressed(feat_path, X=X, y_idx=y_idx)
    print(f"Saved raw features to {feat_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", "-d", required=True, help="path to SIBI dataset folder (contains subfolders A..Y)")
    ap.add_argument("--out", "-o", default="model_from_sibi.h5", help="output model file")
    ap.add_argument("--labels", default="labels_from_sibi.json", help="output labels json")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    main(args)
