#!/usr/bin/env python3
"""
Prototype: Gesture Recognition (Dynamic + Static) using MediaPipe + TensorFlow
File: prototype_gesture_ai.py
Usage modes: collect, train, run, export-doc

Added: collect method 'timer' (countdown + fixed duration capture) and 'manual' (buffer+SPACE).
See help: python prototype_gesture_ai.py collect -h
"""

import os
# minimal: kurangi verbose TF/oneDNN info
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'   # 0=ALL, 1=INFO, 2=WARNING, 3=ERROR
# nonaktifkan oneDNN custom ops message jika mau
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
try:
    from absl import logging as absl_logging
    absl_logging.set_verbosity(absl_logging.ERROR)
except Exception:
    # absl mungkin tidak tersedia sebagai modul di env tertentu — aman untuk diabaikan
    pass
  
import warnings
warnings.filterwarnings('ignore')

import argparse
import time
import json
from collections import deque
from glob import glob

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras import layers, models



# ----------------------------
# Config (tuneable)
# ----------------------------
SEQ_LEN = 30               # number of frames per sequence (tune if needed)
DATA_DIR = "gdata"         # where .npz samples are stored
MODEL_PATH = "model.h5"
LABELS_PATH = "labels.json"
DOC_PATH = "research_notes.txt"
USE_VELOCITY = True        # append frame-to-frame delta to features
MAX_HANDS = 2              # support up to 2 hands
AUGMENT_PER_SAMPLE = 2     # augment each sample this many times during training (simple noise)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# ----------------------------
# Research notes (will be saved to research_notes.txt)
# ----------------------------
RESEARCH_NOTES = r"""
Pengenalan Gerakan Tangan Bahasa Isyarat (Ringkasan)
----------------------------------------------------
[Ringkasan riset dan rumus penting disertakan di sini agar dapat dibaca oleh tim UAS.]

- Input: stream webcam (OpenCV)
- Ekstraksi fitur: MediaPipe Hands -> 21 landmark per tangan (x,y,z)
- Normalisasi: setiap landmark dikurangi koordinat wrist (landmark 0) dan diskalakan
  dengan jarak maksimum landmark untuk kekebalan skala
  x'_i = x_i - c
- Untuk gestur dinamis, gunakan urutan frame (sequence). Model rekomendasi: CNN+LSTM
  atau LSTM murni ketika fitur sudah berupa landmark time-series.
- Fungsi aktivasi akhir: softmax
  sigma(z)_i = e^{z_i} / sum_j e^{z_j}
- Loss: categorical cross-entropy
  L = - sum_i y_i log(\hat y_i)
- Evaluasi: Accuracy, Precision, Recall, F1-score

Praktikal:
- Gunakan MediaPipe untuk ekstraksi landmark (cepat & andal).
- Tambahkan delta/velocity antar frame untuk membantu deteksi gerakan dinamis.
- Augmentasi sederhana (noise, sedikit scale/translation) membantu ketahanan.
- Untuk mobile/realtime: gunakan model ringan (MobileNet backbone atau LSTM kecil).
"""

# ----------------------------
# Utilities: multi-hand -> feature vector
# ----------------------------
def _hand_coords_to_array(landmarks):
  """Convert 21 MediaPipe landmarks to (21,3) numpy array"""
  return np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

def hands_to_feature(multi_hand_landmarks):
  """
  Build a position-only vector for up to MAX_HANDS hands (pad zeros if missing).
  Returns 1D numpy array length = 21*3*MAX_HANDS
  """
  per_hand = 21 * 3
  feat = np.zeros(per_hand * MAX_HANDS, dtype=np.float32)

  if not multi_hand_landmarks:
    return feat

  hands = list(multi_hand_landmarks)
  # determine sort key: wrist x coordinate for determinism
  def wrist_x(h):
    try:
      return h.landmark[0].x
    except Exception:
      return 0.0

  hands_sorted = sorted(hands, key=wrist_x)[:MAX_HANDS]

  for i, h in enumerate(hands_sorted):
    arr = _hand_coords_to_array(h.landmark)  # (21,3)
    origin = arr[0].copy()                   # wrist
    arr = arr - origin                       # translate relative to wrist
    # scale normalization by max distance in this hand (avoid division by zero)
    scale = np.max(np.linalg.norm(arr, axis=1))
    if scale > 0:
      arr /= scale
    feat[i * per_hand:(i + 1) * per_hand] = arr.flatten()
  return feat

def landmarks_to_vector(prev_pos, multi_hand_landmarks):
  """
  Returns (feature_vector, pos) for the current frame.
  - pos: current position-only feature (shape = per_hand * MAX_HANDS)
  - feature_vector: if USE_VELOCITY -> concat(pos, pos - prev_pos) else pos
  prev_pos should be None for the first frame (velocity zeros).
  """
  pos = hands_to_feature(multi_hand_landmarks)  # position-only (e.g. 126,)
  if USE_VELOCITY:
    if prev_pos is None:
      vel = np.zeros_like(pos)
    else:
      vel = pos - prev_pos
    feat = np.concatenate([pos, vel]).astype(np.float32)
  else:
    feat = pos.astype(np.float32)
  return feat, pos

def resample_sequence(seq, target_len):
  """
  Resample or pad a sequence of shape (n_frames, feat_dim) to exactly target_len frames.
  Uses linear interpolation along the temporal axis for each feature.
  If n_frames == 0: returns zeros.
  """
  n, d = seq.shape[0], seq.shape[1]
  if n == 0:
    return np.zeros((target_len, d), dtype=seq.dtype)
  if n == target_len:
    return seq.copy()
  # create new time indexes
  old_idx = np.linspace(0, 1, n)
  new_idx = np.linspace(0, 1, target_len)
  # interpolate per-dimension
  new_seq = np.zeros((target_len, d), dtype=seq.dtype)
  for dim in range(d):
    new_seq[:, dim] = np.interp(new_idx, old_idx, seq[:, dim])
  return new_seq

# ----------------------------
# Data collection
# ----------------------------
def collect_data(label, seq_len=SEQ_LEN, max_samples=50, method='manual', countdown=3, duration=3.0):
    """
    Collect samples for `label`.
    method:
      - 'manual'  : stream buffer until seq_len then press SPACE to save
      - 'timer'   : press SPACE to start countdown, then record for `duration` seconds and auto-save (resampled to seq_len)
    countdown: seconds to count down before recording (timer mode)
    duration: recording duration in seconds (timer mode)
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=MAX_HANDS,
                           min_detection_confidence=0.5, min_tracking_confidence=0.5)

    buffer = deque(maxlen=seq_len)
    prev_pos = None
    collected = 0

    print(f"Collecting for label '{label}'. Method={method}. Max samples={max_samples}")
    print("Instructions:")
    if method == 'manual':
        print(" - Keep performing gesture until buffer full (Buffered: X/SEQ_LEN), then press SPACE to save.")
    else:
        print(f" - Press SPACE to start countdown ({countdown}s), then perform gesture for {duration}s. After duration sequence auto-saved.")

    window_name = "Collect"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while cap.isOpened() and collected < max_samples:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read from camera. Exiting collect.")
            break
        frame = cv2.flip(frame, 1)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(img_rgb)
        multi = res.multi_hand_landmarks if res.multi_hand_landmarks else None

        # compute feature and pos for display & buffering
        feat, pos = landmarks_to_vector(prev_pos, multi)
        prev_pos = pos.copy()

        if method == 'manual':
            # manual buffering: show buffer length, press SPACE when full to save
            if multi:
                for lm in res.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
                cv2.putText(frame, f"Buffered: {len(buffer)}/{seq_len}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255),2)
            else:
                cv2.putText(frame, "No hand detected", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255),2)

            buffer.append(feat)
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == 32:  # SPACE
                if len(buffer) == seq_len:
                    arr = np.array(buffer)  # (seq_len, feat_dim)
                    fname = os.path.join(DATA_DIR, f"{label}_{int(time.time())}.npz")
                    np.savez_compressed(fname, x=arr)
                    collected += 1
                    print(f"Saved {fname} ({collected}/{max_samples})")
                    # clear buffer to avoid accidental duplicate saves
                    buffer.clear()
                else:
                    print(f"Buffer not full: {len(buffer)}/{seq_len}")

        else:
            # TIMER mode: wait for SPACE to start a single countdown+recording
            # show instruction line
            if multi:
                for lm in res.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            cv2.putText(frame, f"Press SPACE to start countdown ({countdown}s)", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240,240,0),2)
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == 32:  # SPACE pressed -> start countdown & recording
                # Countdown (non-blocking loop)
                countdown_start = time.time()
                while True:
                    ret_c, frame_c = cap.read()
                    if not ret_c:
                        break
                    frame_c = cv2.flip(frame_c, 1)
                    img_rgb_c = cv2.cvtColor(frame_c, cv2.COLOR_BGR2RGB)
                    res_c = hands.process(img_rgb_c)
                    if res_c.multi_hand_landmarks:
                        for lm in res_c.multi_hand_landmarks:
                            mp_drawing.draw_landmarks(frame_c, lm, mp_hands.HAND_CONNECTIONS)
                    elapsed = time.time() - countdown_start
                    remain = countdown - elapsed
                    if remain <= 0:
                        break
                    # show remaining seconds (ceil)
                    big_num = int(np.ceil(remain))
                    h, w = frame_c.shape[:2]
                    cv2.putText(frame_c, str(big_num), (w//2 - 50, h//2), cv2.FONT_HERSHEY_SIMPLEX, 4.0, (0,0,255), 6)
                    cv2.putText(frame_c, f"Get ready... {big_num}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240,240,0),2)
                    cv2.imshow(window_name, frame_c)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                # Recording for duration seconds (non-blocking loop)
                frames_collected = []
                record_start = time.time()
                prev_pos_rec = None
                while True:
                    ret_r, frame_r = cap.read()
                    if not ret_r:
                        break
                    frame_r = cv2.flip(frame_r, 1)
                    img_rgb_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2RGB)
                    res_r = hands.process(img_rgb_r)
                    multi_r = res_r.multi_hand_landmarks if res_r.multi_hand_landmarks else None
                    feat_r, pos_r = landmarks_to_vector(prev_pos_rec, multi_r)
                    prev_pos_rec = pos_r.copy()
                    frames_collected.append(feat_r)
                    if multi_r:
                        for lm in res_r.multi_hand_landmarks:
                            mp_drawing.draw_landmarks(frame_r, lm, mp_hands.HAND_CONNECTIONS)
                    time_left = record_start + duration - time.time()
                    if time_left < 0:
                        time_left = 0
                    cv2.putText(frame_r, f"Recording... {time_left:.1f}s left", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0),2)
                    cv2.imshow(window_name, frame_r)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                    if time.time() - record_start >= duration:
                        break

                # after recording, resample/pad to seq_len
                seq_arr = np.array(frames_collected)
                if seq_arr.shape[0] == 0:
                    print("No frames recorded (hand not detected). Try again.")
                else:
                    seq_resampled = resample_sequence(seq_arr, seq_len)
                    fname = os.path.join(DATA_DIR, f"{label}_{int(time.time())}.npz")
                    np.savez_compressed(fname, x=seq_resampled)
                    collected += 1
                    print(f"Saved (timer) {fname} ({collected}/{max_samples})")
                # small pause/back to main collect loop
                time.sleep(0.2)

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("Collection finished.")

# ----------------------------
# Dataset loader
# ----------------------------
def load_dataset(data_dir=DATA_DIR, seq_len=SEQ_LEN):
  """
  Loads all .npz files; returns:
    X: (N, seq_len, feat_dim), y: (N, n_classes) one-hot, labels_map: {label_name: idx}
  The label mapping is deterministic (sorted labels).
  """
  os.makedirs(data_dir, exist_ok=True)
  files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.npz')]
  if not files:
    raise ValueError("No .npz data files found in DATA_DIR. Collect samples first.")

  X_list, y_list = [], []
  label_set = set()
  samples = []

  for path in files:
    try:
      d = np.load(path)
      seq = d['x']
      if seq.shape[0] != seq_len:
        print(f"Skipping {os.path.basename(path)}: expected {seq_len} frames, got {seq.shape[0]}")
        continue
      # filename label: label_timestamp.npz
      fname = os.path.basename(path)
      label = fname.rsplit('_', 1)[0]
      samples.append((label, seq))
      label_set.add(label)
    except Exception as e:
      print("Failed to load", path, e)

  # deterministic label ordering
  labels_sorted = sorted(list(label_set))
  labels_map = {lab: i for i, lab in enumerate(labels_sorted)}

  for label, seq in samples:
    X_list.append(seq)
    y_list.append(labels_map[label])

  X = np.array(X_list)
  y = np.array(y_list)
  y_cat = tf.keras.utils.to_categorical(y, num_classes=len(labels_map))
  print(f"Loaded dataset: X={X.shape}, y={y_cat.shape}, labels={labels_map}")
  return X, y_cat, labels_map

# ----------------------------
# Simple augmentation
# ----------------------------
def augment_sequence(seq, times=1):
  """
  Simple augmentations: small gaussian noise and slight scaling.
  Returns list of augmented sequences (including original if times>=1).
  """
  out = [seq.copy()]
  for _ in range(times-1):
    s = seq.copy()
    # small scale change
    scale = 1.0 + np.random.uniform(-0.05, 0.05)
    s = s * scale
    # gaussian noise
    s += np.random.normal(0, 0.005, s.shape).astype(np.float32)
    out.append(s)
  return out

# ----------------------------
# Model
# ----------------------------
def build_model(seq_len=SEQ_LEN, feat_dim=63*MAX_HANDS*(2 if USE_VELOCITY else 1), n_classes=5):
  model = models.Sequential()
  model.add(layers.Input(shape=(seq_len, feat_dim)))
  model.add(layers.Masking(mask_value=0.0))
  # LSTM stack (lightweight)
  model.add(layers.LSTM(128, return_sequences=True))
  model.add(layers.Dropout(0.4))
  model.add(layers.LSTM(64))
  model.add(layers.Dropout(0.3))
  model.add(layers.Dense(64, activation='relu'))
  model.add(layers.Dense(n_classes, activation='softmax'))
  model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
  model.summary()
  return model

# ----------------------------
# Training
# ----------------------------
def train_model(epochs=30, batch_size=8, augment=AUGMENT_PER_SAMPLE):
  X, y, labels_map = load_dataset()
  n_classes = y.shape[1]
  feat_dim = X.shape[2]

  # optionally augment dataset
  if augment and augment > 1:
    X_aug, y_aug = [], []
    for i in range(len(X)):
      seq = X[i]
      label = y[i]
      aug_list = augment_sequence(seq, times=augment)
      for a in aug_list:
        X_aug.append(a)
        y_aug.append(label)
    X = np.array(X_aug)
    y = np.array(y_aug)
    print(f"Augmented dataset: X={X.shape}, y={y.shape}")

  model = build_model(seq_len=X.shape[1], feat_dim=X.shape[2], n_classes=n_classes)

  # shuffle & split
  idx = np.arange(len(X))
  np.random.shuffle(idx)
  split = int(0.8 * len(idx)) if len(idx) > 1 else 1
  train_idx, val_idx = idx[:split], idx[split:]

  history = model.fit(X[train_idx], y[train_idx], validation_data=(X[val_idx], y[val_idx]) if len(val_idx)>0 else None,
            epochs=epochs, batch_size=batch_size)

  model.save(MODEL_PATH)
  # save labels_map
  with open(LABELS_PATH, 'w') as f:
    json.dump(labels_map, f, indent=2)
  # write research notes
  try:
    with open(DOC_PATH, 'w', encoding='utf-8') as f:
      f.write(RESEARCH_NOTES)
  except Exception as e:
    print("Warning: couldn't write research notes:", e)

  print(f"Saved model to {MODEL_PATH} and labels to {LABELS_PATH}")
  return model, labels_map

# ----------------------------
# Inference / Real-time
# ----------------------------
def run_inference(model_path=MODEL_PATH, seq_len=SEQ_LEN, labels_map_path=LABELS_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError("Model file not found. Train model first or provide correct path.")
    model = tf.keras.models.load_model(model_path)

    # load labels map if exists
    labels_map = None
    if labels_map_path and os.path.exists(labels_map_path):
        try:
            with open(labels_map_path, 'r') as f:
                labels_map = json.load(f)
            inv_labels = {int(v): k for k, v in labels_map.items()}
        except Exception:
            inv_labels = None
    else:
        inv_labels = None

    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=MAX_HANDS,
                min_detection_confidence=0.5, min_tracking_confidence=0.5)
    buffer = deque(maxlen=seq_len)
    prev_pos = None

    # smoothing buffer
    pred_buf = deque(maxlen=5)
    CONF_THRESHOLD = 0.60

    print("Starting inference. Press 'q' to quit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(img_rgb)
        multi = res.multi_hand_landmarks if res.multi_hand_landmarks else None

        feat, pos = landmarks_to_vector(prev_pos, multi)
        prev_pos = pos.copy()
        buffer.append(feat)

        if multi:
            for lm in res.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            cv2.putText(frame, f"Buffered: {len(buffer)}/{seq_len}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255),2)
        else:
            cv2.putText(frame, "No hand detected", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255),2)

        # ---- MAIN INFERENCE ----
        if len(buffer) == seq_len:
            X_in = np.expand_dims(np.array(buffer), axis=0)
            preds = model.predict(X_in, verbose=0)[0]
            pred_idx = int(np.argmax(preds))
            conf = float(np.max(preds))

            # smoothing update
            if conf >= CONF_THRESHOLD:
                pred_buf.append(pred_idx)
            else:
                pred_buf.append(None)

            # majority vote smoothing
            votes = [p for p in pred_buf if p is not None]
            if len(votes) > 0:
                final_pred = max(set(votes), key=votes.count)
                label = inv_labels.get(final_pred, str(final_pred)) if inv_labels else str(final_pred)
            else:
                label = "..."

            cv2.putText(frame, f"{label} ({conf:.2f})", (10,70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0),2)

        cv2.imshow("Inference - Press 'q' to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

# ----------------------------
# Export research doc (optionally write out the research summary)
# ----------------------------
def export_doc(path=DOC_PATH):
  with open(path, 'w', encoding='utf-8') as f:
    f.write(RESEARCH_NOTES)
  print(f"Wrote research notes to {path}")

# ----------------------------
# CLI
# ----------------------------
def main():
  parser = argparse.ArgumentParser()
  sub = parser.add_subparsers(dest='mode')

  c = sub.add_parser('collect')
  c.add_argument('label', help='label name (single word, e.g. halo, makan)')
  c.add_argument('--max', type=int, default=50)
  c.add_argument('--method', choices=['manual','timer'], default='manual', help="manual: buffer+SPACE; timer: countdown+duration")
  c.add_argument('--countdown', type=int, default=3, help="seconds for countdown (timer mode)")
  c.add_argument('--duration', type=float, default=3.0, help="recording duration in seconds (timer mode)")

  t = sub.add_parser('train')
  t.add_argument('--epochs', type=int, default=30)
  t.add_argument('--batch', type=int, default=8)
  t.add_argument('--augment', type=int, default=AUGMENT_PER_SAMPLE)

  r = sub.add_parser('run')
  r.add_argument('--model', default=MODEL_PATH)
  r.add_argument('--labels', default=LABELS_PATH)

  d = sub.add_parser('export-doc')
  d.add_argument('--out', default=DOC_PATH)

  args = parser.parse_args()

  if args.mode == 'collect':
    collect_data(args.label, seq_len=SEQ_LEN, max_samples=args.max, method=args.method, countdown=args.countdown, duration=args.duration)
  elif args.mode == 'train':
    train_model(epochs=args.epochs, batch_size=args.batch, augment=args.augment)
  elif args.mode == 'run':
    run_inference(model_path=args.model, seq_len=SEQ_LEN, labels_map_path=args.labels)
  elif args.mode == 'export-doc':
    export_doc(path=args.out)
  else:
    print("Usage: python prototype_gesture_ai.py [collect <label> | train | run | export-doc]")

if __name__ == '__main__':
  main()
