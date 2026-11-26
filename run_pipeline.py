"""Two-stage killer whale call detection and classification.

Stage 1: a YOLO26 detector finds calls in 5 s spectrogram windows (2.5 s hop).
Stage 2: ElasticAST assigns a call type to each detected segment.

The output is one Audacity label file per recording (start, end, call type).

Example:
    python run_pipeline.py --input recordings/ --output predictions/ \
        --elasticast-src ElasticAST/src --detector C
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import warnings

import cv2
import librosa
import numpy as np
import pandas as pd
import scipy.signal as signal
import soundfile as sf
import torch
from ultralytics import YOLO

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- settings used in the paper
YOLO_SR = 22050          # sampling rate of the detector input
ELASTIC_SR = 24000       # sampling rate of the classifier input
LOWCUT, HIGHCUT, FILTER_ORDER = 300, 11000, 5
WINDOW_SEC, STRIDE_SEC = 5.0, 2.5
YOLO_THRESHOLD = 0.50    # minimum YOLO confidence
NMS_IOU = 0.30           # temporal non-maximum suppression
CLASSIFIER_THRESHOLD = 0.50
MIN_SEGMENT_SEC = 0.2
IMG_SIZE = (640, 640)
N_CLASS, PATCH_SIZE, MAX_TOKEN_LENGTH, AUDIO_LENGTH = 12, 16, 1072, 3072
DATASET_MEAN, DATASET_STD = -4.26, 4.57

DETECTORS = {   # paper name -> weight file
    "A": "dataset_A_synthetic.pt",
    "B": "dataset_B_target_domain.pt",
    "AB": "dataset_AB.pt",
    "C": "dataset_C_independent.pt",
}


# ---------------------------------------------------------------- stage 1 helpers
def normalize_feature(x):
    x_min, x_max = x.min(), x.max()
    if x_max - x_min == 0:
        return np.zeros_like(x, dtype=np.uint8)
    return (255 * (x - x_min) / (x_max - x_min)).astype(np.uint8)


def create_rgb_image(y_chunk, sr):
    """Log-Mel spectrogram (red), MFCCs (green) and delta of the log-Mel spectrogram (blue)."""
    mel_db = librosa.power_to_db(librosa.feature.melspectrogram(y=y_chunk, sr=sr, n_mels=128, fmax=10000), ref=np.max)
    mfcc = librosa.feature.mfcc(y=y_chunk, sr=sr, n_mfcc=40)
    delta = librosa.feature.delta(mel_db)
    ch_r = cv2.resize(normalize_feature(np.flipud(mel_db)), IMG_SIZE)
    ch_g = cv2.resize(normalize_feature(np.flipud(mfcc)), IMG_SIZE)
    ch_b = cv2.resize(normalize_feature(np.flipud(delta)), IMG_SIZE)
    return cv2.merge([ch_b, ch_g, ch_r])


def fuse_overlapping_boxes(predictions, iou_threshold=NMS_IOU):
    """Keep the most confident box and drop boxes that overlap it with IoU >= threshold."""
    predictions = sorted(predictions, key=lambda x: x["conf"], reverse=True)
    kept = []
    while predictions:
        current = predictions.pop(0)
        kept.append(current)
        remain = []
        for pred in predictions:
            inter = max(0.0, min(current["end"], pred["end"]) - max(current["start"], pred["start"]))
            union = (current["end"] - current["start"]) + (pred["end"] - pred["start"]) - inter
            if (inter / union if union > 0 else 0) < iou_threshold:
                remain.append(pred)
        predictions = remain
    return sorted(kept, key=lambda x: x["start"])


def detect_calls(yolo_model, wav_path, device):
    y, _ = librosa.load(wav_path, sr=YOLO_SR)
    duration = len(y) / YOLO_SR
    boxes, start = [], 0.0
    while start + WINDOW_SEC <= duration:
        s, e = int(start * YOLO_SR), int((start + WINDOW_SEC) * YOLO_SR)
        result = yolo_model.predict(create_rgb_image(y[s:e], YOLO_SR), conf=YOLO_THRESHOLD, verbose=False, device=device)[0]
        for box in result.boxes:
            xc, w = box.xywhn[0][0].item(), box.xywhn[0][2].item()
            boxes.append({"start": start + (xc - w / 2) * WINDOW_SEC,
                          "end": start + (xc + w / 2) * WINDOW_SEC,
                          "conf": box.conf[0].item()})
        start += STRIDE_SEC
    return fuse_overlapping_boxes(boxes)


# ---------------------------------------------------------------- stage 2 helpers
def preprocess_segment(y, sr):
    y = librosa.resample(y, orig_sr=sr, target_sr=ELASTIC_SR)
    nyq = 0.5 * ELASTIC_SR
    b, a = signal.butter(FILTER_ORDER, [LOWCUT / nyq, HIGHCUT / nyq], btype="band")
    return librosa.util.normalize(signal.filtfilt(b, a, y))


def load_elasticast(src_dir, weights, device):
    sys.path.insert(0, os.path.abspath(src_dir))
    from models.elasticast import ElasticAST
    import dataloader
    model = ElasticAST(sample_size=(128, AUDIO_LENGTH), patch_size=PATCH_SIZE, num_classes=N_CLASS, dim=768, depth=12,
                       heads=12, dropout=0, emb_dropout=0, token_dropout_prob=0, channels=1)
    state = torch.load(weights, map_location="cpu")
    model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, strict=True)
    return model.to(device).eval(), dataloader


def classify(model, dataloader, json_path, label_csv, device):
    audio_conf = {"num_mel_bins": 128, "target_length": AUDIO_LENGTH, "freqm": 0, "timem": 0, "mixup": 0,
                  "mode": "evaluation", "mean": DATASET_MEAN, "std": DATASET_STD, "dataset": "inference",
                  "noise": False, "Fshift": 10, "window_size": 25}
    dataset = dataloader.ElasticLength_Dataset(json_path, label_csv=label_csv, audio_conf=audio_conf)
    loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4,
                                         collate_fn=dataloader.list_collate)
    outputs = []
    with torch.no_grad():
        for items, _ in loader:
            logits = model([x.to(device) for x in items], group_samples=True, group_max_seq_len=MAX_TOKEN_LENGTH)
            outputs.append(torch.softmax(logits, dim=1).cpu())
    return torch.cat(outputs).numpy()


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="a .wav file or a folder of .wav files")
    p.add_argument("--output", required=True, help="folder for the Audacity label files")
    p.add_argument("--elasticast-src", required=True, help="path to the src folder of the ElasticAST repository")
    p.add_argument("--detector", choices=DETECTORS, default="C", help="YOLO detector (training dataset in the paper)")
    p.add_argument("--elasticast-weights", default=os.path.join(HERE, "models", "elasticast", "elasticast_24k_ssast.pth"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--keep-rejected", action="store_true",
                   help="also write segments below the classifier threshold (labelled 'Garbage') with confidences")
    args = p.parse_args()

    wavs = [args.input] if args.input.lower().endswith(".wav") else sorted(
        os.path.join(args.input, f) for f in os.listdir(args.input) if f.lower().endswith(".wav"))
    if not wavs:
        sys.exit("no .wav files found")
    os.makedirs(args.output, exist_ok=True)
    label_csv = os.path.join(HERE, "models", "elasticast", "class_labels_indices.csv")
    labels = pd.read_csv(label_csv)
    idx_to_class = dict(zip(labels["index"].astype(int), labels["display_name"].astype(str).str.strip()))

    yolo_model = YOLO(os.path.join(HERE, "models", "yolo", DETECTORS[args.detector]))
    ast_model, dataloader = load_elasticast(args.elasticast_src, args.elasticast_weights, args.device)

    tmp = tempfile.mkdtemp(prefix="segments_")
    try:
        entries = []
        for wav in wavs:
            rec_id = os.path.splitext(os.path.basename(wav))[0]
            y_full, sr = librosa.load(wav, sr=None, mono=True)
            for i, det in enumerate(detect_calls(yolo_model, wav, args.device)):
                s, e = int(det["start"] * sr), int(det["end"] * sr)
                if e <= s or (e - s) < sr * MIN_SEGMENT_SEC:
                    continue
                path = os.path.join(tmp, f"{rec_id}_{i}.wav")
                sf.write(path, preprocess_segment(y_full[s:e], sr), ELASTIC_SR)
                # the label is a placeholder required by the ElasticAST data loader; it is not used
                entries.append({"wav": path, "labels": "/m/animal_K1", "rec_id": rec_id,
                                "start": det["start"], "end": det["end"]})
            print(f"{rec_id}: {sum(x['rec_id'] == rec_id for x in entries)} detections")

        probs = np.zeros((0, N_CLASS))
        if entries:
            json_path = os.path.join(tmp, "segments.json")
            with open(json_path, "w") as f:
                json.dump({"data": entries}, f)
            probs = classify(ast_model, dataloader, json_path, label_csv, args.device)

        out = {os.path.splitext(os.path.basename(w))[0]: [] for w in wavs}
        for entry, prob in zip(entries, probs):
            k = int(np.argmax(prob))
            label = idx_to_class[k] if prob[k] >= CLASSIFIER_THRESHOLD else "Garbage"
            if label == "Garbage" and not args.keep_rejected:
                continue
            text = f"{label}_{prob[k]:.2f}" if args.keep_rejected else label
            out[entry["rec_id"]].append(f"{entry['start']:.6f}\t{entry['end']:.6f}\t{text}")
        for rec_id, lines in out.items():
            with open(os.path.join(args.output, f"{rec_id}.txt"), "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
        print(f"label files written to {args.output}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
