"""
Embryo time-lapse dataset for Phase 1 (time-only action segmentation).
Loads monotone_TLIs CSVs, builds valid-frame mask (after starting, before ending),
and provides time as the only input feature.
"""
import os
import json
import math
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

# 18 classes: starting, 16 embryo stages, ending (order from monotone CSV header)
EMBRYO_CLASS_NAMES = [
    "starting", "tPB2", "tPNa", "tPNf", "t2", "t3", "t4", "t5", "t6",
    "t7", "t8", "t9+", "tM", "tSB", "tB", "tEB", "tHB", "ending"
]
NUM_EMBRYO_CLASSES = len(EMBRYO_CLASS_NAMES)


def load_monotone_csv(monotone_dir, patient_id):
    """
    Load one patient's monotone CSV.
    Returns:
        time: (T,) float, time in hours (NaN filled with ffill then bfill, then 0)
        label: (T,) int in [0, 17]
        onehot: (T, 18) float, standard one-hot (1 for current class, 0 else)
        valid_mask: (T,) bool, True only for frames after last 'starting' and before first 'ending'
        boundary: (T,) float, 1 at segment boundaries (label change), 0 else
        class_names: list of 18 names (from CSV)
    """
    path = os.path.join(monotone_dir, f"{patient_id}_monotone.csv")
    df = pd.read_csv(path)

    # Expected: frame_number, time_hours (or "time"), class, then 18 columns
    time_col = "time_hours" if "time_hours" in df.columns else "time"
    class_cols = [c for c in df.columns if c not in ("frame_number", time_col, "class")]
    if len(class_cols) != NUM_EMBRYO_CLASSES:
        class_cols = EMBRYO_CLASS_NAMES
    T = len(df)

    # Time: fill missing
    time = df[time_col].values.astype(float)
    if pd.isna(time).any():
        time = pd.Series(time).ffill().bfill().fillna(0).values.astype(np.float32)
    else:
        time = time.astype(np.float32)

    # Label: current class index from monotonic one-hot (the column with 1.0)
    mono = df[class_cols].values  # (T, 18)
    label = np.argmax(mono, axis=1).astype(np.int64)

    # Standard one-hot for target (1 for current, 0 else; -1 in mono -> 0)
    onehot = np.zeros((T, NUM_EMBRYO_CLASSES), dtype=np.float32)
    onehot[np.arange(T), label] = 1.0

    # Valid mask: after last 'starting', before first 'ending'
    class_str = df["class"].astype(str).values
    start_inds = np.where(class_str == "starting")[0]
    end_inds = np.where(class_str == "ending")[0]
    if len(start_inds) > 0:
        first_after_start = int(start_inds[-1]) + 1
    else:
        first_after_start = 0
    if len(end_inds) > 0:
        last_before_end = int(end_inds[0]) - 1
    else:
        last_before_end = T - 1
    valid_mask = np.zeros(T, dtype=bool)
    if first_after_start <= last_before_end:
        valid_mask[first_after_start : last_before_end + 1] = True

    # Boundary: 1 where label changes (and optionally smooth later)
    boundary = np.zeros(T, dtype=np.float32)
    for i in range(1, T):
        if label[i] != label[i - 1]:
            boundary[i] = 1.0
            boundary[i - 1] = 1.0  # both sides of transition
    if T > 0:
        boundary[0] = 1.0

    return time, label, onehot, valid_mask, boundary, class_cols


def get_embryo_data_dict(monotone_dir, patient_list):
    """Build per-patient data for embryo dataset. Each entry: time, label, onehot, valid_mask, boundary."""
    data_dict = {}
    for patient_id in tqdm(patient_list, desc="Loading embryo data"):
        path = os.path.join(monotone_dir, f"{patient_id}_monotone.csv")
        if not os.path.isfile(path):
            continue
        time, label, onehot, valid_mask, boundary, _ = load_monotone_csv(monotone_dir, patient_id)
        data_dict[patient_id] = {
            "time": torch.from_numpy(time).float(),
            "label": torch.from_numpy(label).long(),
            "onehot": torch.from_numpy(onehot).float(),
            "valid_mask": torch.from_numpy(valid_mask),
            "boundary": torch.from_numpy(boundary).float(),
            "length": len(time),
        }
    return data_dict


def collate_embryo(batch):
    """Pad sequences to max length in batch. Returns (time_feat, label, boundary, valid_mask, lengths, patient_ids)."""
    max_len = max(b["length"] for b in batch)
    B = len(batch)
    time_feat = batch[0]["time_feat"]
    feat_dim = time_feat.shape[0]
    device = time_feat.device if time_feat.is_cuda else None

    time_feats = torch.zeros(B, feat_dim, max_len, dtype=torch.float32)
    labels = torch.full((B, max_len), -100, dtype=torch.long)  # -100 ignore index
    boundaries = torch.zeros(B, 1, max_len, dtype=torch.float32)
    valid_masks = torch.zeros(B, max_len, dtype=torch.bool)
    lengths = []

    for i, b in enumerate(batch):
        T = b["length"]
        time_feats[i, :, :T] = b["time_feat"]
        labels[i, :T] = b["label"]
        boundaries[i, 0, :T] = b["boundary"]
        valid_masks[i, :T] = b["valid_mask"]
        lengths.append(T)

    return time_feats, labels, boundaries, valid_masks, lengths, [b["patient_id"] for b in batch]


class EmbryoTimeDataset(Dataset):
    """
    Embryo dataset: one sample per patient.
    Returns time as feature (1, T) or (2, T) with optional normalized position.
    Valid mask and boundary for masked loss.
    """

    def __init__(self, data_dict, num_classes, mode="train", use_position=True, use_sinusoidal=False):
        assert mode in ("train", "test")
        self.data_dict = data_dict
        self.patient_list = list(data_dict.keys())
        self.num_classes = num_classes
        self.mode = mode
        self.use_position = use_position
        self.use_sinusoidal = use_sinusoidal

    def _sinusoidal_time_features(self, time_hours, periods=None):
        if periods is None:
            periods = [10.0, 20.0, 40.0, 80.0, 160.0]
        feats = []
        for p in periods:
            feats.append(torch.sin(2 * math.pi * time_hours / p))
            feats.append(torch.cos(2 * math.pi * time_hours / p))
        return torch.stack(feats, dim=0)  # (2*len(periods), T)

    def __len__(self):
        return len(self.patient_list)

    def __getitem__(self, idx):
        patient_id = self.patient_list[idx]
        d = self.data_dict[patient_id]
        T = d["length"]
        time = d["time"]  # (T,)
        # Optional: normalize time to [0,1] per sequence to help generalization
        t_min, t_max = time.min().item(), time.max().item()
        if t_max > t_min:
            time_norm = (time - t_min) / (t_max - t_min)
        else:
            time_norm = torch.zeros_like(time)
        # Softly scaled absolute time (hours) so the model can learn absolute anchors.
        time_raw_scaled = time / 150.0

        if self.use_sinusoidal:
            # Replace simple time_norm channel with multi-scale sinusoidal features.
            fourier = self._sinusoidal_time_features(time)
            if self.use_position:
                pos = torch.linspace(0, 1, T, dtype=torch.float32, device=time.device)
                time_feat = torch.cat(
                    [fourier, pos.unsqueeze(0), time_raw_scaled.unsqueeze(0)],
                    dim=0,
                )  # (2*len(periods)+2, T)
            else:
                time_feat = torch.cat(
                    [fourier, time_raw_scaled.unsqueeze(0)],
                    dim=0,
                )  # (2*len(periods)+1, T)
        else:
            if self.use_position:
                pos = torch.linspace(0, 1, T, dtype=torch.float32, device=time.device)
                time_feat = torch.stack([time_norm, pos, time_raw_scaled], dim=0)  # (3, T)
            else:
                time_feat = torch.stack([time_norm, time_raw_scaled], dim=0)  # (2, T)

        boundary = d["boundary"].unsqueeze(0)  # (1, T)
        if boundary.max() > 0:
            boundary = boundary / boundary.max()

        return {
            "time_feat": time_feat,
            "label": d["label"],
            "boundary": boundary.squeeze(0),
            "valid_mask": d["valid_mask"],
            "length": T,
            "patient_id": patient_id,
            "time_hours": d["time"],
        }


def load_embryo_splits(splits_dir):
    """Load train and validation patient lists from splits/training_set.json and validation_set.json."""
    with open(os.path.join(splits_dir, "training_set.json")) as f:
        train_data = json.load(f)
    with open(os.path.join(splits_dir, "validation_set.json")) as f:
        val_data = json.load(f)
    return train_data["patients"], val_data["patients"]
