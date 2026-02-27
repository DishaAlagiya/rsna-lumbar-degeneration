"""
RSNA Lumbar Spine - 2D Slice Dataset (Kaggle-Ready, Corrected)
Phase 2: Dataset Layer

KEY FIXES (Production-grade):
1) Disk caching of preprocessed volumes (no repeated DICOM loading)
2) Precompute series selection ONCE and FILTER invalid studies out
3) Lazy cache creation (build/cache on first access)
4) Resize full volume to target_size BEFORE normalization and caching
5) Volume-level normalization supports percentile clipping (recommended)
6) Split validation (no leakage)
7) Safe __getitem__ error handling (no training crash)

NOTE (Kaggle):
- Prefer cache_dir under /kaggle/working (writeable, fast)
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
import cv2

from src.preprocessing.series_grouper import get_series_folders
from src.preprocessing.preprocessing_pipeline import build_volume_from_series


@dataclass(frozen=True)
class SliceDatasetConfig:
    data_root: Path = Path("data/raw")  # contains train.csv + train_images/
    splits_path: Path = Path("data/processed/splits.json")
    split: str = "train"  # "train" | "val" | "test"

    # Required for batching consistency
    target_size: Tuple[int, int] = (256, 256)  # (H, W)

    # Normalization (align with MRI best practice)
    normalize: str = "percentile"  # "percentile" | "minmax" | "none"
    percentile_clip: Tuple[float, float] = (1.0, 99.0)  # used if normalize="percentile"

    # Series selection baseline
    series_selection: str = "max_slices"

    # Caching
    cache_mode: str = "disk"  # "disk" | "none"
    cache_dir: Path = Path("data/processed/volumes_cache")  # Kaggle: /kaggle/working/volumes_cache

    # ✅ NEW: bump this if you change preprocessing logic, to avoid stale caches
    cache_version: str = "v1"


class RSNASliceDataset(Dataset):
    """
    2D baseline dataset:
      - one sample per study
      - chooses one series per study (baseline: series with most slices)
      - builds full volume -> resize -> normalize -> cache to disk
      - returns center slice as 2D input
      - returns all 25 labels as int64 vector
    """

    def __init__(self, cfg: SliceDatasetConfig):
        self.cfg = cfg

        if cfg.split not in ("train", "val", "test"):
            raise ValueError(f"split must be train/val/test, got: {cfg.split}")

        self.train_csv_path = cfg.data_root / "train.csv"
        self.train_images_root = cfg.data_root / "train_images"

        if not self.train_csv_path.exists():
            raise FileNotFoundError(f"train.csv not found: {self.train_csv_path}")
        if not self.train_images_root.exists():
            raise FileNotFoundError(f"train_images not found: {self.train_images_root}")
        if not cfg.splits_path.exists():
            raise FileNotFoundError(f"splits.json not found: {cfg.splits_path}")

        # Cache directory
        if cfg.cache_mode == "disk":
            cfg.cache_dir.mkdir(parents=True, exist_ok=True)

        # Load + validate splits, then load labels filtered by split
        self._load_and_validate_splits()
        self._load_labels()

        # Precompute series paths ONCE
        print(f"[{cfg.split.upper()}] Selecting series for each study...")
        self._precompute_series_selection()

        # FILTER df to only valid studies
        valid_ids = set(self.series_paths.keys())
        before = len(self.df)
        self.df = self.df[self.df["study_id"].isin(valid_ids)].reset_index(drop=True)
        after = len(self.df)

        if after == 0:
            raise RuntimeError(
                "After filtering to valid series paths, dataset is empty. "
                "Check train_images path + study_id structure."
            )

        if after != before:
            print(f"[{cfg.split.upper()}] Filtered out {before - after} studies with no valid series.")

        print(f"✓ Dataset ready: {len(self.df)} samples")

    # ---------------------------
    # Split + Label handling
    # ---------------------------

    def _load_and_validate_splits(self):
        with open(self.cfg.splits_path, "r", encoding="utf-8") as f:
            splits = json.load(f)

        split_ids = splits.get(self.cfg.split, [])
        if not split_ids:
            raise ValueError(f"No study_ids for split '{self.cfg.split}' in splits.json")

        self.split_ids = set(map(str, split_ids))

        train_ids = set(map(str, splits.get("train", [])))
        val_ids = set(map(str, splits.get("val", [])))
        test_ids = set(map(str, splits.get("test", [])))

        if train_ids & val_ids:
            raise ValueError(f"❌ Train/Val overlap: {len(train_ids & val_ids)} studies")
        if train_ids & test_ids:
            raise ValueError(f"❌ Train/Test overlap: {len(train_ids & test_ids)} studies")
        if val_ids & test_ids:
            raise ValueError(f"❌ Val/Test overlap: {len(val_ids & test_ids)} studies")

        print("✓ Split validation passed:")
        print(f"  Train: {len(train_ids)} studies")
        print(f"  Val:   {len(val_ids)} studies")
        print(f"  Test:  {len(test_ids)} studies")

    def _load_labels(self):
        df = pd.read_csv(self.train_csv_path)

        if "study_id" not in df.columns:
            raise ValueError("train.csv must contain 'study_id' column")

        df["study_id"] = df["study_id"].astype(str)
        df = df[df["study_id"].isin(self.split_ids)].reset_index(drop=True)

        if len(df) == 0:
            raise ValueError(f"No data after filtering train.csv by split '{self.cfg.split}'")

        self.target_cols = [c for c in df.columns if c != "study_id"]
        if len(self.target_cols) != 25:
            raise ValueError(f"Expected 25 target columns, got {len(self.target_cols)}")

        self.df = df[["study_id"] + self.target_cols].copy()

    # ---------------------------
    # Series selection
    # ---------------------------

    def _precompute_series_selection(self):
        self.series_paths: Dict[str, Path] = {}

        for study_id in tqdm(self.df["study_id"].unique(), desc="Selecting series"):
            try:
                self.series_paths[study_id] = self._pick_series_folder(study_id)
            except Exception as e:
                print(f"[WARNING] Failed to select series for {study_id}: {e}")

        print(f"✓ Precomputed series paths for {len(self.series_paths)} studies")

    def _pick_series_folder(self, study_id: str) -> Path:
        study_path = self.train_images_root / study_id
        series_folders = get_series_folders(str(study_path))

        if self.cfg.series_selection == "max_slices":
            best = None
            best_count = -1
            for s in series_folders:
                count = len(list(s.glob("*.dcm")))
                if count > best_count:
                    best_count = count
                    best = s
            if best is None:
                raise ValueError(f"No usable series for study {study_id}")
            return best

        raise ValueError(f"Unknown series_selection: {self.cfg.series_selection}")

    # ---------------------------
    # Caching helpers
    # ---------------------------

    def _cache_key(self, study_id: str, series_path: Path) -> str:
        h, w = self.cfg.target_size
        p_lo, p_hi = self.cfg.percentile_clip
        key_str = (
            f"{self.cfg.cache_version}|{study_id}|{series_path.as_posix()}|"
            f"{h}x{w}|norm={self.cfg.normalize}|p={p_lo}-{p_hi}"
        )
        return hashlib.md5(key_str.encode("utf-8")).hexdigest()

    def _cache_path(self, study_id: str, series_path: Path) -> Path:
        key = self._cache_key(study_id, series_path)
        return self.cfg.cache_dir / f"{study_id}_{key}.npy"

    # ---------------------------
    # Volume preprocessing
    # ---------------------------

    def _resize_volume(self, vol: np.ndarray) -> np.ndarray:
        h, w = self.cfg.target_size
        resized = [cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR) for s in vol]
        return np.stack(resized, axis=0)

    def _normalize_volume(self, vol: np.ndarray) -> np.ndarray:
        x = vol.astype(np.float32)

        if self.cfg.normalize == "none":
            return x

        if self.cfg.normalize == "minmax":
            mn = float(x.min())
            mx = float(x.max())
            if mx > mn:
                return (x - mn) / (mx - mn)
            return x - mn

        if self.cfg.normalize == "percentile":
            p_lo, p_hi = self.cfg.percentile_clip
            lo = float(np.percentile(x, p_lo))
            hi = float(np.percentile(x, p_hi))
            x = np.clip(x, lo, hi)
            if hi > lo:
                x = (x - lo) / (hi - lo)
            else:
                x = x - lo
            return x

        raise ValueError(f"Unknown normalize mode: {self.cfg.normalize}")

    def _load_or_build_volume(self, study_id: str) -> np.ndarray:
        series_path = self.series_paths.get(study_id)
        if series_path is None:
            raise ValueError(f"No series path for study_id={study_id}")

        # Disk cache
        if self.cfg.cache_mode == "disk":
            cache_path = self._cache_path(study_id, series_path)
            if cache_path.exists():
                # ✅ Kaggle-friendly: memory-map
                return np.load(cache_path, mmap_mode="r")

        # Build from DICOM series
        vol, _ = build_volume_from_series(series_path)  # (D, H, W)

        # Resize full volume FIRST
        vol = self._resize_volume(vol)

        # Normalize volume (percentile recommended)
        vol = self._normalize_volume(vol)

        # ✅ FIXED: safe temp save (must end with .npy)
        if self.cfg.cache_mode == "disk":
            cache_path = self._cache_path(study_id, series_path)
            tmp_path = cache_path.with_name(cache_path.stem + ".tmp.npy")
            np.save(tmp_path, vol)
            tmp_path.replace(cache_path)

        return vol

    # ---------------------------
    # PyTorch Dataset
    # ---------------------------

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        try:
            row = self.df.iloc[idx]
            study_id = row["study_id"]

            target = row[self.target_cols].to_numpy(dtype=np.int64)
            target_t = torch.from_numpy(target)

            vol = self._load_or_build_volume(study_id)  # (D, H, W)

            center_idx = int(vol.shape[0] // 2)
            img = np.asarray(vol[center_idx], dtype=np.float32)  # ensure normal ndarray

            img_t = torch.from_numpy(img).unsqueeze(0).float()  # [1, H, W]
            return img_t, target_t

        except Exception as e:
            print(f"[ERROR] Failed idx={idx}: {e}")
            h, w = self.cfg.target_size
            dummy_img = torch.zeros((1, h, w), dtype=torch.float32)
            dummy_target = torch.zeros((25,), dtype=torch.long)
            return dummy_img, dummy_target