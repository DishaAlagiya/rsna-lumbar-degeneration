from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitConfig:
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42


def _validate_ratios(cfg: SplitConfig) -> None:
    total = cfg.train_ratio + cfg.val_ratio + cfg.test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0. Got {total:.6f} "
            f"({cfg.train_ratio}, {cfg.val_ratio}, {cfg.test_ratio})"
        )
    if min(cfg.train_ratio, cfg.val_ratio, cfg.test_ratio) <= 0:
        raise ValueError("All split ratios must be > 0.")


def make_study_splits(
    train_csv_path: Path,
    cfg: SplitConfig,
) -> Dict[str, List[str]]:
    """
    Create a 70/15/15 split by STUDY ID.

    Parameters
    ----------
    train_csv_path : Path
        Path to Kaggle train.csv (must contain 'study_id' column)
    cfg : SplitConfig
        Ratios + seed

    Returns
    -------
    splits : dict
        {"train": [...], "val": [...], "test": [...]}
    """
    _validate_ratios(cfg)

    df = pd.read_csv(train_csv_path)
    if "study_id" not in df.columns:
        raise ValueError(f"'study_id' column not found in {train_csv_path}")

    study_ids = df["study_id"].astype(str).unique().tolist()
    if len(study_ids) == 0:
        raise ValueError("No study_ids found in train.csv")

    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(study_ids)

    n = len(study_ids)
    n_train = int(round(cfg.train_ratio * n))
    n_val = int(round(cfg.val_ratio * n))
    # ensure total sums exactly
    n_test = n - n_train - n_val

    train_ids = study_ids[:n_train]
    val_ids = study_ids[n_train:n_train + n_val]
    test_ids = study_ids[n_train + n_val:]

    return {"train": train_ids, "val": val_ids, "test": test_ids}


def save_splits(splits: Dict[str, List[str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
        

def load_splits(splits_path: Path) -> Dict[str, List[str]]:
    with open(splits_path, "r", encoding="utf-8") as f:
        return json.load(f)


def describe_splits(splits: Dict[str, List[str]]) -> str:
    train_n = len(splits.get("train", []))
    val_n = len(splits.get("val", []))
    test_n = len(splits.get("test", []))
    total = train_n + val_n + test_n
    return (
        f"Splits (by study_id):\n"
        f"  Train: {train_n}\n"
        f"  Val:   {val_n}\n"
        f"  Test:  {test_n}\n"
        f"  Total: {total}\n"
    )