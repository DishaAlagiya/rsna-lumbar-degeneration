from pathlib import Path
import torch
from torch.utils.data import DataLoader

from src.datasets.study_aggregator import (
    SplitConfig,
    make_study_splits,
    save_splits,
    describe_splits,
)

from src.datasets.rsna_slice_dataset import RSNASliceDataset, SliceDatasetConfig
from src.models.baseline_2d_cnn import Baseline2DCNN
from src.losses.multi_target_ce import multi_target_ce_loss
from src.training.engine import EngineConfig
from src.training.trainer import TrainerConfig, fit


def generate_splits():
    train_csv = Path("data/raw/train.csv")
    out_path = Path("data/processed/splits.json")

    if not out_path.exists():
        cfg = SplitConfig(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)
        splits = make_study_splits(train_csv, cfg)
        save_splits(splits, out_path)

        print(describe_splits(splits))
        print(f"Saved to: {out_path}")
    else:
        print("Splits already exist. Skipping generation.")


def train():
    data_root = Path("data/raw")
    splits_path = Path("data/processed/splits.json")

    train_cfg = SliceDatasetConfig(
        data_root=data_root,
        splits_path=splits_path,
        split="train",
        target_size=(256, 256),
        normalize="percentile",
        cache_mode="disk",
        cache_dir=Path("data/processed/volumes_cache"),
    )

    val_cfg = SliceDatasetConfig(
        data_root=data_root,
        splits_path=splits_path,
        split="val",
        target_size=(256, 256),
        normalize="percentile",
        cache_mode="disk",
        cache_dir=Path("data/processed/volumes_cache"),
    )

    train_ds = RSNASliceDataset(train_cfg)
    val_ds = RSNASliceDataset(val_cfg)

    train_loader = DataLoader(
        train_ds,
        batch_size=8,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=8,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = Baseline2DCNN(num_targets=25, num_classes=3)

    engine_cfg = EngineConfig(
        device="cuda" if torch.cuda.is_available() else "cpu",
        use_amp=True,
        grad_clip_norm=1.0,
    )

    model = model.to(engine_cfg.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    class_weights = torch.tensor([1.0, 2.0, 4.0]).to(engine_cfg.device)

    def loss_fn(logits, targets):
        return multi_target_ce_loss(logits, targets, class_weights=class_weights)

    trainer_cfg = TrainerConfig(
        epochs=30,
        save_every=10,
    )

    fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        engine_cfg=engine_cfg,
        trainer_cfg=trainer_cfg,
        scheduler=None,
    )


if __name__ == "__main__":
    generate_splits()
    train()