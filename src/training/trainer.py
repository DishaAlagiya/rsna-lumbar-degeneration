"""
Trainer
- Runs epochs using engine.py
- Saves weights every N epochs (e.g., every 10)
- Saves best weights (based on val loss for baseline)
- Logs to JSON
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import torch

from src.training.engine import EngineConfig, train_one_epoch, validate_one_epoch


@dataclass
class TrainerConfig:
    epochs: int = 30
    save_every: int = 10
    out_dir: Path = Path("outputs/checkpoints")
    best_filename: str = "best.pth"
    log_filename: str = "checkpoints_log.json"


def _save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_loss: float,
    val_loss: float,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
        },
        path,
    )


def fit(
    model: torch.nn.Module,
    train_loader,
    val_loader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable,
    engine_cfg: EngineConfig,
    trainer_cfg: TrainerConfig,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
) -> Dict[str, float]:
    trainer_cfg.out_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    best_epoch = -1

    history = []
    best_path = trainer_cfg.out_dir / trainer_cfg.best_filename
    log_path = trainer_cfg.out_dir / trainer_cfg.log_filename

    for epoch in range(1, trainer_cfg.epochs + 1):
        print(f"\nEpoch {epoch}/{trainer_cfg.epochs}")

        train_metrics = train_one_epoch(model, train_loader, optimizer, loss_fn, engine_cfg)
        val_metrics = validate_one_epoch(model, val_loader, loss_fn, engine_cfg)

        train_loss = float(train_metrics["loss"])
        val_loss = float(val_metrics["loss"])

        print(f"Train loss: {train_loss:.4f}")
        print(f"Val loss:   {val_loss:.4f}")

        # Scheduler step (optional)
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        # Save every N epochs
        if trainer_cfg.save_every > 0 and (epoch % trainer_cfg.save_every == 0):
            ep_path = trainer_cfg.out_dir / f"epoch_{epoch:03d}.pth"
            _save_checkpoint(ep_path, model, optimizer, epoch, train_loss, val_loss)
            print(f"💾 Saved epoch weights: {ep_path}")

        # Save best
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            _save_checkpoint(best_path, model, optimizer, epoch, train_loss, val_loss)
            print(f"🏆 New best: epoch={epoch} val={val_loss:.4f} -> {best_path}")

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_epoch_so_far": best_epoch,
                "best_val_so_far": best_val,
            }
        )

        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(
                {"best_epoch": best_epoch, "best_val_loss": best_val, "history": history},
                f,
                indent=2,
            )

    print("\nTraining complete.")
    print(f"Best epoch: {best_epoch} | Best val loss: {best_val:.4f}")
    print(f"Best weights: {best_path}")
    print(f"Log file: {log_path}")

    return {"best_epoch": float(best_epoch), "best_val_loss": float(best_val)}