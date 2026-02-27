"""
Training Engine (Kaggle-ready)
- train_one_epoch
- validate_one_epoch
Supports:
- GPU
- AMP mixed precision (autocast)
- GradScaler for training only (correct usage)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


@dataclass
class EngineConfig:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = True
    grad_clip_norm: Optional[float] = 1.0  # None disables clipping


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    cfg: EngineConfig,
) -> Dict[str, float]:
    model.train()

    use_cuda = cfg.device.startswith("cuda")
    use_amp = bool(cfg.use_amp and use_cuda)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    running_loss = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc="Train", leave=False)
    for imgs, targets in pbar:
        imgs = imgs.to(cfg.device, non_blocking=True)
        targets = targets.to(cfg.device, non_blocking=True)

        bs = imgs.size(0)
        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(imgs)
            loss = loss_fn(logits, targets)

        scaler.scale(loss).backward()

        # Grad clipping (safe order)
        if cfg.grad_clip_norm is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)

        scaler.step(optimizer)
        scaler.update()

        running_loss += float(loss.item()) * bs
        total_samples += bs
        pbar.set_postfix(loss=float(loss.item()))

    avg_loss = running_loss / max(total_samples, 1)
    return {"loss": avg_loss, "num_samples": float(total_samples)}


@torch.no_grad()
def validate_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn,
    cfg: EngineConfig,
) -> Dict[str, float]:
    model.eval()

    use_cuda = cfg.device.startswith("cuda")
    use_amp = bool(cfg.use_amp and use_cuda)

    running_loss = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc="Val", leave=False)
    for imgs, targets in pbar:
        imgs = imgs.to(cfg.device, non_blocking=True)
        targets = targets.to(cfg.device, non_blocking=True)

        bs = imgs.size(0)

        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(imgs)
            loss = loss_fn(logits, targets)

        running_loss += float(loss.item()) * bs
        total_samples += bs
        pbar.set_postfix(loss=float(loss.item()))

    avg_loss = running_loss / max(total_samples, 1)
    return {"loss": avg_loss, "num_samples": float(total_samples)}