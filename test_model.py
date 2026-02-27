from pathlib import Path
import torch

from src.models.baseline_2d_cnn import Baseline2DCNN
from src.losses.multi_target_ce import multi_target_ce_loss


def main():
    print("Testing Baseline2DCNN forward + loss...")

    # Model
    model = Baseline2DCNN(num_targets=25, num_classes=3)
    model.eval()

    # Dummy batch
    B, H, W = 2, 256, 256
    x = torch.randn(B, 1, H, W)

    # Forward
    with torch.no_grad():
        logits = model(x)

    print("Logits shape:", tuple(logits.shape))
    assert logits.shape == (B, 25, 3), "❌ Output shape mismatch!"

    # Dummy targets (0/1/2) for each of 25 outputs
    y = torch.randint(low=0, high=3, size=(B, 25), dtype=torch.long)

    # Loss
    loss = multi_target_ce_loss(logits, y)
    print("Loss computed:", float(loss))
    assert torch.isfinite(loss), "❌ Loss is not finite!"

    # Softmax sanity check (ONLY for inference/probabilities)
    probs = torch.softmax(logits, dim=-1)
    sums = probs.sum(dim=-1)  # (B, 25)
    print("Softmax sum check (min/max):", float(sums.min()), float(sums.max()))
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5), "❌ Softmax does not sum to 1!"

    print("✅ test_model.py PASSED")


if __name__ == "__main__":
    main()