"""
Multi-target Cross Entropy for RSNA (25 targets × 3 classes)

Handles logits of shape (B, 25, 3)
Targets of shape (B, 25)
"""

import torch
import torch.nn.functional as F


def multi_target_ce_loss(logits, targets, class_weights=None):
    """
    logits:  (B, 25, 3)
    targets: (B, 25) with values 0,1,2
    """
    B, T, C = logits.shape

    logits = logits.view(B * T, C)
    targets = targets.view(B * T)

    if class_weights is not None:
        return F.cross_entropy(logits, targets, weight=class_weights)

    return F.cross_entropy(logits, targets)