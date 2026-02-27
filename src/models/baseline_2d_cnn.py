import torch
import torch.nn as nn
import torch.nn.functional as F


class Baseline2DCNN(nn.Module):
    """
    Baseline 2D CNN for RSNA.

    Input:  (B, 1, H, W)  e.g. (B,1,256,256)
    Output: (B, 25, 3)
    """

    def __init__(self, num_targets: int = 25, num_classes: int = 3):
        super().__init__()
        self.num_targets = num_targets
        self.num_classes = num_classes

        self.features = nn.Sequential(
            # 256 -> 128
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # 128 -> 64
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # 64 -> 32
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # 32 -> 16
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        # Keep spatial grid instead of 1x1: (B,256,16,16) -> (B,256,8,8)
        self.spatial_pool = nn.AdaptiveAvgPool2d((8, 8))

        # small head
        self.head = nn.Sequential(
            nn.Flatten(),                      # 256*8*8 = 16384
            nn.Linear(256 * 8 * 8, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(1024, num_targets * num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.spatial_pool(x)
        x = self.head(x)
        b = x.shape[0]
        return x.view(b, self.num_targets, self.num_classes)