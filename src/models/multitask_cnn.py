import torch
import torch.nn as nn


class MultiTaskSewerCNN(nn.Module):
    """Multi-Task 1D-CNN predicting continuous blockage distance in meters (regression)

    and 4-class clog severity logits (classification) from (Batch, 1, 4000) acoustic tensors.
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 4):
        super().__init__()

        # Backbone: 4 sequential 1D convolutional blocks
        # Conv1d -> BatchNorm1d -> ReLU -> MaxPool1d
        # Scaling channels 1 -> 32 -> 64 -> 128 -> 256 with kernels 15 -> 9 -> 5 -> 3
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=15, stride=1, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        self.block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=9, stride=1, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        self.block3 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        self.block4 = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()

        # Regression Head (distance_head): Linear(256, 64) -> ReLU -> Linear(64, 1)
        self.distance_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

        # Classification Head (class_head): Linear(256, 64) -> ReLU -> Linear(64, 4)
        self.class_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input acoustic tensor of shape (Batch, 1, 4000)

        Returns:
            dist_pred: Tensor of shape (Batch, 1) predicting distance in meters
            class_logits: Tensor of shape (Batch, 4) outputting unnormalized class logits
        """
        feat = self.block1(x)
        feat = self.block2(feat)
        feat = self.block3(feat)
        feat = self.block4(feat)

        pooled = self.pool(feat)
        flat = self.flatten(pooled)

        dist_pred = self.distance_head(flat)
        class_logits = self.class_head(flat)

        return dist_pred, class_logits

