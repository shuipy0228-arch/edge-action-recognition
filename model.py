"""PyTorch reference port of the temporal classifier. Returns logits."""

import torch.nn as nn


class PoseCNN(nn.Module):
    def __init__(self, classes=6):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Conv1d(34, 32, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool1d(2),
            nn.Dropout(0.3),
            nn.Conv1d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, classes),
        )

    def forward(self, frames):
        if frames.ndim != 3 or frames.shape[1:] != (11, 34):
            raise ValueError("expected [batch,11,34]")
        return self.classifier(frames.transpose(1, 2))
