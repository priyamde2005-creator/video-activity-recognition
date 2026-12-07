import torch
import torch.nn as nn
from torchvision import models


class CNNLSTM(nn.Module):
    """CNN extracts per-frame features, LSTM models them over time."""

    def __init__(self, num_classes, hidden=256, layers=1, dropout=0.4, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        self.feat_dim = backbone.fc.in_features  # 512
        backbone.fc = nn.Identity()
        self.cnn = backbone
        self.lstm = nn.LSTM(self.feat_dim, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        # x: (B, T, C, H, W)
        b, t, c, h, w = x.shape
        feats = self.cnn(x.view(b * t, c, h, w)).view(b, t, -1)
        out, _ = self.lstm(feats)
        return self.fc(self.drop(out[:, -1]))
