from __future__ import annotations

import torch
import torch.nn as nn


class ConvBiLSTMClassifier(nn.Module):
    def __init__(self, in_channels: int, num_labels: int, conv_channels: int = 64, lstm_hidden: int = 128, lstm_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, conv_channels, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(conv_channels, conv_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
        )
        self.encoder = nn.LSTM(
            input_size=conv_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(lstm_hidden * 2, num_labels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.transpose(1, 2)
        x, _ = self.encoder(x)
        pooled = x.mean(dim=1)
        return self.head(pooled)
