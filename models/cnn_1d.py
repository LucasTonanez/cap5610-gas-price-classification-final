"""Temporal convolutions over the shared 14-event history, fused with context."""

import torch
from torch import nn


class TemporalCNN(nn.Module):
    def __init__(self, input_width=157, channels=(16, 32), hidden_sizes=(64,),
                 kernel_size=3, dropout=0.1):
        super().__init__()
        self.history_length = 14
        self.event_channels = 9
        self.context_width = 31
        self.sequence_width = self.history_length * self.event_channels
        if input_width != self.sequence_width + self.context_width:
            raise ValueError("Expected the shared 14x9 history plus 31 context inputs.")
        if (not channels or any(not isinstance(n, int) or n <= 0 for n in channels)
                or not isinstance(kernel_size, int) or kernel_size < 1 or kernel_size % 2 == 0):
            raise ValueError("Use positive channel widths and a positive odd kernel size.")
        layers = []
        previous = self.event_channels
        for width in channels:
            layers.extend([nn.Conv1d(previous, width, kernel_size, padding=kernel_size // 2),
                           nn.ReLU(), nn.Dropout(dropout)])
            previous = width
        self.temporal = nn.Sequential(*layers)
        head = []
        previous = channels[-1] * self.history_length + self.context_width
        for width in hidden_sizes:
            head.extend([nn.Linear(previous, width), nn.ReLU(), nn.Dropout(dropout)])
            previous = width
        head.append(nn.Linear(previous, 3))
        self.head = nn.Sequential(*head)

    def forward(self, inputs):
        # Same flattened data as MLP; restore [batch, channels, time] for Conv1d.
        sequence = inputs[:, :self.sequence_width].reshape(-1, self.history_length,
                                                          self.event_channels)
        temporal = self.temporal(sequence.transpose(1, 2)).flatten(start_dim=1)
        context = inputs[:, self.sequence_width:]
        return self.head(torch.cat([temporal, context], dim=1))
