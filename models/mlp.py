"""Small MLP over the shared flattened history and context."""

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_width=157, hidden_sizes=(128, 64), dropout=0.1, classes=3):
        super().__init__()
        layers = []
        width = input_width
        for hidden in hidden_sizes:
            layers.extend([nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout)])
            width = hidden
        layers.append(nn.Linear(width, classes))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs)  # Raw logits: cross-entropy applies log-softmax.
