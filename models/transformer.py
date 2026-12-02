"""Transformer over observed price events with sinusoidal positions."""
import math
import torch
from torch import nn

class PriceTransformer(nn.Module):
    def __init__(self, input_width=157, d_model=32, heads=4, layers=2,
                 feedforward=64, hidden_sizes=(64,), dropout=0.1):
        super().__init__()
        if input_width != 157:
            raise ValueError("Expected 14x9 history plus 31 context inputs.")
        if any(type(v) is not int or v < 1 for v in (d_model, heads, layers, feedforward)):
            raise ValueError("Dimensions must be positive integers.")
        if d_model % 2 or d_model % heads:
            raise ValueError("Use an even width divisible by the head count.")
        self.projection = nn.Linear(9, d_model)
        positions = torch.arange(14, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.) / d_model))
        encoding = torch.zeros(14, d_model)
        encoding[:, 0::2] = torch.sin(positions * frequencies)
        encoding[:, 1::2] = torch.cos(positions * frequencies)
        self.register_buffer("positions", encoding)
        # Separate construction gives each encoder layer independent initial weights.
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, heads, feedforward, dropout,
                                       batch_first=True) for _ in range(layers)])
        head = []
        previous = d_model + 31
        for width in hidden_sizes:
            head.extend([nn.Linear(previous, width), nn.ReLU(), nn.Dropout(dropout)])
            previous = width
        head.append(nn.Linear(previous, 3))
        self.head = nn.Sequential(*head)

    def forward(self, inputs):
        sequence = inputs[:, :126].reshape(-1, 14, 9)
        encoded = self.projection(sequence) + self.positions
        # Every token is observed history, so no causal mask is required.
        for layer in self.layers:
            encoded = layer(encoded)
        return self.head(torch.cat([encoded[:, -1], inputs[:, 126:]], dim=1))
