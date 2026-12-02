"""LSTM over the shared observed event history, fused with shared context."""

import torch
from torch import nn


class PriceLSTM(nn.Module):
    def __init__(self, input_width=157, lstm_hidden_size=64, hidden_sizes=(64,), dropout=0.1):
        super().__init__()
        self.history_length = 14
        self.event_channels = 9
        self.context_width = 31
        self.sequence_width = self.history_length * self.event_channels
        if input_width != self.sequence_width + self.context_width:
            raise ValueError("Expected the shared 14x9 history plus 31 context inputs.")
        if not isinstance(lstm_hidden_size, int) or lstm_hidden_size <= 0:
            raise ValueError("LSTM hidden size must be a positive integer.")
        self.lstm = nn.LSTM(self.event_channels, lstm_hidden_size, batch_first=True)
        self.sequence_dropout = nn.Dropout(dropout)
        head = []
        previous = lstm_hidden_size + self.context_width
        for width in hidden_sizes:
            head.extend([nn.Linear(previous, width), nn.ReLU(), nn.Dropout(dropout)])
            previous = width
        head.append(nn.Linear(previous, 3))
        self.head = nn.Sequential(*head)

    def forward(self, inputs):
        # The first 126 inputs are the 14 events x 9 channels, oldest first;
        # reshape them into a (batch, 14, 9) sequence for the LSTM.
        sequence = inputs[:, :self.sequence_width].reshape(-1, self.history_length,
                                                          self.event_channels)
        # Read the history in time order and keep the final hidden state,
        # i.e. the LSTM's summary after the newest event.
        _, (hidden, _) = self.lstm(sequence)
        temporal = self.sequence_dropout(hidden[-1])
        # Join that summary with the 31 shared context values, then classify
        # into down / stable / up.
        return self.head(torch.cat([temporal, inputs[:, self.sequence_width:]], dim=1))
