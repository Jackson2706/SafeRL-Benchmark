import torch
from torch import nn


class CausalContextEncoder(nn.Module):
    def __init__(self, inputs, width, heads, length):
        super().__init__()
        self.project = nn.Linear(inputs, width)
        self.position = nn.Embedding(length, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 2,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)

    def forward(self, tokens, valid):
        length = tokens.shape[1]
        positions = torch.arange(length, device=tokens.device)
        causal_mask = torch.ones((length, length), device=tokens.device, dtype=torch.bool).triu(1)
        features = self.project(tokens) + self.position(positions)
        return self.layers(features, mask=causal_mask, src_key_padding_mask=~valid)
