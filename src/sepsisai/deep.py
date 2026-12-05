"""Causal (future-blind) sequence models: GRU and Transformer.

Both models produce a risk logit for every hour, and the output at hour t depends only on
the inputs of hours 0..t (checked by tests/test_deep.py).
"""

import torch
from torch import nn


class GRUModel(nn.Module):
    """One-directional GRU: steps forward, summarizing the patient's history in a "memory" vector."""

    def __init__(self, d_in: int, hidden: int = 128, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.inp(x))
        return self.head(h).squeeze(-1)


class CausalTransformer(nn.Module):
    """Transformer encoder + causal mask: each hour can only "look at" itself and earlier hours."""

    def __init__(self, d_in: int, d_model: int = 64, heads: int = 4, layers: int = 2,
                 dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.max_len = max_len
        self.inp = nn.Linear(d_in, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        pos = torch.arange(T, device=x.device).clamp(max=self.max_len - 1)
        h = self.inp(x) + self.pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        h = self.encoder(h, mask=mask, is_causal=True)
        return self.head(h).squeeze(-1)


MODELS = {"gru": GRUModel, "transformer": CausalTransformer}
