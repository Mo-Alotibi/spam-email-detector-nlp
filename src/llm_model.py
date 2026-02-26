import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class TinyTransformer(nn.Module):
    """A tiny transformer encoder built from scratch to output sequence embeddings."""

    def __init__(self, vocab_size: int, embed_dim: int = 64, num_heads: int = 4, num_layers: int = 2,
                 max_len: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_encoder = PositionalEncoding(embed_dim, max_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=128, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len)
        embedded = self.embedding(x)
        embedded = embedded * math.sqrt(embedded.size(-1))
        embedded = self.pos_encoder(embedded)

        # Pass through Transformer blocks
        encoded = self.transformer_encoder(embedded)

        # Mean pooling to create a single context vector (embedding) for the text
        # Ignore padding tokens (0) for a purely rigorous pooling, but mean pool is sufficient here.
        mask = (x != 0).float().unsqueeze(-1)
        pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return pooled

    def get_embeddings(self, tokens_tensor: torch.Tensor) -> torch.Tensor:
        """Helper to safely extract embeddings."""
        self.eval()
        with torch.no_grad():
            return self.forward(tokens_tensor)
