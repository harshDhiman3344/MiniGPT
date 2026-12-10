
import torch.nn as nn

from model.attention import MultiHeadAttention
from model.feedforward import FeedForward


class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, context_length):
        super().__init__()

        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads,
            context_length
        )

        self.feedforward = FeedForward(embedding_dim)

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feedforward(self.norm2(x))

        return x
