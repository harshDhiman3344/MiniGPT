
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        context_length
    ):
        super().__init__()

        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # Combined Query, Key and Value projections
        self.qkv = nn.Linear(
            embedding_dim,
            3 * embedding_dim,
            bias=False
        )

        # Final output projection
        self.projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        # Causal mask
        self.register_buffer(
            "mask",
            torch.tril(
                torch.ones(context_length, context_length)
            )
        )

    def forward(self, x):

        B, T, C = x.shape

        # Generate Q, K and V together
        qkv = self.qkv(x)

        Q, K, V = qkv.chunk(3, dim=-1)

        # Split into multiple heads
        Q = Q.view(B, T, self.num_heads, self.head_dim)
        K = K.view(B, T, self.num_heads, self.head_dim)
        V = V.view(B, T, self.num_heads, self.head_dim)

        # Rearrange dimensions
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)

        # Attention scores
        scores = Q @ K.transpose(-2, -1)

        scores = scores / (self.head_dim ** 0.5)

        # Causal masking
        scores = scores.masked_fill(
            self.mask[:T, :T] == 0,
            float("-inf")
        )

        # Attention weights
        weights = F.softmax(scores, dim=-1)

        # Weighted values
        output = weights @ V

        # Combine heads
        output = output.transpose(1, 2).contiguous()

        output = output.view(B, T, C)

        # Final projection
        output = self.projection(output)

        return output
