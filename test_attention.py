
import torch

from model.attention import MultiHeadAttention


batch_size = 4
context_length = 8
embedding_dim = 128
num_heads = 4

# Random input
x = torch.randn(
    batch_size,
    context_length,
    embedding_dim
)

# Create multi-head attention
attention = MultiHeadAttention(
    embedding_dim=embedding_dim,
    num_heads=num_heads,
    context_length=context_length
)

# Forward pass
output = attention(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

print("\nNumber of heads:", num_heads)
print("Dimensions per head:", embedding_dim // num_heads)

print("\nMulti-head attention working!")
