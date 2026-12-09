
import torch

from model.attention import SelfAttention

# Configuration
batch_size = 4
context_length = 8
embedding_dim = 128

# Random input embeddings
x = torch.randn(
    batch_size,
    context_length,
    embedding_dim
)

# Create attention layer
attention = SelfAttention(
    embedding_dim=embedding_dim,
    context_length=context_length
)

# Forward pass
output = attention(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

print("\nFirst token output:")
print(output[0][0])

print("\nSelf-attention working!")