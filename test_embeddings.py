
import torch

from model.embeddings import TokenAndPositionEmbedding


# Model configuration
vocab_size = 30
embedding_dim = 128
context_length = 8
batch_size = 4

# Create embedding layer
embedding = TokenAndPositionEmbedding(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    context_length=context_length
)

# Dummy token IDs
x = torch.randint(
    0,
    vocab_size,
    (batch_size, context_length)
)

# Pass through embedding layer
output = embedding(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

print("\nFirst token embedding:")
print(output[0][0])

print("\nEmbedding dimension:", output.shape[-1])
