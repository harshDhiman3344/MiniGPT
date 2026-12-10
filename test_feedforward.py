
import torch
from model.feedforward import FeedForward

batch_size = 4
context_length = 8
embedding_dim = 128

x = torch.randn(batch_size, context_length, embedding_dim)

feedforward = FeedForward(embedding_dim)
output = feedforward(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)

print("\nFeed-forward network working!")
