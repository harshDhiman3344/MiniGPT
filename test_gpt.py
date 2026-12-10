
import torch

from model.gpt import GPTModel

# Model configuration
vocab_size = 50
batch_size = 4
context_length = 8
embedding_dim = 128

# Random input token IDs
x = torch.randint(
    0,
    vocab_size,
    (batch_size, context_length)
)

# Create GPT
model = GPTModel(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    context_length=context_length,
    num_heads=4,
    num_layers=4
)

# Forward pass
logits = model(x)

print("Input shape:", x.shape)
print("Output shape:", logits.shape)

print("\nTotal parameters:", sum(
    p.numel() for p in model.parameters()
))

print("\nGPT model working!")
