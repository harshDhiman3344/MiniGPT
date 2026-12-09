
import torch
import torch.nn as nn


class TokenAndPositionEmbedding(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        context_length
    ):
        super().__init__()

        # Converts token IDs into learnable vectors
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        # Learns a vector for each position
        self.position_embedding = nn.Embedding(
            context_length,
            embedding_dim
        )

    def forward(self, x):

        # x shape: (batch_size, sequence_length)

        batch_size, sequence_length = x.shape

        # Token embeddings
        token_embeds = self.token_embedding(x)

        # Position IDs: 0, 1, 2, ..., sequence_length-1
        positions = torch.arange(
            sequence_length,
            device=x.device
        )

        # Positional embeddings
        position_embeds = self.position_embedding(positions)

        # Combine both embeddings
        embeddings = token_embeds + position_embeds

        return embeddings
