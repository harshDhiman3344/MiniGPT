
import torch
import torch.nn as nn

from model.embeddings import TokenAndPositionEmbedding
from model.transformer_block import TransformerBlock


class GPTModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        context_length=128,
        num_heads=4,
        num_layers=4
    ):
        super().__init__()

        # Token and positional embeddings
        self.embedding = TokenAndPositionEmbedding(
            vocab_size,
            embedding_dim,
            context_length
        )

        # Stack multiple Transformer blocks
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    embedding_dim,
                    num_heads,
                    context_length
                )
                for _ in range(num_layers)
            ]
        )

        # Final normalization
        self.final_norm = nn.LayerNorm(embedding_dim)

        # Predict scores for every token in vocabulary
        self.language_head = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, x):
        x = self.embedding(x)

        x = self.blocks(x)

        x = self.final_norm(x)

        logits = self.language_head(x)

        return logits
