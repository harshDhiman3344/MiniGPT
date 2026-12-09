
import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):

    def __init__(self, text, tokenizer, context_length=32):

        self.tokenizer = tokenizer
        self.context_length = context_length

        # Convert entire text into token IDs
        self.tokens = torch.tensor(
            tokenizer.encode(text),
            dtype=torch.long
        )

    def __len__(self):
        # Number of possible training sequences
        return len(self.tokens) - self.context_length

    def __getitem__(self, index):

        # Get a sequence of context_length + 1 tokens
        chunk = self.tokens[
            index : index + self.context_length + 1
        ]

        # Input: all tokens except the last
        x = chunk[:-1]

        # Target: all tokens except the first
        y = chunk[1:]

        return x, y
