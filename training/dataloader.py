
from torch.utils.data import DataLoader

from training.dataset import TextDataset


def create_dataloader(
    text,
    tokenizer,
    context_length=32,
    batch_size=4,
    shuffle=True
):
    # Create dataset
    dataset = TextDataset(
        text=text,
        tokenizer=tokenizer,
        context_length=context_length
    )

    # Create DataLoader
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=True
    )

    return loader
