
from pathlib import Path

from tokenizer.tokenizer import CharTokenizer
from training.dataloader import create_dataloader


# Load extracted book
book_path = Path("data/processed/book.txt")

text = book_path.read_text(encoding="utf-8")

if not text.strip():
    raise ValueError("The extracted book is empty!")

# Split book: 90% training, 10% validation
split_index = int(len(text) * 0.9)

train_text = text[:split_index]
val_text = text[split_index:]

# Build tokenizer using the complete book vocabulary
tokenizer = CharTokenizer(text)

print("Book loaded successfully!")
print("Total characters:", len(text))
print("Training characters:", len(train_text))
print("Validation characters:", len(val_text))
print("Vocabulary size:", tokenizer.vocab_size)

# Create data loaders
context_length = 128
batch_size = 16

train_loader = create_dataloader(
    train_text,
    tokenizer,
    context_length=context_length,
    batch_size=batch_size,
    shuffle=True
)

val_loader = create_dataloader(
    val_text,
    tokenizer,
    context_length=context_length,
    batch_size=batch_size,
    shuffle=False
)

# Inspect one batch
inputs, targets = next(iter(train_loader))

print("\nTraining batch:")
print("Input shape:", inputs.shape)
print("Target shape:", targets.shape)

# Decode a sample to verify tokenization
print("\nDecoded input sample:")
print(tokenizer.decode(inputs[0].tolist()))

print("\nDecoded target sample:")
print(tokenizer.decode(targets[0].tolist()))
