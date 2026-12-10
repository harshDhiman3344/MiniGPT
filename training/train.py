
import torch
import torch.nn as nn
from pathlib import Path

from model.gpt import GPTModel
from tokenizer.tokenizer import CharTokenizer
from training.dataloader import create_dataloader


# -----------------------------
# Configuration
# -----------------------------

BATCH_SIZE = 4
CONTEXT_LENGTH = 64
EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2

LEARNING_RATE = 0.0003
EPOCHS = 5

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", DEVICE)


# -----------------------------
# Load book
# -----------------------------

book_path = Path("data/processed/book.txt")
text = book_path.read_text(encoding="utf-8")

if not text.strip():
    raise ValueError("Book text is empty!")

split_index = int(len(text) * 0.9)

train_text = text[:split_index]
val_text = text[split_index:]

tokenizer = CharTokenizer(text)

print("Vocabulary size:", tokenizer.vocab_size)


# -----------------------------
# Create DataLoaders
# -----------------------------

train_loader = create_dataloader(
    train_text,
    tokenizer,
    context_length=CONTEXT_LENGTH,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = create_dataloader(
    val_text,
    tokenizer,
    context_length=CONTEXT_LENGTH,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# -----------------------------
# Create GPT
# -----------------------------

model = GPTModel(
    vocab_size=tokenizer.vocab_size,
    embedding_dim=EMBEDDING_DIM,
    context_length=CONTEXT_LENGTH,
    num_heads=NUM_HEADS,
    num_layers=NUM_LAYERS
).to(DEVICE)

loss_function = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# -----------------------------
# Evaluate validation loss
# -----------------------------

def evaluate(model, loader):

    model.eval()
    total_loss = 0

    with torch.no_grad():
        for inputs, targets in loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            logits = model(inputs)

            loss = loss_function(
                logits.reshape(-1, tokenizer.vocab_size),
                targets.reshape(-1)
            )

            total_loss += loss.item()

    model.train()

    return total_loss / len(loader)


# -----------------------------
# Training loop
# -----------------------------

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for batch_number, (inputs, targets) in enumerate(train_loader):


        if batch_number % 20 == 0:
            print(
                f"Epoch {epoch + 1} | "
                f"Batch {batch_number}/{len(train_loader)}",
                flush=True
                )

        inputs = inputs.to(DEVICE)
        targets = targets.to(DEVICE)

        logits = model(inputs)

        loss = loss_function(
            logits.reshape(-1, tokenizer.vocab_size),
            targets.reshape(-1)
        )

        optimizer.zero_grad()
        loss.backward()

        # Prevent excessively large gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)
    val_loss = evaluate(model, val_loader)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f}"
    )


# -----------------------------
# Save model and tokenizer
# -----------------------------

Path("checkpoints").mkdir(exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab_size": tokenizer.vocab_size,
        "embedding_dim": EMBEDDING_DIM,
        "context_length": CONTEXT_LENGTH,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "stoi": tokenizer.stoi,
        "itos": tokenizer.itos
    },
    "checkpoints/minigpt_book.pth"
)

print("\nTraining complete!")
print("Model saved to checkpoints/minigpt_book.pth")
