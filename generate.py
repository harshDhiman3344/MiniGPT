
import torch
import torch.nn.functional as F

from model.gpt import GPTModel


# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load trained checkpoint
checkpoint = torch.load(
    "checkpoints/minigpt_book.pth",
    map_location=DEVICE,
    weights_only=True
)

# Restore vocabulary
stoi = checkpoint["stoi"]
itos = checkpoint["itos"]

# Recreate the exact model architecture
model = GPTModel(
    vocab_size=checkpoint["vocab_size"],
    embedding_dim=checkpoint["embedding_dim"],
    context_length=checkpoint["context_length"],
    num_heads=checkpoint["num_heads"],
    num_layers=checkpoint["num_layers"]
).to(DEVICE)

# Load trained weights
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


# Convert text into token IDs
def encode(text):
    return [stoi[ch] for ch in text]


# Convert token IDs back into text
def decode(tokens):
    return "".join(itos[token] for token in tokens)


# Generate text
@torch.no_grad()
def generate(prompt, max_new_tokens=300, temperature=0.8):

    tokens = torch.tensor(
        [encode(prompt)],
        dtype=torch.long,
        device=DEVICE
    )

    for _ in range(max_new_tokens):

        # Keep the latest context
        context = tokens[:, -checkpoint["context_length"]:]

        # Predict next token
        logits = model(context)

        # Get predictions from final position
        logits = logits[:, -1, :]

        # Control randomness
        logits = logits / temperature

        # Convert scores to probabilities
        probabilities = F.softmax(logits, dim=-1)

        # Sample next token
        next_token = torch.multinomial(
            probabilities,
            num_samples=1
        )

        # Add generated token
        tokens = torch.cat((tokens, next_token), dim=1)

    return decode(tokens[0].tolist())


# Interactive terminal interface
print("\nMiniGPT is ready!")
print("Type 'exit' to quit.\n")

while True:

    prompt = input("You: ")

    if prompt.lower() == "exit":
        break

    try:
        result = generate(prompt)

        print("\nMiniGPT:", result[len(prompt):], "\n")

    except KeyError:
        print("\nMiniGPT doesn't recognize some characters in your prompt.\n")
