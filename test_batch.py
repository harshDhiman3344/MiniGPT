
from tokenizer.tokenizer import CharTokenizer
from training.dataloader import create_dataloader

text = "hello world! this is minigpt. " * 100

tokenizer = CharTokenizer(text)

loader = create_dataloader(
    text=text,
    tokenizer=tokenizer,
    context_length=8,
    batch_size=4
)

# Get one batch
x, y = next(iter(loader))

print("Input:")
print(x)

print("\nTarget:")
print(y)

print("\nInput shape:", x.shape)
print("Target shape:", y.shape)

print("\nDecoded first input:")
print(tokenizer.decode(x[0].tolist()))

print("\nDecoded first target:")
print(tokenizer.decode(y[0].tolist()))
