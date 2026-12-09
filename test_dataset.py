
from tokenizer.tokenizer import CharTokenizer
from training.dataset import TextDataset

text = "hello world! this is minigpt. " * 20

tokenizer = CharTokenizer(text)

dataset = TextDataset(
    text=text,
    tokenizer=tokenizer,
    context_length=8
)

print("Dataset size:", len(dataset))

x, y = dataset[0]

print("\nInput IDs: ", x)
print("Target IDs:", y)

print("\nInput text: ", tokenizer.decode(x.tolist()))
print("Target text:", tokenizer.decode(y.tolist()))

print("\nInput shape:", x.shape)
print("Target shape:", y.shape)
