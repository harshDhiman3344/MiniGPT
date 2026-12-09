
from tokenizer.tokenizer import CharTokenizer

text = "hello world! this is minigpt."

tokenizer = CharTokenizer(text)

encoded = tokenizer.encode(text)
decoded = tokenizer.decode(encoded)

print("Vocabulary:", tokenizer.stoi)
print("Vocabulary Size:", tokenizer.vocab_size)

print("\nOriginal:", text)
print("Encoded:", encoded)
print("Decoded:", decoded)

assert decoded == text

print("\nTokenizer working successfully!")
