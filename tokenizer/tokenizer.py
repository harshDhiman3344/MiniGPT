
class CharTokenizer:

    def __init__(self, text):
        # Build vocabulary from unique characters
        chars = sorted(list(set(text)))

        # Character -> Integer
        self.stoi = {ch: i for i, ch in enumerate(chars)}

        # Integer -> Character
        self.itos = {i: ch for i, ch in enumerate(chars)}

        self.vocab_size = len(chars)

    def encode(self, text):
        return [self.stoi[ch] for ch in text]

    def decode(self, tokens):
        return ''.join(self.itos[token] for token in tokens)
