from collections import Counter
import json


class SimpleTokenizer:
    def __init__(self, vocab_size: int = 5000, max_len: int = 128):
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}

    def fit(self, texts: list):
        """Builds vocabulary from text corpus."""
        all_words = " ".join(texts).split()
        word_counts = Counter(all_words)
        common_words = word_counts.most_common(self.vocab_size - 2)

        for idx, (word, _) in enumerate(common_words, start=2):
            self.word2idx[word] = idx
            self.idx2word[idx] = word

    def encode(self, text: str) -> list:
        """Converts text to integer tokens with padding/truncation."""
        tokens = [self.word2idx.get(w, 1) for w in text.split()]
        if len(tokens) > self.max_len:
            return tokens[:self.max_len]
        return tokens + [0] * (self.max_len - len(tokens))

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump({'w2i': self.word2idx, 'max_len': self.max_len}, f)

    def load(self, path: str):
        with open(path, 'r') as f:
            data = json.load(f)
            self.word2idx = data['w2i']
            self.max_len = data['max_len']
            self.idx2word = {v: k for k, v in self.word2idx.items()}
