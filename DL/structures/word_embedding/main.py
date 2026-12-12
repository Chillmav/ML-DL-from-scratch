import torch
from DL.structures.word_embedding.word2vec import Word2Vec
from pathlib import Path
from collections import Counter
from torch.nn import CosineSimilarity

words = Path("DL/structures/word_embedding/data/text8").read_text(encoding="utf-8").split()[:1000000]
vocab = Counter(words)
vocab_size = len(vocab)

model = Word2Vec(vocab_size, embedding_dim=100)
model.load_state_dict(torch.load("DL/structures/word_embedding/data/word2vec.pt", weights_only=True))
model.eval()

top = sorted(vocab.items(), key=lambda x: x[1], reverse=True)
top_k = 10
print(top[:10])