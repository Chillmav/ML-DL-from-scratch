import torch
from pathlib import Path
from collections import Counter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Word2Vec(torch.nn.Module):

    def __init__(self, vocab_size:int, embedding_dim:int):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, embedding_dim)
        self.output = torch.nn.Linear(embedding_dim, vocab_size, bias=False)

    def forward(self, center_ids):
        vectors = self.embedding(center_ids)
        return self.output(vectors) # logits



words = Path("DL/structures/word_embedding/data/text8").read_text(encoding="utf-8").split()[:1000000]
vocab = Counter(words)
vocab_size = len(vocab)
word_to_id = {word: index for index, word in enumerate(vocab)}
token_ids = torch.tensor(
    [word_to_id[word] for word in words], dtype=torch.long, device=device
)

WINDOW_RADIUS = 3
LEARNING_RATE = 1e-3
BATCH_SIZE = 256


from torch.nn.functional import cross_entropy

loss_fn = cross_entropy
model = Word2Vec(vocab_size, embedding_dim=100).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
model.train()
print(f"Training on {device}")

context_offsets = torch.cat((
    torch.arange(-WINDOW_RADIUS, 0, device=device),
    torch.arange(1, WINDOW_RADIUS + 1, device=device),
))

NUM_EPOCHS = 10
TRAINING_STEPS = NUM_EPOCHS * (
    (len(token_ids) - 2 * WINDOW_RADIUS + BATCH_SIZE - 1)
    // BATCH_SIZE
)

if __name__ == "__main__":
    for step in range(TRAINING_STEPS):

        # Sample positions in the text, leaving room for a full context window.
        center_positions = torch.randint(
            WINDOW_RADIUS, len(token_ids) - WINDOW_RADIUS, (BATCH_SIZE,), device=device
        )
        context_positions = center_positions[:, None] + context_offsets
        center_ids = token_ids[center_positions].repeat_interleave(2 * WINDOW_RADIUS)
        context_ids = token_ids[context_positions].reshape(-1)

        logits = model(center_ids)

        loss = loss_fn(logits, context_ids)

        optimizer.zero_grad()

        loss.backward()
        optimizer.step()

        if step % 1000 == 0:

            print(f"LOSS in epoch {step+1} : {loss.item():.4f}")

    SAVE_PATH = "DL/structures/word_embedding/data/word2vec.pt"
    torch.save(model.state_dict(), SAVE_PATH)