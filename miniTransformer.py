import numpy as np

# =========================
# SAMPLE INPUT
# =========================
sentence = ["the", "sky", "is"]

# Build vocabulary
vocab = sorted(set(sentence))
word_to_id = {word: i for i, word in enumerate(vocab)}

# Convert words to IDs
input_ids = [word_to_id[word] for word in sentence]

# =========================
# SETTINGS
# =========================
vocab_size = len(vocab)
embedding_dim = 4

# =========================
# EMBEDDING MATRIX
# =========================
E = np.random.randn(vocab_size, embedding_dim)

# Convert IDs to embeddings
X = np.array([E[i] for i in input_ids])

print("Input Embeddings:\n", X)

# =========================
# CREATE Q, K, V MATRICES
# =========================
Wq = np.random.randn(embedding_dim, embedding_dim)
Wk = np.random.randn(embedding_dim, embedding_dim)
Wv = np.random.randn(embedding_dim, embedding_dim)

Q = X @ Wq
K = X @ Wk
V = X @ Wv

# =========================
# SELF-ATTENTION
# =========================
scores = Q @ K.T

# Scale scores
scores = scores / np.sqrt(embedding_dim)

# Softmax
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

attention_weights = softmax(scores)

# Final attention output
attention_output = attention_weights @ V

# print("\nAttention Weights:\n", attention_weights)
# print("\nAttention Output:\n", attention_output)

# =========================
# DISPLAY RESULTS
# =========================
print("\nVocabulary:", vocab)
print("Input IDs:", input_ids)

print("\n=========================")
print("INPUT EMBEDDINGS")
print("=========================")
for word, emb in zip(sentence, X):
    print(f"{word:>5} -> {np.round(emb, 3)}")

print("\n=========================")
print("ATTENTION WEIGHTS")
print("=========================")

for i, word in enumerate(sentence):
    print(f"\nWhen processing '{word}':")
    for j, other_word in enumerate(sentence):
        print(f"  pays attention to '{other_word}': {attention_weights[i][j]:.3f}")

print("\n=========================")
print("CONTEXT-AWARE OUTPUT")
print("=========================")

for word, out in zip(sentence, attention_output):
    print(f"{word:>5} -> {np.round(out, 3)}")