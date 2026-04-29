import numpy as np

# =========================
# TRAINING TEXT
# =========================
text = "the sky is blue the sky is clear the sun is hot"
words = text.lower().split()

# =========================
# VOCABULARY
# =========================
vocab = sorted(set(words))
word_to_id = {w: i for i, w in enumerate(vocab)}
id_to_word = {i: w for w, i in word_to_id.items()}

vocab_size = len(vocab)

# Convert text to token IDs
tokens = [word_to_id[w] for w in words]

# =========================
# HYPERPARAMETERS
# =========================
embedding_dim = 16
sequence_length = 3
learning_rate = 0.05
epochs = 500

# =========================
# MODEL PARAMETERS
# =========================
# Token embeddings
E = np.random.randn(vocab_size, embedding_dim) * 0.1

# Positional embeddings
P = np.random.randn(sequence_length, embedding_dim) * 0.1

# Attention matrices
Wq = np.random.randn(embedding_dim, embedding_dim) * 0.1
Wk = np.random.randn(embedding_dim, embedding_dim) * 0.1
Wv = np.random.randn(embedding_dim, embedding_dim) * 0.1

# Output layer
Wo = np.random.randn(embedding_dim, vocab_size) * 0.1

# =========================
# SOFTMAX
# =========================
def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)

# =========================
# CAUSAL SELF-ATTENTION
# =========================
def self_attention(X):
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    scores = (Q @ K.T) / np.sqrt(embedding_dim)

    # Causal mask: prevent looking ahead
    mask = np.triu(np.ones_like(scores), k=1) * -1e9
    scores += mask

    # Row-wise softmax
    attention = np.array([softmax(row) for row in scores])

    output = attention @ V
    return output, attention

# =========================
# TRAINING
# =========================
for epoch in range(epochs):
    total_loss = 0

    for i in range(len(tokens) - sequence_length):
        # Input sequence
        x_ids = tokens[i:i + sequence_length]

        # Target = next token
        target_id = tokens[i + sequence_length]

        # Embeddings + position
        X = E[x_ids] + P

        # Self-attention
        H, attn = self_attention(X)

        # Use last position to predict next token
        logits = H[-1] @ Wo
        probs = softmax(logits)

        # Loss
        loss = -np.log(probs[target_id] + 1e-9)
        total_loss += loss

        # Simplified output-layer gradient
        dlogits = probs.copy()
        dlogits[target_id] -= 1

        # Update output weights only (for simplicity)
        Wo -= learning_rate * np.outer(H[-1], dlogits)

    if (epoch + 1) % 50 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

# =========================
# PREDICTION
# =========================
def predict_next(input_words):
    x_ids = [word_to_id[w] for w in input_words]

    X = E[x_ids] + P
    H, _ = self_attention(X)

    logits = H[-1] @ Wo
    probs = softmax(logits)

    predicted_id = np.argmax(probs)
    return id_to_word[predicted_id]

# =========================
# GENERATE TEXT
# =========================
def generate(seed_text, max_words=10):
    generated = seed_text.lower().split()

    while len(generated) < max_words:
        context = generated[-sequence_length:]
        next_word = predict_next(context)
        generated.append(next_word)

    return " ".join(generated)

# =========================
# TEST
# =========================
print("\nGenerated Text:")
print(generate("the sky is", 12))
print(generate("the sun is", 12))