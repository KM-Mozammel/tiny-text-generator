import numpy as np
import matplotlib.pyplot as plt

# =========================
# LOAD TEXT
# =========================
text = open("data.txt", "r").read().lower()
words = text.split()

# =========================
# BUILD VOCABULARY
# =========================
vocab = sorted(set(words))
word_to_id = {word: i for i, word in enumerate(vocab)}
id_to_word = {i: word for word, i in word_to_id.items()}

vocab_size = len(vocab)

# =========================
# SETTINGS
# =========================
window_size = 2
embedding_dim = 8
learning_rate = 0.05
epochs = 300

# =========================
# INITIALIZE PARAMETERS
# =========================
# Embedding matrix
E = np.random.randn(vocab_size, embedding_dim) * 0.1

# Output weights
W = np.random.randn(window_size * embedding_dim, vocab_size) * 0.1

# =========================
# SOFTMAX
# =========================
def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)

# =========================
# TRAINING
# =========================
loss_history = []

for epoch in range(epochs):
    total_loss = 0

    for i in range(len(words) - window_size):
        # Input words
        w1_id = word_to_id[words[i]]
        w2_id = word_to_id[words[i + 1]]

        # Target word
        target_id = word_to_id[words[i + 2]]

        # Get embeddings
        e1 = E[w1_id]
        e2 = E[w2_id]

        # Combine embeddings
        x = np.concatenate([e1, e2])

        # Forward pass
        logits = np.dot(x, W)
        probs = softmax(logits)

        # Loss
        loss = -np.log(probs[target_id] + 1e-9)
        total_loss += loss

        # Gradient of output
        dlogits = probs.copy()
        dlogits[target_id] -= 1

        # Gradients
        dW = np.outer(x, dlogits)
        dx = np.dot(W, dlogits)

        # Split gradient back to embeddings
        de1 = dx[:embedding_dim]
        de2 = dx[embedding_dim:]

        # Update parameters
        W -= learning_rate * dW
        E[w1_id] -= learning_rate * de1
        E[w2_id] -= learning_rate * de2

    loss_history.append(total_loss)

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

# =========================
# PREDICTION FUNCTION
# =========================
def predict_next(word1, word2):
    if word1 not in word_to_id or word2 not in word_to_id:
        return "Unknown word"

    w1_id = word_to_id[word1]
    w2_id = word_to_id[word2]

    x = np.concatenate([E[w1_id], E[w2_id]])
    logits = np.dot(x, W)
    probs = softmax(logits)

    predicted_id = np.argmax(probs)
    return id_to_word[predicted_id]

# =========================
# TEST
# =========================
print("\nPredictions:")
print("the sky ->", predict_next("the", "sky"))
print("the sun ->", predict_next("the", "sun"))
print("mozammel is ->", predict_next("mozammel", "is"))
print("once upon ->", predict_next("once", "upon"))

# =========================
# PLOT LOSS
# =========================
plt.plot(loss_history)
plt.title("Training Loss with Embeddings")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()

# =========================
# TEXT GENERATION FUNCTION
# =========================
def generate_text(seed1, seed2, num_words=10):
    """
    Generate a sequence of words starting from two seed words.
    """
    if seed1 not in word_to_id or seed2 not in word_to_id:
        return "Unknown seed words."

    generated = [seed1, seed2]

    for _ in range(num_words):
        next_word = predict_next(generated[-2], generated[-1])
        generated.append(next_word)

    return " ".join(generated)

print("\nGenerated Sentences:")
print(generate_text("once", "upon", 8))
print(generate_text("the", "sky", 6))
print(generate_text("mozammel", "is", 6))