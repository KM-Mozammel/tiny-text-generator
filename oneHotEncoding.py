# =========================
# IMPORTS
# =========================
import numpy as np                  # numerical operations (vectors, matrices)
import matplotlib.pyplot as plt     # for plotting learning graph

# =========================
# LOAD DATA
# =========================
text = open("data.txt", "r").read().lower()  # read text file
words = text.split()                         # split into words

# =========================
# BUILD VOCABULARY
# =========================
vocab = sorted(set(words))  # unique words sorted

# word → id mapping
word_to_id = {}
for i, word in enumerate(vocab):
    word_to_id[word] = i

# vocabulary size (total unique words)
vocab_size = len(vocab)

# =========================
# MODEL SETTINGS
# =========================
window_size = 2              # we use 2 words to predict next word
learning_rate = 0.01         # how fast model learns
epochs = 100                 # how many times we train over data

# =========================
# INITIALIZE WEIGHTS (BRAIN)
# =========================
# Random matrix = initial "untrained brain"
W = np.random.randn(window_size * vocab_size, vocab_size)

# =========================
# ONE-HOT ENCODING FUNCTION
# =========================
def one_hot(word_id, size):
    """
    Convert word ID into vector of 0s and 1
    Example:
    3 → [0,0,0,1,0,...]
    """
    vec = np.zeros(size)
    vec[word_id] = 1
    return vec

# =========================
# SOFTMAX FUNCTION
# =========================
def softmax(x):
    """
    Convert raw scores into probabilities
    Ensures sum = 1
    """
    exp_x = np.exp(x - np.max(x))  # stability trick (avoid overflow)
    return exp_x / exp_x.sum()

# =========================
# STORE LOSS HISTORY
# =========================
loss_history = []  # we will plot this later

# =========================
# TRAINING LOOP
# =========================
for epoch in range(epochs):

    total_loss = 0  # track error in this epoch

    # go through each sentence window
    for i in range(len(words) - window_size):

        # -------------------------
        # INPUT (context words)
        # -------------------------
        w1, w2 = words[i], words[i + 1]

        # -------------------------
        # TARGET (next word)
        # -------------------------
        target_word = words[i + 2]

        # -------------------------
        # CONVERT INPUT TO VECTOR
        # -------------------------
        x_vec = np.concatenate([
            one_hot(word_to_id[w1], vocab_size),
            one_hot(word_to_id[w2], vocab_size)
        ])

        # -------------------------
        # FORWARD PASS (prediction)
        # -------------------------
        logits = np.dot(x_vec, W)   # raw scores from model
        probs = softmax(logits)     # convert to probabilities

        # -------------------------
        # GET CORRECT ANSWER INDEX
        # -------------------------
        target_id = word_to_id[target_word]

        # -------------------------
        # LOSS FUNCTION (ERROR)
        # -------------------------
        loss = -np.log(probs[target_id] + 1e-9)
        total_loss += loss

        # -------------------------
        # BACKPROP (simple version)
        # -------------------------
        probs[target_id] -= 1  # gradient signal

        # update weights (learning step)
        W -= learning_rate * np.outer(x_vec, probs)

    # -------------------------
    # STORE LOSS
    # -------------------------
    loss_history.append(total_loss)

    # print progress
    print(f"Epoch {epoch+1}/{epochs} → Loss: {total_loss:.4f}")

# =========================
# VISUALIZATION
# =========================
plt.plot(loss_history)

# graph title
plt.title("Training Loss Over Time")

# axis labels
plt.xlabel("Epoch")
plt.ylabel("Loss")

# show graph
plt.show()

# =========================
# PREDICTION FUNCTION
# =========================
def predict_next(word1, word2):
    """
    Predict the next word given two input words.
    """
    x_vec = np.concatenate([
        one_hot(word_to_id[word1], vocab_size),
        one_hot(word_to_id[word2], vocab_size)
    ])

    logits = np.dot(x_vec, W)
    probs = softmax(logits)

    predicted_id = np.argmax(probs)
    return vocab[predicted_id]

# =========================
# TEST PREDICTIONS
# =========================
print("\nPredictions after training:")
print("the sky ->", predict_next("the", "sky"))
print("the sun ->", predict_next("the", "sun"))
print("mozammel is ->", predict_next("mozammel", "is"))
print("once upon ->", predict_next("once", "upon"))