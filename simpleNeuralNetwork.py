import numpy as np

text = open("data.txt", "r").read().lower()
words = text.split()

vocab = sorted(set(words))

word_to_id = {}
for i, word in enumerate(vocab):
    word_to_id[word] = i

window_size = 2
vocab_size = len(vocab)

W = np.random.randn(window_size * vocab_size, vocab_size)

def one_hot(word_id, size):
    vec = np.zeros(size)
    vec[word_id] = 1
    return vec

def predict_nn(context):
    x_vec = np.concatenate([
        one_hot(word_to_id[context[0]], vocab_size),
        one_hot(word_to_id[context[1]], vocab_size)
    ])

    logits = np.dot(x_vec, W)

    return vocab[np.argmax(logits)]

print("\nMozammel is →", predict_nn(["mozammel", "is"]))