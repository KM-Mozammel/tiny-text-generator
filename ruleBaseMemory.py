from collections import defaultdict, Counter

text = open("data.txt", "r").read().lower()
words = text.split()
#get unique words and sort them
vocab = sorted(set(words))

#dictionary comprehension
word_to_id = {}
for i, word in enumerate(vocab):
    word_to_id[word] = i

#Create Training Data
window_size = 2

X = [] #input data
Y = [] #output data

for i in range(len(words) - window_size):
    #input sequence (2 words)
    x = words[i:i + window_size]
    #output word (the next word)
    y = words[i + window_size]
    x_ids = [word_to_id[w] for w in x]
    y_id = word_to_id[y]
    X.append(x_ids)
    Y.append(y_id)

# (word1, word2) → list of next words
model = defaultdict(list)
# Build pattern memory
for i in range(len(words) - window_size):
    context = (words[i], words[i + 1])
    next_word = words[i + 2]

    model[context].append(next_word)

model_freq = {}

for context, next_words in model.items():
    most_common = Counter(next_words).most_common(1)[0][0]
    model_freq[context] = most_common

def predict(word1, word2):
    context = (word1, word2)

    if context in model_freq:
        return model_freq[context]
    else:
        return "Unknown"

print("\nMozammel is →", predict("mozammel", "is"))