# 🧠 Tiny Text Generator (Step 1: Tokenization)

This project is a **mini version of GPT-style models**.

We are building it step by step to understand how AI predicts text.

---

# 📌 What are we building?

We are building a system that learns:
Input: "the sky is"
Output: "blue"

This is called:

👉 **Next Word Prediction**

---

# 🧠 Core Idea

AI does not understand words directly.

Instead, it learns this probability: P(next word | previous words)

Meaning:

> What is the most likely next word given previous words?

---

# 🔤 Step 1: Tokenization (IMPORTANT CONCEPT)

Computers cannot understand text like:
the sky is blue

So we convert words into numbers.

Example:
the sky is blue
↓
[0, 1, 2, 3]


This process is called:

👉 **Tokenization**

---

# 🧾 Why do we need tokenization?

Because neural networks only work with numbers.

So we create:

### 1. Vocabulary (word list)

["blue", "grass", "hot", "is", "sky", "sun", "the", "upon", "once", "time"]

### 2. Word → ID mapping
the → 6
sky → 4
is → 3
blue → 0


---

# ⚙️ What we implemented

In `tokenizer.py`:

- Read text data
- Split into words
- Build vocabulary
- Convert words into numeric IDs

---

# 🧠 Key Learning

✔ Words are just labels  
✔ AI only sees numbers  
✔ Tokenization is the first step of all LLMs (GPT, Gemini, etc.)

---

# 🚀 Next Step

We will build:

👉 Training data (X → Y pairs)

Example:


Input: ["the", "sky"] → Output: "is"
Input: ["sky", "is"] → Output: "blue"


This is how AI starts learning patterns.

Learning = reduce mistakes over time
We measure: “How far is prediction from truth?”
This is called: 📉 Loss

🔹 Softmax (probability brain)
Instead of: output = "once"

We get:
once → 10%
time → 20%
a → 60%
is → 10%

So AI can “learn uncertainty”.

This is what real training looks like:
1. predict
2. compare with correct answer
3. compute error (loss)
4. adjust weights
5. repeat

Your model is like a blind person: 
at start → random guesses
after training → improves step by step



Generate Full Sentence :: How It Works

Suppose you start with: once upon
The model predicts: a
Now the input becomes: upon a
Then it predicts: time
Now input becomes: a time

And so on.

🧠 Generation Loop

Seed words → predict next word
    ↓
Add predicted word
    ↓
Use last two words again
    ↓
Repeat


Basic Transformer Flow
Input words
   ↓
Embeddings
   ↓
Self-Attention
   ↓
Feed Forward Network
   ↓
Output probabilities


Tiny GPT Architecture
Input Tokens
     ↓
Token Embeddings
     ↓
Self-Attention
     ↓
Linear Output Layer
     ↓
Next Word Prediction