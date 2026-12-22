import math
import random

text = "hello world hello there hello world"

embedding_dim = 3
epochs = 500
learning_rate = 0.1
seed = 42

vocab = sorted(set(text))
n = len(vocab)

char_to_id = {}

for i in range(n):
    char_to_id[vocab[i]] = i

def encode(text):
    encoded = []

    for char in text:
        encoded.append(char_to_id[char])

    return encoded

def decode(tokens):
    decoded = ""

    for token in tokens:
        decoded += vocab[token]

    return decoded

tokens = encode(text)

rng = random.Random(seed)

def random_matrix(rows, columns):
    matrix = []

    for i in range(rows):
        row = []

        for j in range(columns):
            row.append(rng.uniform(-0.1, 0.1))

        matrix.append(row)

    return matrix

embeddings = random_matrix(n, embedding_dim)
weights = random_matrix(embedding_dim, n)

def softmax(logits):

    largest = max(logits)
    exponentials = []

    for value in logits:
        exponentials.append(math.exp(value - largest))

    total = sum(exponentials)

    probabilities = []

    for value in exponentials:
        probabilities.append(value / total)

    return probabilities

def forward(current):

    vector = embeddings[current]

    logits = [0.0] * n

    for j in range(n):
        for k in range(embedding_dim):
            logits[j] += vector[k] * weights[k][j]

    return softmax(logits)

def train_pair(current, target, rate):

    vector = embeddings[current]

    probabilities = forward(current)

    grad_logits = probabilities.copy()
    grad_logits[target] -= 1.0

    grad_vector = [0.0] * embedding_dim

    for k in range(embedding_dim):
        for j in range(n):
            grad_vector[k] += weights[k][j] * grad_logits[j]

    for k in range(embedding_dim):
        for j in range(n):

            grad_weight = vector[k] * grad_logits[j]

            weights[k][j] -= rate * grad_weight

    for k in range(embedding_dim):
        embeddings[current][k] -= rate * grad_vector[k]

def average_loss():

    total = 0.0

    for i in range(len(tokens) - 1):

        probabilities = forward(tokens[i])

        target = tokens[i + 1]

        total -= math.log(probabilities[target])

    return total / (len(tokens) - 1)

def generate(start, length):

    generated = encode(start)

    for i in range(length):

        current = generated[-1]

        probabilities = forward(current)

        next_token = rng.choices(
            range(n), weights=probabilities
        )[0]

        generated.append(next_token)

    return decode(generated)

print("Vocabulary:", vocab)
print("Original parameters:", n * n)
print("New parameters:", 2 * n * embedding_dim)

print("Initial loss:", average_loss())

for epoch in range(1, epochs + 1):

    rate = learning_rate / (1 + (epoch - 1) / 50)

    for i in range(len(tokens) - 1):

        current = tokens[i]
        target = tokens[i + 1]

        train_pair(current, target, rate)

    if epoch % 50 == 0:
        print(epoch, average_loss())

print("\nLearned Embeddings")

for i in range(n):
    print(repr(vocab[i]), embeddings[i])

current = char_to_id["l"]

probabilities = forward(current)

print("\nProbabilities after l")

for i in range(n):
    print(vocab[i], round(probabilities[i] * 100, 2), "%")

print("\nGenerated Text")

print(generate("h", 100))