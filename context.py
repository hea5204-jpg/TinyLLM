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

context_length = 3

input_size = embedding_dim * context_length
 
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
weights = random_matrix(input_size, n)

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

def forward(context):

    vector = []

    for token in context:
        vector.extend(embeddings[token])

    logits = [0.0] * n

    for j in range(n):
        for k in range(input_size):
            logits[j] += vector[k] * weights[k][j]

    return softmax(logits)

# Backpropagation

def train_step(context, target, rate):

    grad_logits = forward(context)
    grad_logits[target] -= 1

    grad_embeddings = [
        [0.0] * embedding_dim for _ in range(n)
    ]

    for pos, token in enumerate(context):

        for d in range(embedding_dim):

            k = pos * embedding_dim + d

            for j in range(n):

                # Accumulate embedding gradients
                grad_embeddings[token][d] += (
                    weights[k][j] * grad_logits[j]
                )

                # Update output weight after reading its old value
                weights[k][j] -= (
                    rate * embeddings[token][d] * grad_logits[j]
                )

    # Update each unique embedding once

    for token in set(context):

        for d in range(embedding_dim):

            embeddings[token][d] -= (
                rate * grad_embeddings[token][d]
            )


# Calculate average loss

def average_loss():

    total = 0.0

    for i in range(context_length, len(tokens)):

        context = tokens[i-context_length:i]

        probabilities = forward(context)

        target = tokens[i]

        total -= math.log(probabilities[target])

    return total / (len(tokens) - context_length)


# Training

print("Parameters:", n * embedding_dim + input_size * n)

print("Initial loss:", average_loss())

for epoch in range(1, epochs + 1):

    rate = learning_rate / (1 + (epoch - 1) / 50)

    for i in range(context_length, len(tokens)):

        context = tokens[i-context_length:i]

        target = tokens[i]

        train_step(context, target, rate)

    if epoch % 50 == 0:

        print(epoch, average_loss())


# Text generation

generated = encode("hel")

for i in range(100):

    context = generated[-context_length:]

    probabilities = forward(context)

    next_token = rng.choices(
        range(n), weights=probabilities
    )[0]

    generated.append(next_token)

print(decode(generated))