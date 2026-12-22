import math
import random

text = "hello world hello there hello world"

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

def softmax(logits):
    exponentials = []

    for value in logits:
        exponentials.append(math.exp(value))

    total = sum(exponentials)

    probabilities = []

    for value in exponentials:
        probabilities.append(value / total)

    return probabilities

tokens = encode(text)

weights = []

for i in range(n):
    row = []

    for j in range(n):
        row.append(random.uniform(-0.1, 0.1))

    weights.append(row)

learning_rate = 0.1
epochs = 500

for epoch in range(epochs):

    total_loss = 0

    for i in range(len(tokens) - 1):

        current = tokens[i]
        target = tokens[i + 1]

        # Forward pass
        logits = weights[current]
        probabilities = softmax(logits)

        # Calculate loss
        loss = -math.log(probabilities[target])
        total_loss += loss

        # Gradient descent
        for j in range(n):

            gradient = probabilities[j]

            if j == target:
                gradient -= 1

            weights[current][j] -= learning_rate * gradient

    average_loss = total_loss / (len(tokens) - 1)

    if epoch % 50 == 0:
        print(epoch, average_loss)

current = char_to_id["l"]

probabilities = softmax(weights[current])

for i in range(n):
    print(vocab[i], round(probabilities[i] * 100, 2), "%")

generated = encode("h")

for i in range(100):

    current = generated[-1]

    probabilities = softmax(weights[current])

    next_token = random.choices(
        range(n), weights=probabilities
    )[0]

    generated.append(next_token)

print(decode(generated))