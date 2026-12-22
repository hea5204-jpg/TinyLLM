import math
import random
from dataset import train_tokens, val_tokens, n, encode, decode

rng = random.Random(42)

context_length = 3
embedding_dim = 3
input_size = context_length * embedding_dim
hidden_size = 16

slope = 0.01
epochs = 1


def random_matrix(rows, columns):

    return [[rng.uniform(-0.1, 0.1) for _ in range(columns)]
            for _ in range(rows)]


def softmax(logits):

    largest = max(logits)

    values = [math.exp(v - largest) for v in logits]

    total = sum(values)

    return [v / total for v in values]


embeddings = random_matrix(n, embedding_dim)

W1 = random_matrix(input_size, hidden_size)

b1 = [0.0] * hidden_size

W2 = random_matrix(hidden_size, n)

b2 = [0.0] * n

# Forward pass

def forward(context):

    x = []

    for token in context:
        x.extend(embeddings[token])

    # Hidden layer

    z = b1.copy()

    for k in range(input_size):
        for h in range(hidden_size):

            z[h] += x[k] * W1[k][h]

    # Activation function

    hidden = []

    for value in z:

        if value > 0:
            hidden.append(value)
        else:
            hidden.append(slope * value)

    # Output layer

    logits = b2.copy()

    for h in range(hidden_size):
        for j in range(n):

            logits[j] += hidden[h] * W2[h][j]

    return x, z, hidden, softmax(logits)


# Backpropagation

def train_step(context, target, rate):

    x, z, hidden, probs = forward(context)

    # Output gradients

    g = probs.copy()
    g[target] -= 1

    # Hidden layer gradients

    dz = [0.0] * hidden_size

    for h in range(hidden_size):

        for j in range(n):

            dz[h] += W2[h][j] * g[j]

        if z[h] <= 0:
            dz[h] *= slope

    # Input gradients

    dx = [0.0] * input_size

    for k in range(input_size):
        for h in range(hidden_size):

            dx[k] += W1[k][h] * dz[h]

    # Update output weights and biases

    for j in range(n):

        b2[j] -= rate * g[j]

        for h in range(hidden_size):

            W2[h][j] -= rate * hidden[h] * g[j]

    # Update hidden weights and biases

    for h in range(hidden_size):

        b1[h] -= rate * dz[h]

        for k in range(input_size):

            W1[k][h] -= rate * x[k] * dz[h]

    # Update embeddings

    for pos, token in enumerate(context):

        for d in range(embedding_dim):

            k = pos * embedding_dim + d

            embeddings[token][d] -= rate * dx[k]


# Evaluate training performance

def evaluate(tokens):

    total = 0.0

    for i in range(context_length, len(tokens)):

        context = tokens[i-context_length:i]

        _, _, _, probs = forward(context)

        total -= math.log(probs[tokens[i]])

    return total / (len(tokens) - context_length)


import json
from pathlib import Path

epochs = 10
patience = 3

best_loss = float("inf")
bad_epochs = 0

train_history = []
val_history = []

checkpoint = Path(__file__).with_name("best_model.json")

positions = list(range(context_length, len(train_tokens)))

print("Initial validation loss:", evaluate(val_tokens))


# Training

for epoch in range(1, epochs + 1):

    rng.shuffle(positions)

    for step, i in enumerate(positions, 1):

        context = train_tokens[i-context_length:i]

        train_step(context, train_tokens[i], 0.02)

        if step % 20000 == 0:
            print("Training step", step, "of", len(positions))

    train_loss = evaluate(train_tokens)
    val_loss = evaluate(val_tokens)

    train_history.append(train_loss)
    val_history.append(val_loss)

    print("\nEpoch:", epoch)
    print("Training loss:", round(train_loss, 4))
    print("Validation loss:", round(val_loss, 4))
    print("Perplexity:", round(math.exp(val_loss), 4))


    # Save best model

    if val_loss < best_loss:

        best_loss = val_loss
        bad_epochs = 0

        model = {
            "embeddings": embeddings,
            "W1": W1,
            "b1": b1,
            "W2": W2,
            "b2": b2,
            "epoch": epoch,
            "validation_loss": val_loss
        }

        with open(checkpoint, "w") as file:
            json.dump(model, file)

        print("Best model saved")

    else:

        bad_epochs += 1

    # Early stopping

    if bad_epochs >= patience:

        print("Early stopping triggered")
        break


# Reload best model

with open(checkpoint, "r") as file:

    model = json.load(file)

embeddings = model["embeddings"]
W1 = model["W1"]
b1 = model["b1"]
W2 = model["W2"]
b2 = model["b2"]

print("\nBest epoch:", model["epoch"])
print("Best validation loss:", best_loss)


# Generate text

generated = encode("ali")

for i in range(300):

    context = generated[-context_length:]

    _, _, _, probs = forward(context)

    next_token = rng.choices(
        range(n), weights=probs
    )[0]

    generated.append(next_token)

print(decode(generated))


# Plot loss

try:

    import matplotlib.pyplot as plt

    epoch_numbers = range(1, len(train_history) + 1)

    plt.plot(epoch_numbers, train_history, label="Training")
    plt.plot(epoch_numbers, val_history, label="Validation")

    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("TinyLLM Training Performance")

    plt.legend()
    plt.grid()

    plt.savefig("training_loss.png")
    plt.show()

except ImportError:

    print("Matplotlib unavailable. Skipping graph.")