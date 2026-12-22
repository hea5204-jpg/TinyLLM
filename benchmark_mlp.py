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

import numpy as np
from time import perf_counter
from statistics import median
from copy import deepcopy


def numpy_step(context, target, rate):

    E, W1, b1, W2, b2 = np_params

    # Forward pass

    x = E[context].reshape(-1)

    z = x @ W1 + b1

    hidden = np.where(z > 0, z, slope * z)

    logits = hidden @ W2 + b2

    # Softmax

    scores = np.exp(logits - logits.max())

    g = scores / scores.sum()

    g[target] -= 1

    # Backpropagation

    dz = (W2 @ g) * np.where(z > 0, 1.0, slope)

    dx = W1 @ dz

    # Update parameters

    W2 -= rate * np.outer(hidden, g)

    b2 -= rate * g

    W1 -= rate * np.outer(x, dz)

    b1 -= rate * dz

    np.add.at(
        E, context,
        -rate * dx.reshape(context_length, embedding_dim)
    )


# Select 2000 identical training examples

positions = rng.sample(
    range(context_length, len(train_tokens)), 2000
)

examples = [
    (train_tokens[i-context_length:i], train_tokens[i])
    for i in positions
]


# Benchmark function

def benchmark(step):

    start = perf_counter()

    for context, target in examples:

        step(context, target, 0.02)

    return perf_counter() - start


# Preserve original parameters

initial = (embeddings, W1, b1, W2, b2)

python_times = []
numpy_times = []


# Repeat benchmark five times

for trial in range(5):

    embeddings, W1, b1, W2, b2 = deepcopy(initial)

    np_params = [
        np.array(p, dtype=np.float64)
        for p in initial
    ]

    python_times.append(benchmark(train_step))

    numpy_times.append(benchmark(numpy_step))

    # Verify numerical correctness

    for old, new in zip(
        (embeddings, W1, b1, W2, b2), np_params
    ):

        np.testing.assert_allclose(
            old, new, rtol=1e-7, atol=1e-9
        )


# Results

py = median(python_times)

num = median(numpy_times)

print(f"Python: {py:.4f} seconds")

print(f"NumPy: {num:.4f} seconds")

print(f"Speedup: {py / num:.2f}x")

print("All parameter checks passed")