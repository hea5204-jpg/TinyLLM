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

hidden_size = 16


# Softmax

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


# Prepare training examples

examples = []

for i in range(context_length, len(tokens)):

    context = tokens[i-context_length:i]
    target = tokens[i]

    examples.append((context, target))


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

def evaluate():

    total = 0.0
    active = set()

    for context, target in examples:

        x, z, hidden, probs = forward(context)

        total -= math.log(probs[target])

        for h in range(hidden_size):

            if z[h] > 0:
                active.add(h)

    return total / len(examples), hidden_size - len(active)


# Compare activation functions

for name, slope in [("ReLU", 0.0), ("Leaky ReLU", 0.01)]:

    rng.seed(seed)

    embeddings = random_matrix(n, embedding_dim)

    W1 = random_matrix(input_size, hidden_size)
    b1 = [0.0] * hidden_size

    W2 = random_matrix(hidden_size, n)
    b2 = [0.0] * n

    print(name)

    # Training

    for epoch in range(1, epochs + 1):

        rate = learning_rate / (1 + (epoch - 1) / 50)

        for context, target in examples:

            train_step(context, target, rate)

        if epoch % 100 == 0:

            loss, never_positive = evaluate()

            print(epoch, round(loss, 6),
                  "Never positive:", never_positive)

    # Text generation

    generated = encode("hel")

    for i in range(100):

        context = generated[-context_length:]

        x, z, hidden, probs = forward(context)

        next_token = rng.choices(
            range(n), weights=probs
        )[0]

        generated.append(next_token)

    print(decode(generated))