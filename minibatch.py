import argparse
import math
from time import perf_counter

import numpy as np
from dataset import train_tokens, val_tokens, n

context_length = 3
embedding_dim = 3
hidden_size = 16
slope = 0.01

# Learning rate that worked best for each batch size, from a small search
best_rates = {1: 0.005, 8: 0.02, 32: 0.2, 128: 0.5}


# Starting weights. The same seed always gives the same weights.

def init_params(seed):

    rng = np.random.default_rng(seed)

    E = rng.uniform(-0.1, 0.1, (n, embedding_dim))
    W1 = rng.uniform(-0.1, 0.1, (context_length * embedding_dim, hidden_size))
    b1 = np.zeros(hidden_size)
    W2 = rng.uniform(-0.1, 0.1, (hidden_size, n))
    b2 = np.zeros(n)

    return [E, W1, b1, W2, b2]


# Every group of 3 characters, with the next character as the target

def make_examples(tokens):

    tokens = np.array(tokens)
    positions = np.arange(context_length, len(tokens))
    contexts = np.stack([tokens[positions - 3], tokens[positions - 2],
                         tokens[positions - 1]], axis=1)

    return contexts, tokens[positions]


# Forward pass. B is the number of examples in the batch.

def forward(params, contexts):

    E, W1, b1, W2, b2 = params

    x = E[contexts].reshape(len(contexts), -1)     # (B, 9)
    z = x @ W1 + b1                                # (B, 16)
    hidden = np.where(z > 0, z, slope * z)         # (B, 16)
    logits = hidden @ W2 + b2                      # (B, 46)

    # Softmax, one row per example
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = scores / scores.sum(axis=1, keepdims=True)

    return x, z, hidden, probs


# Average gradient over the batch

def gradients(params, contexts, targets):

    E, W1, b1, W2, b2 = params
    x, z, hidden, probs = forward(params, contexts)
    batch = len(targets)

    # Error at the output, divided by the actual batch size
    g = probs.copy()
    g[np.arange(batch), targets] -= 1
    g /= batch

    gW2 = hidden.T @ g
    gb2 = g.sum(axis=0)

    # Error at the hidden layer
    dz = (g @ W2.T) * np.where(z > 0, 1.0, slope)

    gW1 = x.T @ dz
    gb1 = dz.sum(axis=0)

    # Error at the embeddings. np.add.at adds up repeated characters.
    dx = dz @ W1.T
    gE = np.zeros_like(E)
    np.add.at(gE, contexts, dx.reshape(batch, context_length, embedding_dim))

    return [gE, gW1, gb1, gW2, gb2]


# Average loss

def evaluate(params, contexts, targets):

    probs = forward(params, contexts)[3]

    return -np.log(probs[np.arange(len(targets)), targets]).mean()


# Train with one batch size and return the loss and time after each epoch

def train(batch_size, rate, epochs, seed, train_data, val_data):

    contexts, targets = train_data
    params = init_params(seed)
    rng = np.random.default_rng(seed)

    losses = []
    times = []
    seconds = 0.0

    for epoch in range(epochs):

        start = perf_counter()
        order = rng.permutation(len(targets))

        # The last batch is smaller when the examples don't divide evenly
        for i in range(0, len(order), batch_size):

            picked = order[i:i + batch_size]

            for p, grad in zip(params, gradients(params, contexts[picked],
                                                 targets[picked])):
                p -= rate * grad

        # Only training is timed, not validation
        seconds += perf_counter() - start

        losses.append(evaluate(params, *val_data))
        times.append(seconds)

    return losses, times


# Compare batch sizes

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32, 128])
    parser.add_argument("--rates", type=float, nargs="+")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()

    train_data = make_examples(train_tokens)
    val_data = make_examples(val_tokens)

    print("Training examples:", len(train_data[1]))
    print("batch   rate  seed  updates/epoch  sec/epoch  best val loss  perplexity  best epoch  epochs to 2.20")

    for batch_size in args.batch_sizes:
        for rate in args.rates or [best_rates.get(batch_size, 0.02)]:
            for seed in args.seeds:

                losses, times = train(batch_size, rate, args.epochs, seed,
                                      train_data, val_data)

                best = min(losses)
                reached = [e for e, loss in enumerate(losses, 1) if loss <= 2.20]
                updates = math.ceil(len(train_data[1]) / batch_size)

                print(f"{batch_size:5} {rate:6} {seed:5} {updates:14,} "
                      f"{times[-1] / args.epochs:10.2f} {best:14.4f} "
                      f"{math.exp(best):11.2f} {losses.index(best) + 1:11} "
                      f"{reached[0] if reached else '-':>15}",
                      flush=True)
