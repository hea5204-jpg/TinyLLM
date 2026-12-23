"""Checks minibatch.py against the original one-example code in alice_mlp.py."""

from pathlib import Path

import numpy as np
from dataset import train_tokens
from minibatch import evaluate, gradients, init_params, make_examples

# Load only the model and train_step from alice_mlp.py. Importing the whole
# file would start training and overwrite best_model.json.

source = Path(__file__).with_name("alice_mlp.py").read_text(encoding="utf-8")
model_code, marker, _ = source.partition("# Evaluate training performance")
assert marker, "alice_mlp.py has changed, so this check needs updating"

original = {}
exec(model_code, original)

names = ["embeddings", "W1", "b1", "W2", "b2"]


# Gradient from the original code: take one step with rate 1, then see
# how much each weight moved.

def original_gradient(params, context, target):

    for name, p in zip(names, params):
        original[name] = p.tolist()

    original["train_step"](context.tolist(), int(target), 1.0)

    return [p - np.array(original[name]) for name, p in zip(names, params)]


contexts, targets = make_examples(train_tokens)
assert len(targets) == 120641

# Weights big enough that neurons are both on and off
params = [p * 10 for p in init_params(7)]

# Include contexts with a repeated character, like "eve"
repeated = np.flatnonzero(contexts[:, 0] == contexts[:, 2])[:8]
picked = np.concatenate([repeated, np.arange(1000, 1024)])

# Batch size 1 must match the original exactly

for i in picked:
    ours = gradients(params, contexts[[i]], targets[[i]])
    for a, b in zip(ours, original_gradient(params, contexts[i], targets[i])):
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-9)

print("Batch size 1 matches the original code")

# Batch size 32 must match the mean of 32 separate gradients, same weights

separate = [original_gradient(params, contexts[i], targets[i]) for i in picked]
ours = gradients(params, contexts[picked], targets[picked])

for k in range(5):
    mean = np.mean([s[k] for s in separate], axis=0)
    np.testing.assert_allclose(ours[k], mean, rtol=1e-7, atol=1e-9)

print("Batch size 32 matches the mean of 32 single gradients")

# Nudge weights by a tiny amount and measure how the loss really changes

rng = np.random.default_rng(0)
eps = 1e-6

for p, grad in zip(params, ours):
    for _ in range(20):

        spot = tuple(rng.integers(s) for s in p.shape)
        old = p[spot]

        p[spot] = old + eps
        up = evaluate(params, contexts[picked], targets[picked])
        p[spot] = old - eps
        down = evaluate(params, contexts[picked], targets[picked])
        p[spot] = old

        np.testing.assert_allclose((up - down) / (2 * eps), grad[spot],
                                   rtol=1e-4, atol=1e-7)

print("Gradients match the measured change in loss")
print("All checks passed")
