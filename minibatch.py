import numpy as np
from dataset import train_tokens, n

rng = np.random.default_rng(42)
slope = 0.01

# Parameters
E  = rng.uniform(-0.1, 0.1, (n, 3))
W1 = rng.uniform(-0.1, 0.1, (9, 16))
b1 = np.zeros(16)
W2 = rng.uniform(-0.1, 0.1, (16, n))
b2 = np.zeros(n)

# First 32 examples: 3 characters in, next character as the target
tokens = np.array(train_tokens)
positions = np.arange(3, 35)
contexts = np.stack([tokens[i-3:i] for i in positions])
targets = tokens[positions]


def forward(contexts):
    x = E[contexts].reshape(len(contexts), -1)
    z = x @ W1 + b1
    hidden = np.where(z > 0, z, slope * z)
    logits = hidden @ W2 + b2

    # Softmax
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = scores / scores.sum(axis=1, keepdims=True)
    return x, z, hidden, probs


x, z, hidden, probs = forward(contexts)

for name, a in [("contexts", contexts), ("x", x), ("z", z), ("probs", probs)]:
    print(name, a.shape)

print("Row sums all 1:", np.allclose(probs.sum(axis=1), 1))

rows = np.arange(len(targets))        # 0, 1, 2, ... 31
correct = probs[rows, targets]        # one probability per example
loss = -np.log(correct).mean()

print("correct", correct.shape)
print("loss", loss)

g = probs.copy()
g[rows, targets] -= 1
g /= len(targets)

gW2 = hidden.T @ g

print("g", g.shape)
print("gW2", gW2.shape)

dz = (g @ W2.T) * np.where(z > 0, 1.0, slope)
gW1 = x.T @ dz

print("dz", dz.shape)
print("gW1", gW1.shape)