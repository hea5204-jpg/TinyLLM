import random
text = "hello world hello there hello world"

vocab = sorted(set(text))

char_to_id = {}

for i in range(len(vocab)):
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

n = len(vocab)

counts = [[0 for j in range(n)] for i in range(n)]

tokens = encode(text)

for i in range(len(tokens) - 1):
    current = tokens[i]
    target = tokens[i + 1]

    counts[current][target] += 1

for row in counts:
    print(row)
probs = []

for row in counts:
    total = sum(row)

    if total > 0:
        probabilities = [count / total for count in row]
    else:
        probabilities = [1 / n for j in range(n)]

    probs.append(probabilities)

current = char_to_id["h"]

generated = [current]

for i in range(100):
    current = random.choices(
        range(n), weights=probs[current]
    )[0]

    generated.append(current)

print(decode(generated))