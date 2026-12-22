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
tokens = encode(text)

trigram_counts = {}

for i in range(1, len(tokens) - 1):
    context = (tokens[i - 1], tokens[i])
    target = tokens[i + 1]

    if context not in trigram_counts:
        trigram_counts[context] = [0] * n

    trigram_counts[context][target] += 1
generated = encode("he")

for i in range(100):
    context = (generated[-2], generated[-1])

    if context not in trigram_counts:
        break

    next_token = random.choices(
        range(n), weights=trigram_counts[context]
    )[0]

    generated.append(next_token)

print(decode(generated))