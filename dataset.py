import urllib.request
import re
from pathlib import Path

# Download dataset if it doesn't already exist

file = Path(__file__).with_name("alice.txt")

url = "https://www.gutenberg.org/cache/epub/11/pg11.txt"

if not file.exists():

    print("Downloading dataset...")

    urllib.request.urlretrieve(url, file)

# Read dataset

text = file.read_text(encoding="utf-8-sig")

# Remove licensing information at the end

text = text.split("*** END OF")[0]

# Separate chapters

chapters = re.split(
    r"^CHAPTER [IVX]+\.[ \t]*$",
    text,
    flags=re.MULTILINE
)[1:]

assert len(chapters) == 12

# Clean and standardize text

for i in range(len(chapters)):

    chapters[i] = chapters[i].lower()

    chapters[i] = " ".join(chapters[i].split())

# Split dataset

train_text = " ".join(chapters[:10])

val_text = chapters[10]

test_text = chapters[11]

# Create vocabulary from training data

vocab = sorted(set(train_text))

n = len(vocab)

char_to_id = {}

for i in range(n):

    char_to_id[vocab[i]] = i


# Encoding

def encode(text):

    encoded = []

    for char in text:

        encoded.append(char_to_id[char])

    return encoded


# Decoding

def decode(tokens):

    decoded = ""

    for token in tokens:

        decoded += vocab[token]

    return decoded


# Encode training and validation data

train_tokens = encode(train_text)

val_tokens = encode(val_text)


# Display dataset information

if __name__ == "__main__":

    print("Training characters:", len(train_text))

    print("Validation characters:", len(val_text))

    print("Testing characters:", len(test_text))

    print("Vocabulary size:", n)

    print("Vocabulary:", vocab)

    print("Sample text:", train_text[:200])