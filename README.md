# TinyLLM

Small character-level language models, built step by step to learn how they work. The project starts with counting letter pairs and ends with a neural network trained on *Alice's Adventures in Wonderland*. The models are written in plain Python with hand-written backpropagation, with no PyTorch or TensorFlow.

## Results

The main model (`alice_mlp.py`) reads 3 characters and predicts the next one.

| | |
|---|---|
| Parameters | 1,080 |
| Vocabulary | 46 characters |
| Best validation loss | 2.1397 (epoch 3) |
| Validation perplexity | 8.50 (random guessing would be 46) |

![Training and validation loss](training_loss.png)

Part of a sample from the saved model:

> he the ow, thing fe fall kaly shh

It has picked up some spacing and letter patterns, but it does not write real sentences.

### NumPy speedup

`benchmark_mlp.py` runs the same 2,000 training steps in plain Python and in NumPy, then checks that both give the same parameters. NumPy was about **5x faster** (5.26x and 4.96x in two runs, each the median of 5 trials). This covers the training steps only, not data loading or validation.

Multiplying two arrays of a million numbers (`benchmark.py`) was 54x to 67x faster in NumPy. The training step gains less, partly because it works on small arrays one example at a time.

## How the main model works

```
3 characters -> embeddings (3 numbers each) -> 16 hidden neurons (Leaky ReLU) -> 46 scores -> softmax
```

- **Training:** one example at a time, learning rate 0.02, cross-entropy loss
- **Stopping:** ends after 3 epochs without a better validation loss, then restores the best model
- **Data split:** chapters 1-10 for training, 11 for validation, 12 held back for a final test

## Files

In the order they were built:

| File | What it does |
|---|---|
| `tokenizer_bigram.py` | Turns text into IDs and predicts from letter-pair counts |
| `tokenizer_trigram.py` | Predicts from the previous two characters |
| `neuron.py` | Trains a single neuron with gradient descent |
| `softmax.py` | Softmax and cross-entropy on three scores |
| `neural_bigram.py` | Learns the letter-pair table by training (81 parameters) |
| `embeddings.py` | Uses 3-number embeddings instead of the full table (54 parameters) |
| `context.py` | Looks at 3 characters instead of 1 (108 parameters) |
| `mlp.py` | Adds a hidden layer and compares ReLU with Leaky ReLU (340 parameters) |
| `dataset.py` | Cleans and splits the book |
| `alice_mlp.py` | Trains the main model on the book |
| `benchmark.py`, `benchmark_mlp.py` | Python vs NumPy speed tests |
| `minibatch.py` | **In progress:** training on 32 examples at once |

The files before `dataset.py` use one short practice sentence or a few numbers, so their losses can't be compared with the book results.

## Run it

Built with Python 3.13 and NumPy 2.5.5.

```
pip install numpy matplotlib
python mlp.py
python benchmark_mlp.py
python alice_mlp.py
```

`alice_mlp.py` trains from scratch and overwrites `best_model.json` and `training_loss.png`.

## Limitations

- The model only sees 3 characters, so it can't keep track of words or sentences.
- The final test chapter has not been scored yet.
- Results come from one random seed.
- Validation loss was still moving up and down when training stopped, so epoch 3 may not be the best this model can do.

## Next steps

1. Finish mini-batch training and compare batch sizes
2. Score the final test chapter once the model is settled
3. Try attention and a small transformer

## Data

`alice.txt` is *Alice's Adventures in Wonderland* by Lewis Carroll, from [Project Gutenberg ebook 11](https://www.gutenberg.org/ebooks/11).
