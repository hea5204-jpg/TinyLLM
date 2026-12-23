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

### Batch size

`minibatch.py` trains the same size of model on several examples at once with NumPy. Each batch size ran for 10 epochs with 3 random seeds, at the learning rate that worked best for it in a small search.

| Batch size | Learning rate | Updates per epoch | Seconds per epoch | Time to reach 2.20 loss | Best validation loss |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.005 | 120,641 | 3.87 | 7.7 s | 2.114 |
| 8 | 0.02 | 15,081 | 0.58 | 2.3 s | 2.116 |
| 32 | 0.2 | 3,771 | 0.20 | 1.4 s | 2.141 |
| 128 | 0.5 | 943 | 0.11 | 0.2 s | 2.116 |

Best validation loss is the average of the 3 seeds. Time to 2.20 is the median number of epochs times the seconds per epoch.

- Batch size 128 trained about **35x faster per epoch** than batch size 1 and reached about the same loss.
- Bigger batches needed a higher learning rate, because they update the weights far less often.
- Runs with different seeds differed by up to about 0.03, so these small loss differences don't show that one batch size learns better.

`test_minibatch.py` checks the math. Batch size 1 matches the original code in `alice_mlp.py`, batch size 32 matches the average of 32 separate gradients, and the gradients agree with measured changes in the loss.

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
| `minibatch.py` | Trains on many examples at once and compares batch sizes |
| `test_minibatch.py` | Checks `minibatch.py` against the original code |

The files before `dataset.py` use one short practice sentence or a few numbers, so their losses can't be compared with the book results.

## Run it

Built with Python 3.13 and NumPy 2.5.5.

```
pip install numpy matplotlib
python mlp.py
python benchmark_mlp.py
python test_minibatch.py
python minibatch.py
python alice_mlp.py
```

`minibatch.py` takes about 2 to 3 minutes, mostly for batch size 1. `alice_mlp.py` trains from scratch and overwrites `best_model.json` and `training_loss.png`.

## Limitations

- The model only sees 3 characters, so it can't keep track of words or sentences.
- The final test chapter has not been scored yet.
- The main model's results come from one random seed. The batch size results use 3.
- Learning rates were picked using the validation chapter, so those losses are slightly optimistic.
- Validation loss was still moving up and down when training stopped, so epoch 3 may not be the best this model can do.

## Next steps

1. Store the weights as 8-bit integers and measure the accuracy lost
2. Score the final test chapter once the model is settled
3. Try attention and a small transformer

## Data

`alice.txt` is *Alice's Adventures in Wonderland* by Lewis Carroll, from [Project Gutenberg ebook 11](https://www.gutenberg.org/ebooks/11).
