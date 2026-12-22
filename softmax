import math

logits = [2.0, 1.0, 0.1]

def softmax(logits):
    exponentials = []

    for value in logits:
        exponentials.append(math.exp(value))

    total = sum(exponentials)

    probabilities = []

    for value in exponentials:
        probabilities.append(value / total)

    return probabilities

print(softmax(logits))
target = 1
learning_rate = 0.1

for iteration in range(100):

    probabilities = softmax(logits)

    loss = -math.log(probabilities[target])

    for i in range(len(logits)):

        if i == target:
            gradient = probabilities[i] - 1
        else:
            gradient = probabilities[i]

        logits[i] -= learning_rate * gradient

    if iteration % 10 == 0:
        print(iteration, probabilities, loss)