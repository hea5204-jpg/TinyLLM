inputs = [2, 3, 1]
weights = [0.5, -0.2, 0.8]
bias = 0.1

target = 3.0
learning_rate = 0.01
tolerance = 0.001
max_iterations = 10000

iteration = 0

while True:

    # Forward pass
    output = 0

    for i in range(len(inputs)):
        output += inputs[i] * weights[i]

    output += bias

    # Calculate error and loss
    error = output - target
    loss = error ** 2

    print(iteration, output, loss)

    # Check convergence
    if abs(error) < tolerance:
        break

    if iteration >= max_iterations:
        break

    # Gradient descent
    for i in range(len(weights)):
        gradient = 2 * error * inputs[i]
        weights[i] -= learning_rate * gradient

    bias -= learning_rate * 2 * error

    iteration += 1

print("Final output:", output)
print("Final weights:", weights)
print("Final bias:", bias)
print("Iterations:", iteration)
