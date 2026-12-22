import numpy as np
import time

size = 1000000

# Create identical datasets

a = [2.0] * size
b = [3.0] * size

a_np = np.array(a)
b_np = np.array(b)


# Standard Python

start = time.perf_counter()

result = []

for i in range(size):
    result.append(a[i] * b[i])

end = time.perf_counter()

python_time = end - start


# NumPy

start = time.perf_counter()

result_np = a_np * b_np

end = time.perf_counter()

numpy_time = end - start


# Results

print("Python time:", python_time)
print("NumPy time:", numpy_time)

print("Speedup:", python_time / numpy_time)

print("Same results:", np.allclose(result, result_np))