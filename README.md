# Neural network from scratch (C++)

A neural network that reads handwritten digits, written in plain C++ with **no ML libraries**. The matrix math, forward pass, backpropagation and training loop are all my own code. Only the C++ standard library is used.

**Result: 96.84% accuracy** on the 10,000 MNIST test images (images the network never trained on), after 5 epochs, about 1.8 seconds per epoch on a MacBook.

## Why I built this

Most ML code is a few lines of PyTorch. I wanted to know what actually happens inside those lines, so I rebuilt the pieces by hand: how a layer is just a matrix multiplication, how an error is traced backwards through the network, and how the weights get nudged to reduce it.

## How it works

```
784 pixels  ->  128 hidden neurons (ReLU)  ->  10 outputs (softmax)
```

1. **Forward pass:** a batch of 64 images becomes a 64 x 784 matrix, which is multiplied by the weight matrices to produce 10 probabilities per image.
2. **Loss:** cross-entropy measures how much probability the network gave to the correct digit.
3. **Backpropagation:** the error flows backwards through the layers using the chain rule, giving a gradient for each of the 101,770 weights.
4. **Gradient descent:** every weight moves a small step (learning rate 0.1) in the direction that lowers the loss.

Details: He weight initialization, mini-batches of 64, data reshuffled every epoch, softmax computed with the max subtracted to avoid overflow.

## Files

| File | What it does |
|---|---|
| `matrix.h` | Matrix class: multiply, transpose, element-wise ops, bias add |
| `network.h` | The network: forward pass, backpropagation, weight update |
| `mnist.h` | Reads the MNIST binary (IDX) file format |
| `main.cpp` | Trains on MNIST and prints accuracy each epoch |
| `xor_test.cpp` | Sanity check: learns XOR, which a single neuron cannot |
| `download_mnist.sh` | Downloads the dataset |

## Run it

Needs a C++17 compiler (`clang++` or `g++`).

```bash
./download_mnist.sh
clang++ -std=c++17 -O2 -Wall -Wextra main.cpp -o main
./main data 5
```

Sample output:

```
epoch 1  loss 0.360774  test accuracy 93.24%  (1.77s)
epoch 2  loss 0.193346  test accuracy 94.84%  (1.77s)
epoch 3  loss 0.145896  test accuracy 96.23%  (1.77s)
epoch 4  loss 0.118869  test accuracy 96.26%  (1.77s)
epoch 5  loss 0.100151  test accuracy 96.84%  (1.77s)
```

Run the XOR check with:

```bash
clang++ -std=c++17 -O2 xor_test.cpp -o xor_test && ./xor_test
```

## Experiments

Changes I tried, one at a time (baseline: 128 hidden neurons, learning rate 0.1, 5 epochs):

| Change | Test accuracy | What I noticed |
|---|---|---|
| Baseline | 96.84% | |
| Learning rate 0.001 | _fill in_ | _fill in_ |
| Learning rate 5.0 | _fill in_ | _fill in_ |
| 16 hidden neurons | _fill in_ | _fill in_ |
| 512 hidden neurons | _fill in_ | _fill in_ |
| 20 epochs | _fill in_ | _fill in_ |
| ReLU removed | _fill in_ | _fill in_ |

## What I learned

_Write 3 or 4 sentences in your own words after the experiments: what surprised you, what broke, what you'd try next._

## Next steps

- Add a second hidden layer
- Try momentum or Adam instead of plain gradient descent
- Use this network as the target for adversarial image attacks (my next project)
