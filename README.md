# Neural network from scratch (C++)

This is a small program that learns to read handwritten numbers (0 to 9). I made it in C++ without any machine learning library. The math for it is all in the code. It only uses what C++ already comes with.

It gets **96.84%** right on pictures it has never seen before.

## Why I made this

I kept hearing "just use PyTorch". I wanted to see what is inside instead of treating it like magic. It turns out it is mostly multiplying grids of numbers, plus a little bit of school calculus.

I made this while I was learning. I used Claude (an AI) to explain the parts I got stuck on.

## How it works

Each picture is 28 by 28 tiny dots, so that is 784 numbers (how bright each dot is). The program takes those 784 numbers and gives back 10 scores, one for each digit. The biggest score is its answer.

At the start, the program's own numbers are random, so it guesses badly. Then it practices:

1. It guesses on 64 pictures.
2. It checks how wrong it was.
3. It works out which of its numbers caused the mistakes. This part is called backpropagation.
4. It changes each number a tiny bit so it is less wrong next time.

It does this again and again. After 5 rounds over all 60,000 training pictures, it gets almost 97 out of 100 right.

A few words I use:
- **epoch**: one full round over all the training pictures
- **loss**: a score for how wrong it is. Lower is better.
- **test pictures**: 10,000 pictures it never practiced on. The 96.84% is measured on these, so it can't cheat by remembering.

## Files

- `matrix.h`: the grid-of-numbers code (multiply, add, flip)
- `network.h`: the network itself, the guessing and the learning
- `mnist.h`: reads the picture files
- `main.cpp`: trains the network and prints how well it does
- `xor_test.cpp`: a tiny test to check the learning really works
- `download_mnist.sh`: downloads the pictures

## How to run it

You need a C++ compiler (`clang++` or `g++`).

```
./download_mnist.sh
clang++ -std=c++17 -O2 -Wall -Wextra main.cpp -o main
./main data 5
```

What I got on my MacBook:

```
epoch 1  loss 0.360774  test accuracy 93.24%  (1.77s)
epoch 2  loss 0.193346  test accuracy 94.84%  (1.77s)
epoch 3  loss 0.145896  test accuracy 96.23%  (1.77s)
epoch 4  loss 0.118869  test accuracy 96.26%  (1.77s)
epoch 5  loss 0.100151  test accuracy 96.84%  (1.77s)
```

To run the small XOR test:

```
clang++ -std=c++17 -O2 xor_test.cpp -o xor_test && ./xor_test
```

## Things I tried

I changed one thing at a time and ran it again. (Starting point: 128 middle neurons, learning rate 0.1, 5 epochs.)

| What I changed | Accuracy | What happened |
|---|---|---|
| Nothing | 96.84% | |
| Learning rate 0.001 | | |
| Learning rate 5.0 | | |
| 16 middle neurons | | |
| 512 middle neurons | | |
| 20 epochs | | |
| Took out ReLU | | |

## What I learned

**It learns fast.** After just the first round, which took under 2 seconds, it was already 93% right. I thought it would take a lot longer than that.

**One neuron is not enough for some problems.** The XOR test is a tiny problem that a single neuron can't solve. It only works because of the middle layer and the ReLU step. Seeing it go from wrong to right was the moment learning started to make sense to me.

**What broke (not the code, my git):** I made my first commit before I made the `.gitignore` file. So the whole dataset (about 55 MB), my compiled programs, and my editor settings went into git. Adding `.gitignore` afterwards did not take them out. I had to delete the git history and start again before I pushed. Now I always make `.gitignore` first.

**A small mistake:** at one point I pasted a list of file names into the terminal by accident and it said "command not found" seven times.

**Still hard for me:** backpropagation. I can say what it does (it sends the blame for the mistake backwards through the network), but I can't yet work through the math by hand without looking. I'm working on that.

## What I'll try next

- Add a second middle layer and see if it gets better
- Try a smarter way of changing the numbers (Adam) instead of the simple way
- Trick this network with tiny changes to pictures that people can't see, and then try to stop that (my next project)
