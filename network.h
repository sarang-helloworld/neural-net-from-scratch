#pragma once
#include "matrix.h"
#include <algorithm>

// Two-layer network: input -> hidden (ReLU) -> output (softmax).
// Every function works on a whole batch at once: each ROW is one example.
class Network {
public:
    Network(std::size_t in, std::size_t hidden, std::size_t out, unsigned seed = 42)
        : W1_(in, hidden), b1_(1, hidden), W2_(hidden, out), b2_(1, out) {
        std::mt19937 rng(seed);
        // He initialization: keeps signals from shrinking/exploding with ReLU.
        W1_.randomize(rng, std::sqrt(2.0 / in));
        W2_.randomize(rng, std::sqrt(2.0 / hidden));
    }

    // FORWARD PASS: turn inputs into probabilities. Returns (n x out).
    Matrix forward(const Matrix& X) {
        X_ = X;
        Z1_ = (X * W1_).addRow(b1_);
        A1_ = Z1_.map([](double z) { return z > 0 ? z : 0.0; });   // ReLU
        Z2_ = (A1_ * W2_).addRow(b2_);
        P_ = softmax(Z2_);
        return P_;
    }

    // BACKPROPAGATION + weight update for one batch.
    // Y is one-hot labels (n x out). Returns the average loss.
    double trainStep(const Matrix& X, const Matrix& Y, double lr) {
        Matrix P = forward(X);
        const double n = static_cast<double>(X.rows());

        // How wrong was each output? For softmax + cross-entropy this is just (P - Y).
        Matrix dZ2 = (P - Y).scaled(1.0 / n);
        Matrix dW2 = A1_.transpose() * dZ2;
        Matrix db2 = dZ2.colSums();

        // Push the error backwards through W2, then through the ReLU.
        Matrix dA1 = dZ2 * W2_.transpose();
        Matrix reluGrad = Z1_.map([](double z) { return z > 0 ? 1.0 : 0.0; });
        Matrix dZ1 = dA1.hadamard(reluGrad);
        Matrix dW1 = X_.transpose() * dZ1;
        Matrix db1 = dZ1.colSums();

        // Nudge every knob a little in the direction that lowers the loss.
        W2_.subtractScaled(dW2, lr);
        b2_.subtractScaled(db2, lr);
        W1_.subtractScaled(dW1, lr);
        b1_.subtractScaled(db1, lr);

        return crossEntropy(P, Y);
    }

    // Index of the highest probability in each row.
    static std::vector<int> predict(const Matrix& P) {
        std::vector<int> out(P.rows());
        for (std::size_t i = 0; i < P.rows(); i++) {
            std::size_t best = 0;
            for (std::size_t j = 1; j < P.cols(); j++)
                if (P.at(i, j) > P.at(i, best)) best = j;
            out[i] = static_cast<int>(best);
        }
        return out;
    }

private:
    // Turn raw scores into probabilities that sum to 1 (row by row).
    static Matrix softmax(const Matrix& Z) {
        Matrix out(Z.rows(), Z.cols());
        for (std::size_t i = 0; i < Z.rows(); i++) {
            double mx = Z.at(i, 0);
            for (std::size_t j = 1; j < Z.cols(); j++) mx = std::max(mx, Z.at(i, j));
            double sum = 0;
            for (std::size_t j = 0; j < Z.cols(); j++) {
                out.at(i, j) = std::exp(Z.at(i, j) - mx);  // subtract max: avoids overflow
                sum += out.at(i, j);
            }
            for (std::size_t j = 0; j < Z.cols(); j++) out.at(i, j) /= sum;
        }
        return out;
    }

    // Average of -log(probability given to the correct class).
    static double crossEntropy(const Matrix& P, const Matrix& Y) {
        double total = 0;
        for (std::size_t i = 0; i < P.rows(); i++)
            for (std::size_t j = 0; j < P.cols(); j++)
                if (Y.at(i, j) > 0.5) total -= std::log(P.at(i, j) + 1e-12);
        return total / static_cast<double>(P.rows());
    }

    Matrix W1_, b1_, W2_, b2_;      // the knobs
    Matrix X_, Z1_, A1_, Z2_, P_;   // saved values from the forward pass
};
