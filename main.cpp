#include <iostream>
#include <numeric>
#include <algorithm>
#include <chrono>
#include "matrix.h"
#include "network.h"
#include "mnist.h"

// Build a batch (rows picked by idx[start..end)) from the full dataset.
static void makeBatch(const Matrix& X, const std::vector<int>& y,
                      const std::vector<int>& idx, std::size_t start, std::size_t end,
                      Matrix& bx, Matrix& by) {
    std::size_t n = end - start;
    bx = Matrix(n, X.cols());
    by = Matrix(n, 10);
    for (std::size_t i = 0; i < n; i++) {
        int src = idx[start + i];
        for (std::size_t j = 0; j < X.cols(); j++) bx.at(i, j) = X.at(src, j);
        by.at(i, y[src]) = 1.0;
    }
}

static double accuracy(Network& net, const Matrix& X, const std::vector<int>& y) {
    int correct = 0;
    const std::size_t chunk = 1000;
    for (std::size_t s = 0; s < X.rows(); s += chunk) {
        std::size_t e = std::min(s + chunk, X.rows());
        Matrix bx(e - s, X.cols());
        for (std::size_t i = s; i < e; i++)
            for (std::size_t j = 0; j < X.cols(); j++) bx.at(i - s, j) = X.at(i, j);
        auto pred = Network::predict(net.forward(bx));
        for (std::size_t i = s; i < e; i++) correct += (pred[i - s] == y[i]);
    }
    return 100.0 * correct / static_cast<double>(X.rows());
}

int main(int argc, char** argv) {
    const std::string dir = (argc > 1) ? argv[1] : "data";
    const int epochs = (argc > 2) ? std::atoi(argv[2]) : 5;
    const std::size_t hidden = 128, batchSize = 64;
    const double lr = 0.1;

    std::cout << "Loading MNIST from " << dir << "/ ...\n";
    Matrix Xtrain = loadImages(dir + "/train-images-idx3-ubyte");
    std::vector<int> ytrain = loadLabels(dir + "/train-labels-idx1-ubyte");
    Matrix Xtest = loadImages(dir + "/t10k-images-idx3-ubyte");
    std::vector<int> ytest = loadLabels(dir + "/t10k-labels-idx1-ubyte");
    std::cout << "train: " << Xtrain.rows() << " images, test: " << Xtest.rows() << " images\n";

    Network net(784, hidden, 10);
    std::mt19937 rng(123);
    std::vector<int> idx(Xtrain.rows());
    std::iota(idx.begin(), idx.end(), 0);

    for (int epoch = 1; epoch <= epochs; epoch++) {
        auto t0 = std::chrono::steady_clock::now();
        std::shuffle(idx.begin(), idx.end(), rng);   // new order every epoch
        double lossSum = 0;
        int batches = 0;
        for (std::size_t s = 0; s < idx.size(); s += batchSize) {
            std::size_t e = std::min(s + batchSize, idx.size());
            Matrix bx, by;
            makeBatch(Xtrain, ytrain, idx, s, e, bx, by);
            lossSum += net.trainStep(bx, by, lr);
            batches++;
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "epoch " << epoch << "  loss " << lossSum / batches
                  << "  test accuracy " << accuracy(net, Xtest, ytest) << "%  (" << secs << "s)\n";
    }
    return 0;
}
