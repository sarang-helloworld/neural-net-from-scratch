// Sanity check: can the network learn XOR? (A single neuron can't, so this
// proves the hidden layer + backprop actually work.)
#include <iostream>
#include "matrix.h"
#include "network.h"

int main() {
    Matrix X(4, 2), Y(4, 2);
    double in[4][2] = {{0,0},{0,1},{1,0},{1,1}};
    int lab[4] = {0, 1, 1, 0};
    for (int i = 0; i < 4; i++) {
        X.at(i, 0) = in[i][0]; X.at(i, 1) = in[i][1];
        Y.at(i, lab[i]) = 1.0;
    }
    Network net(2, 8, 2);
    for (int step = 0; step <= 2000; step++) {
        double loss = net.trainStep(X, Y, 0.5);
        if (step % 500 == 0) std::cout << "step " << step << "  loss " << loss << "\n";
    }
    auto pred = Network::predict(net.forward(X));
    for (int i = 0; i < 4; i++)
        std::cout << in[i][0] << " XOR " << in[i][1] << " -> " << pred[i] << " (want " << lab[i] << ")\n";
    return 0;
}
