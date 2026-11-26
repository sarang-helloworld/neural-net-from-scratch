#pragma once
#include "matrix.h"
#include <fstream>
#include <string>
#include <cstdint>
#include <stdexcept>

// MNIST files store integers in big-endian byte order.
inline std::uint32_t readBE32(std::ifstream& f) {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    return (std::uint32_t(b[0]) << 24) | (std::uint32_t(b[1]) << 16) |
           (std::uint32_t(b[2]) << 8) | std::uint32_t(b[3]);
}

// Returns (n x 784) matrix with pixels scaled to 0..1.
inline Matrix loadImages(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    if (readBE32(f) != 2051) throw std::runtime_error("bad image file: " + path);
    std::size_t n = readBE32(f), rows = readBE32(f), cols = readBE32(f);
    Matrix X(n, rows * cols);
    for (std::size_t i = 0; i < n; i++)
        for (std::size_t j = 0; j < rows * cols; j++) {
            unsigned char px;
            f.read(reinterpret_cast<char*>(&px), 1);
            X.at(i, j) = px / 255.0;
        }
    return X;
}

inline std::vector<int> loadLabels(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    if (readBE32(f) != 2049) throw std::runtime_error("bad label file: " + path);
    std::size_t n = readBE32(f);
    std::vector<int> y(n);
    for (std::size_t i = 0; i < n; i++) {
        unsigned char l;
        f.read(reinterpret_cast<char*>(&l), 1);
        y[i] = l;
    }
    return y;
}
