#pragma once
#include <vector>
#include <cstddef>
#include <cmath>
#include <stdexcept>
#include <random>
#include <functional>

// A grid of numbers, stored as one flat list, row after row.
class Matrix {
public:
    Matrix() : rows_(0), cols_(0) {}
    Matrix(std::size_t rows, std::size_t cols)
        : rows_(rows), cols_(cols), data_(rows * cols, 0.0) {}

    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }

    double& at(std::size_t r, std::size_t c) { return data_[r * cols_ + c]; }
    double at(std::size_t r, std::size_t c) const { return data_[r * cols_ + c]; }

    // Fill with random numbers: mean 0, spread = stddev.
    void randomize(std::mt19937& rng, double stddev) {
        std::normal_distribution<double> dist(0.0, stddev);
        for (auto& x : data_) x = dist(rng);
    }

    // Matrix multiplication: (n x k) * (k x m) = (n x m)
    Matrix operator*(const Matrix& o) const {
        if (cols_ != o.rows_) throw std::runtime_error("matmul: shape mismatch");
        Matrix out(rows_, o.cols_);
        for (std::size_t i = 0; i < rows_; i++)
            for (std::size_t k = 0; k < cols_; k++) {
                double a = at(i, k);
                for (std::size_t j = 0; j < o.cols_; j++)
                    out.at(i, j) += a * o.at(k, j);
            }
        return out;
    }

    // Flip rows and columns.
    Matrix transpose() const {
        Matrix out(cols_, rows_);
        for (std::size_t i = 0; i < rows_; i++)
            for (std::size_t j = 0; j < cols_; j++)
                out.at(j, i) = at(i, j);
        return out;
    }

    Matrix operator+(const Matrix& o) const { return zip(o, [](double a, double b) { return a + b; }); }
    Matrix operator-(const Matrix& o) const { return zip(o, [](double a, double b) { return a - b; }); }

    // Element-by-element multiply (not matrix multiplication).
    Matrix hadamard(const Matrix& o) const { return zip(o, [](double a, double b) { return a * b; }); }

    Matrix scaled(double s) const {
        Matrix out(rows_, cols_);
        for (std::size_t i = 0; i < data_.size(); i++) out.data_[i] = data_[i] * s;
        return out;
    }

    // Add a 1 x cols row (the bias) to every row.
    Matrix addRow(const Matrix& row) const {
        if (row.rows_ != 1 || row.cols_ != cols_) throw std::runtime_error("addRow: shape mismatch");
        Matrix out = *this;
        for (std::size_t i = 0; i < rows_; i++)
            for (std::size_t j = 0; j < cols_; j++)
                out.at(i, j) += row.at(0, j);
        return out;
    }

    // Sum each column into a 1 x cols row.
    Matrix colSums() const {
        Matrix out(1, cols_);
        for (std::size_t i = 0; i < rows_; i++)
            for (std::size_t j = 0; j < cols_; j++)
                out.at(0, j) += at(i, j);
        return out;
    }

    // Apply a function to every element.
    Matrix map(const std::function<double(double)>& f) const {
        Matrix out(rows_, cols_);
        for (std::size_t i = 0; i < data_.size(); i++) out.data_[i] = f(data_[i]);
        return out;
    }

    // In-place: this -= lr * grad  (the "nudge the knobs" step)
    void subtractScaled(const Matrix& grad, double lr) {
        for (std::size_t i = 0; i < data_.size(); i++) data_[i] -= lr * grad.data_[i];
    }

private:
    Matrix zip(const Matrix& o, const std::function<double(double, double)>& f) const {
        if (rows_ != o.rows_ || cols_ != o.cols_) throw std::runtime_error("shape mismatch");
        Matrix out(rows_, cols_);
        for (std::size_t i = 0; i < data_.size(); i++) out.data_[i] = f(data_[i], o.data_[i]);
        return out;
    }

    std::size_t rows_, cols_;
    std::vector<double> data_;
};
