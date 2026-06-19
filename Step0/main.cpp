#include <iostream>
#include <iomanip>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include "logistic_regression.hpp"
#include "grad_check.hpp"


struct Dataset{
    std::vector<std::vector<double>> X;
    std::vector<double> y;
};

// --- forward declarations: main reads as the summary, details below ---
Dataset make_blobs(std::size_t n_samples, std::size_t n_dims, std::mt19937& rng);
Dataset make_xor();
void    train(Node& node, const Dataset& d, double lr, int epochs);
double  accuracy(const Node& node, const Dataset& d);
void    show_predictions(const Node& node, const Dataset& d);

int main(){
    std::mt19937 rng(42);

    std::cout << "=== Toy 1: tiny, linearly separable (2D, 3 samples) ===\n";
    Dataset tiny;
    tiny.X = {{1.0, 2.0}, {-1.0, -1.5}, {2.0, -0.5}};
    tiny.y = {1.0, 0.0, 1.0};
    Node n1(tiny.X[0].size(), rng);
    train(n1, tiny, 0.1, 100);
    std::cout << "final accuracy " << accuracy(n1, tiny) * 100 << "%\n\n";

    std::cout << "=== Toy 2: larger, linearly separable (4D, 200 samples) ===\n";
    Dataset blobs = make_blobs(200, 4, rng);
    Node n2(blobs.X[0].size(), rng);
    train(n2, blobs, 0.1, 300);
    std::cout << "final accuracy " << accuracy(n2, blobs) * 100 << "%\n\n";
    run(n2, blobs.X, blobs.y);

    std::cout << "=== Toy 3: XOR, NOT linearly separable (2D, 4 samples) ===\n";
    Dataset xr = make_xor();
    Node n3(xr.X[0].size(), rng);
    train(n3, xr, 0.5, 500);
    std::cout << "final accuracy " << accuracy(n3, xr) * 100 << "%\n";
    show_predictions(n3, xr);
    std::cout << "A single neuron is a straight-line cut: it cannot separate XOR.\n"
                 "That is the motivation for a hidden layer (the MLP, Rung 1).\n";
}

// Linearly separable in any dimension: label each point by a fixed random
// hyperplane, and reject points inside a margin band so a clean gap exists
// (guarantees a separating hyperplane the neuron can actually find).
Dataset make_blobs(std::size_t n_samples, std::size_t n_dims, std::mt19937& rng) {
    std::normal_distribution<double> feat(0.0, 1.0);
    std::normal_distribution<double> wdist(0.0, 1.0);

    std::vector<double> w_true(n_dims);
    for (double& w : w_true) w = wdist(rng);

    const double margin = 1.0;
    Dataset d;
    while (d.X.size() < n_samples) {
        std::vector<double> x(n_dims);
        for (double& v : x) v = feat(rng);
        const double s = dot(x, w_true);
        if (std::abs(s) < margin) continue;   // keep a clear gap
        d.X.push_back(x);
        d.y.push_back(s > 0.0 ? 1.0 : 0.0);
    }
    return d;
}

Dataset make_xor() {
    Dataset d;
    d.X = {{0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}};
    d.y = {0.0, 1.0, 1.0, 0.0};
    return d;
}

void train(Node& node, const Dataset& d, double lr, int epochs) {
    std::cout << std::fixed << std::setprecision(4);
    const int every = std::max(1, epochs / 10);
    for (int e = 0; e < epochs; ++e) {
        Node::Grad g = node.gradient(d.X, d.y);
        node.update(g, lr);
        if (e % every == 0 || e == epochs - 1) {
            std::cout << "epoch " << std::setw(4) << e
                      << "  loss " << node.binaryLoss(d.y, d.X)
                      << "  acc " << accuracy(node, d) * 100 << "%\n";
        }
    }
}

double accuracy(const Node& node, const Dataset& d) {
    std::size_t correct = 0;
    for (std::size_t i = 0; i < d.X.size(); ++i)
        if ((node.forward(d.X[i]) >= 0.5 ? 1.0 : 0.0) == d.y[i]) ++correct;
    return static_cast<double>(correct) / d.X.size();
}

void show_predictions(const Node& node, const Dataset& d) {
    for (std::size_t i = 0; i < d.X.size(); ++i) {
        std::cout << "  x=(";
        for (std::size_t j = 0; j < d.X[i].size(); ++j)
            std::cout << d.X[i][j] << (j + 1 < d.X[i].size() ? ", " : "");
        std::cout << ")  target " << d.y[i]
                  << "  pred " << node.forward(d.X[i]) << "\n";
    }
}
