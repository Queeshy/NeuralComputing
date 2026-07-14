#include <iostream>
#include <iomanip>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <string>
#include <stdexcept>
#include "logistic_regression.hpp"
#include "grad_check.hpp"


struct Dataset{
    std::vector<std::vector<double>> X;
    std::vector<double> y;
};

// Training configuration, populated from CLI flags (see parse_args / print_usage).
struct Config {
    std::string dataset = "xor";  // xor | tiny | blobs
    double      lr      = 0.5;
    int         epochs  = 500;
    std::size_t samples = 200;    // blobs only
    std::size_t dims    = 4;      // blobs only
    unsigned    seed    = 42;
};

// --- forward declarations: main reads as the summary, details below ---
Dataset make_blobs(std::size_t n_samples, std::size_t n_dims, std::mt19937& rng);
Dataset make_xor();
Dataset make_tiny();
void    train(Node& node, const Dataset& d, double lr, int epochs);
double  accuracy(const Node& node, const Dataset& d);
void    show_predictions(const Node& node, const Dataset& d);

void    print_usage();
Config  parse_args(int argc, char** argv, bool& ok, bool& help);
Dataset make_dataset(const Config& cfg, std::mt19937& rng, bool& ok);
int     run_configured(const Config& cfg);
void    run_demo();

// Two modes:
//   nn                 -> the original three-toy demo (a teaching artifact)
//   nn --dataset ...   -> one configured training run + a machine-readable
//                         RESULT line the training service can parse.
int main(int argc, char** argv){
    if (argc <= 1) {
        run_demo();
        return 0;
    }

    bool ok = true, help = false;
    Config cfg;
    try {
        cfg = parse_args(argc, argv, ok, help);
    } catch (const std::exception& e) {
        std::cerr << "error parsing arguments: " << e.what() << "\n";
        return 2;
    }
    if (help) { print_usage(); return 0; }
    if (!ok)  { print_usage(); return 2; }
    return run_configured(cfg);
}

void print_usage() {
    std::cout <<
        "Usage: nn [options]\n"
        "\n"
        "  With no options, runs the original three-toy demo (tiny, blobs, XOR).\n"
        "  With options, runs a single configured training run and prints a\n"
        "  machine-readable RESULT line at the end.\n"
        "\n"
        "Options:\n"
        "  --dataset <name>   xor | tiny | blobs        (default: xor)\n"
        "  --lr <float>       learning rate             (default: 0.5)\n"
        "  --epochs <int>     training epochs           (default: 500)\n"
        "  --samples <int>    blobs: number of samples  (default: 200)\n"
        "  --dims <int>       blobs: number of features (default: 4)\n"
        "  --seed <int>       RNG seed                  (default: 42)\n"
        "  -h, --help         show this help\n"
        "\n"
        "Example:\n"
        "  nn --dataset blobs --lr 0.1 --epochs 300 --seed 7\n";
}

// Minimal hand-rolled parser for `--key value` flags. Conversion failures
// (e.g. --epochs abc) throw and are turned into a non-zero exit by main.
Config parse_args(int argc, char** argv, bool& ok, bool& help) {
    Config cfg;
    ok = true;
    help = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { help = true; return cfg; }

        auto value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc)
                throw std::invalid_argument("missing value for " + name);
            return argv[++i];
        };

        if      (a == "--dataset") cfg.dataset = value(a);
        else if (a == "--lr")      cfg.lr      = std::stod(value(a));
        else if (a == "--epochs")  cfg.epochs  = std::stoi(value(a));
        else if (a == "--samples") cfg.samples = static_cast<std::size_t>(std::stoul(value(a)));
        else if (a == "--dims")    cfg.dims    = static_cast<std::size_t>(std::stoul(value(a)));
        else if (a == "--seed")    cfg.seed    = static_cast<unsigned>(std::stoul(value(a)));
        else { std::cerr << "unknown argument: " << a << "\n"; ok = false; }
    }
    return cfg;
}

Dataset make_dataset(const Config& cfg, std::mt19937& rng, bool& ok) {
    ok = true;
    if (cfg.dataset == "xor")   return make_xor();
    if (cfg.dataset == "tiny")  return make_tiny();
    if (cfg.dataset == "blobs") return make_blobs(cfg.samples, cfg.dims, rng);
    ok = false;
    return Dataset{};
}

// One configured training run. Emits human-readable progress, then a single
// `RESULT {...}` JSON line for the service to parse. Returns a process exit
// code (0 = ok, 2 = bad configuration) so the caller can mark jobs failed.
int run_configured(const Config& cfg) {
    if (cfg.epochs < 0) {
        std::cerr << "epochs must be >= 0\n";
        return 2;
    }

    std::mt19937 rng(cfg.seed);
    bool ok = true;
    Dataset d = make_dataset(cfg, rng, ok);
    if (!ok) {
        std::cerr << "unknown dataset: " << cfg.dataset
                  << " (expected one of: xor, tiny, blobs)\n";
        return 2;
    }

    std::cout << "=== training: dataset=" << cfg.dataset
              << " lr=" << cfg.lr << " epochs=" << cfg.epochs
              << " samples=" << d.X.size() << " features=" << d.X[0].size()
              << " seed=" << cfg.seed << " ===\n";

    Node node(d.X[0].size(), rng);
    train(node, d, cfg.lr, cfg.epochs);

    const double final_loss = node.binaryLoss(d.y, d.X);
    const double final_acc  = accuracy(node, d);

    std::cout << "final accuracy " << std::fixed << std::setprecision(4)
              << final_acc * 100 << "%\n";

    // --- machine-readable result line for the training service ---
    // A user-supplied lr can diverge the loss to inf/nan; those aren't valid
    // JSON, so guard them to `null` and flag `diverged` instead.
    const bool loss_ok = std::isfinite(final_loss);
    const bool acc_ok  = std::isfinite(final_acc);
    std::cout << std::defaultfloat << std::setprecision(8);  // undo train()'s fixed/4
    std::cout << "RESULT {"
              << "\"dataset\":\"" << cfg.dataset << "\","
              << "\"learning_rate\":" << cfg.lr << ","
              << "\"epochs\":" << cfg.epochs << ","
              << "\"samples\":" << d.X.size() << ","
              << "\"features\":" << d.X[0].size() << ","
              << "\"seed\":" << cfg.seed << ","
              << "\"final_loss\":";
    if (loss_ok) std::cout << final_loss; else std::cout << "null";
    std::cout << ",\"final_accuracy\":";
    if (acc_ok) std::cout << final_acc; else std::cout << "null";
    std::cout << ",\"diverged\":" << ((loss_ok && acc_ok) ? "false" : "true")
              << "}\n";
    return 0;
}

void run_demo() {
    std::mt19937 rng(42);

    std::cout << "=== Toy 1: tiny, linearly separable (2D, 3 samples) ===\n";
    Dataset tiny = make_tiny();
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

Dataset make_tiny() {
    Dataset d;
    d.X = {{1.0, 2.0}, {-1.0, -1.5}, {2.0, -0.5}};
    d.y = {1.0, 0.0, 1.0};
    return d;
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
