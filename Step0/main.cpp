#include <iostream>
#include <iomanip>
#include <vector>
#include <random>
#include <cmath>
#include <cctype>
#include <algorithm>
#include <string>
#include <sstream>
#include <fstream>
#include <stdexcept>
#include "logistic_regression.hpp"
#include "grad_check.hpp"


struct Dataset{
    std::vector<std::vector<double>> X;
    std::vector<double> y;
};

// Training configuration. Populated from CLI flags (see parse_args / print_usage).
// The dataset is always a file: --data is required, everything else defaults.
struct Config {
    std::string data_path;         // CSV to train on (required in the normal path)
    double       lr     = 0.5;
    int          epochs = 500;
    unsigned int seed   = 42;
    bool         demo   = false;   // --demo: run the built-in teaching demo instead
};

// --- small parsing helpers, defined up top so everything below can use them ---

// Trim leading/trailing ASCII whitespace.
static std::string trim(const std::string& s) {
    std::size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a])))   ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// Parse a whole token as a double. Returns false unless every non-space
// character was consumed (so "1.2x" and "" are rejected, not silently truncated).
static bool parse_double(const std::string& s, double& out) {
    if (s.empty()) return false;
    try {
        std::size_t pos = 0;
        out = std::stod(s, &pos);
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
        return pos == s.size();
    } catch (...) {
        return false;
    }
}

// Split a line on commas. A trailing empty field is dropped by getline; an
// interior empty field (e.g. "1,,3") is kept and later fails numeric parsing.
static std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> out;
    std::stringstream ss(line);
    std::string field;
    while (std::getline(ss, field, ',')) out.push_back(field);
    return out;
}

// Escape a string for embedding in the RESULT JSON line.
static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

// --- forward declarations: main reads as the summary, details below ---
Dataset load_csv(const std::string& path, bool& ok);
Dataset make_blobs(std::size_t n_samples, std::size_t n_dims, std::mt19937& rng);
Dataset make_xor();
Dataset make_tiny();
void    train(Node& node, const Dataset& d, double lr, int epochs);
double  accuracy(const Node& node, const Dataset& d);
void    show_predictions(const Node& node, const Dataset& d);

void    print_usage();
Config  parse_args(int argc, char** argv, bool& ok, bool& help);
int     run_configured(const Config& cfg);
void    run_demo();

// Two modes:
//   nn --data <path>   -> one configured training run on a CSV file, ending in a
//                         machine-readable RESULT line the training service parses.
//   nn --demo          -> the original three-toy demo (a teaching artifact).
// A missing --data (with no --demo) is an error: the service always supplies a file.
int main(int argc, char** argv){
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

    if (cfg.demo) { run_demo(); return 0; }

    if (cfg.data_path.empty()) {
        std::cerr << "error: no dataset provided; --data <path> is required\n\n";
        print_usage();
        return 2;
    }
    return run_configured(cfg);
}

void print_usage() {
    std::cout <<
        "Usage: nn --data <path> [options]\n"
        "       nn --demo\n"
        "       nn --help\n"
        "\n"
        "  Trains a single logistic-regression neuron on a CSV dataset and prints a\n"
        "  machine-readable RESULT line for the training service to parse.\n"
        "\n"
        "  --data is required. The CSV has one sample per row, comma-separated, with\n"
        "  the target label (0 or 1) in the LAST column; the remaining columns are\n"
        "  features. A leading non-numeric header row and blank lines are ignored.\n"
        "\n"
        "Options:\n"
        "  --data <path>    CSV dataset to train on            (required)\n"
        "  --lr <float>     learning rate                      (default: 0.5)\n"
        "  --epochs <int>   training epochs                    (default: 500)\n"
        "  --seed <int>     RNG seed for weight init           (default: 42)\n"
        "  --demo           run the built-in three-toy demo    (needs no file)\n"
        "  -h, --help       show this help\n"
        "\n"
        "Example:\n"
        "  nn --data data.csv --lr 0.1 --epochs 300 --seed 7\n";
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
        if (a == "--demo") { cfg.demo = true; continue; }

        auto value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc)
                throw std::invalid_argument("missing value for " + name);
            return argv[++i];
        };

        if      (a == "--data")   cfg.data_path = value(a);
        else if (a == "--lr")     cfg.lr     = std::stod(value(a));
        else if (a == "--epochs") cfg.epochs = std::stoi(value(a));
        else if (a == "--seed")   cfg.seed   = static_cast<unsigned>(std::stoul(value(a)));
        else { std::cerr << "unknown argument: " << a << "\n"; ok = false; }
    }
    return cfg;
}

// Read a CSV: one sample per row, comma-separated, label in the last column.
// On any problem it prints a specific error (with the offending line number)
// to stderr, sets ok=false, and returns an empty Dataset.
Dataset load_csv(const std::string& path, bool& ok) {
    ok = false;
    std::ifstream in(path);
    if (!in) {
        std::cerr << "error: cannot open data file: " << path << "\n";
        return {};
    }

    Dataset d;
    std::string raw;
    std::size_t line_no = 0;
    std::size_t n_features = 0;
    bool header_consumed = false;   // a header may only be the first content line

    while (std::getline(in, raw)) {
        ++line_no;
        if (!raw.empty() && raw.back() == '\r') raw.pop_back();  // tolerate CRLF
        std::string line = trim(raw);
        if (line.empty()) continue;                              // skip blank lines

        std::vector<std::string> fields = split_csv(line);
        std::vector<double> vals;
        vals.reserve(fields.size());
        std::size_t numeric_count = 0;
        bool all_numeric = true;
        for (const std::string& f : fields) {
            double v = 0.0;
            if (parse_double(trim(f), v)) ++numeric_count;
            else                          all_numeric = false;
            vals.push_back(v);   // placeholder 0.0 for a bad field; used only if all_numeric
        }

        if (!all_numeric) {
            // A whole row of non-numeric fields on the first content line is a
            // column-name header -> skip once. Anything else (a header mid-file,
            // or a row that is only partly non-numeric like "1,,3") is malformed.
            if (numeric_count == 0 && !header_consumed) {
                header_consumed = true;
                continue;
            }
            std::cerr << "error: non-numeric value on line " << line_no
                      << " of " << path << "\n";
            return {};
        }
        header_consumed = true;

        if (vals.size() < 2) {
            std::cerr << "error: line " << line_no << " has " << vals.size()
                      << " column(s); need at least 2 (features + label)\n";
            return {};
        }

        if (d.X.empty()) {
            n_features = vals.size() - 1;
        } else if (vals.size() - 1 != n_features) {
            std::cerr << "error: line " << line_no << " has " << (vals.size() - 1)
                      << " feature(s); expected " << n_features << "\n";
            return {};
        }

        const double label = vals.back();
        if (label != 0.0 && label != 1.0) {
            std::cerr << "error: label on line " << line_no << " is " << label
                      << "; expected 0 or 1 (is the label in the last column?)\n";
            return {};
        }

        vals.pop_back();
        d.X.push_back(std::move(vals));
        d.y.push_back(label);
    }

    if (d.X.empty()) {
        std::cerr << "error: no data rows in " << path << "\n";
        return {};
    }
    ok = true;
    return d;
}

// One configured training run on a CSV file. Emits human-readable progress,
// then a single `RESULT {...}` JSON line for the service to parse. Returns a
// process exit code (0 = ok, 2 = bad input) so the caller can mark jobs failed.
int run_configured(const Config& cfg) {
    if (cfg.epochs < 0) {
        std::cerr << "epochs must be >= 0\n";
        return 2;
    }

    bool ok = true;
    Dataset d = load_csv(cfg.data_path, ok);
    if (!ok) return 2;   // load_csv has already explained why

    std::mt19937 rng(cfg.seed);

    std::cout << "=== training: data=" << cfg.data_path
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
              << "\"data\":\"" << json_escape(cfg.data_path) << "\","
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
