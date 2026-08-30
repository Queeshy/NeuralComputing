#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <random>
#include <numeric>
#include <algorithm>
#include <fstream>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include "matrix.hpp"
#include "math.hpp"
#include "tensor.hpp"
#include "ops.hpp"
#include "nn.hpp"
#include "optim.hpp"
#include "grad_check.hpp"

// ============================================================================
// Rung 2 driver -- same job as Step1/main.cpp: train on XOR or MNIST and print
// a machine-readable RESULT line for the training service (backend/services/
// runner.py). Same flags, same exit codes (0 = ok, 2 = bad input), same JSON
// shape -- deliberately, so the two rungs are directly comparable: run both with
// the same --seed and --lr and the loss curves should track each other, because
// the engine is computing the same gradients Rung 1 derived by hand.
//
// Everything from `struct Data` down to load_mnist() is UNCHANGED Rung 1 glue:
// argument parsing, the big-endian idx reader, one-hot encoding, row gathering.
// Copy those bodies across from Step1/main.cpp verbatim -- they are not what
// this rung is teaching, and retyping them teaches nothing.
//
// What genuinely changes is small and worth doing by hand:
//   * train_mlp()  -- the training loop is now the PyTorch loop
//                     (zero_grad / forward / loss / backward / step)
//   * run_grad_check() -- checks TENSORS via a loss builder, not a Layer
// ============================================================================

// A dataset in the model's Matrix form. Identical to Rung 1: raw data stays
// plain Matrix, and is only wrapped in a Tensor at the moment it enters a graph
// (input_tensor, requires_grad = false -- you never update the training set).
struct Data {
    Matrix X_train, Y_train;
    Matrix X_test,  Y_test;   // empty (0x0) when the dataset has no test split
    int features = 0;
    int classes  = 0;
};

// Training configuration. Sentinel fields (-1 / empty) are filled with
// dataset-specific defaults once --dataset is known.
struct Config {
    std::string      dataset;                 // "xor" | "mnist" (required)
    std::vector<int> hidden;                  // hidden layer widths, e.g. {32}
    Activation       activation = TANH;       // hidden-layer activation
    bool             activation_set = false;
    double           lr         = -1.0;
    int              epochs     = -1;
    int              batch_size = -1;
    int              limit      = -1;         // cap on training samples (0 = all)
    unsigned int     seed       = 42;         // RNG seed (weight init + shuffle)
    std::string      data_dir   = "data";     // folder holding the MNIST idx files
    bool             grad_check = false;      // --grad-check: verify, then exit
    bool             help       = false;
};

// --- forward declarations: main reads as the summary, details below ----------
void   print_usage();
Config parse_args(int argc, char** argv, bool& ok);
bool   parse_hidden(const std::string& s, std::vector<int>& out);
bool   parse_activation(const std::string& s, Activation& out);
const char* activation_name(Activation a);
void   apply_defaults(Config& cfg);

Data make_xor();
Data load_mnist(const Config& cfg);

int    run_configured(const Config& cfg);
int    run_grad_check(const Config& cfg);
void   train_mlp(MLP& mlp, SGD& opt, const Config& cfg,
                 const Matrix& X, const Matrix& Y, std::mt19937& rng);
double loss_of(MLP& mlp, const Matrix& X, const Matrix& Y);
double accuracy(MLP& mlp, const Matrix& X, const Matrix& Y);

// Two modes:
//   nn --dataset <name>                one training run, ending in a RESULT line.
//   nn --dataset <name> --grad-check   verify the ENGINE's gradients, then exit.
int main(int argc, char** argv) {
    // TODO: copy Rung 1's main() body verbatim -- parse, handle --help, reject an
    //       empty or unknown --dataset with exit code 2, apply_defaults, then
    //       dispatch to run_grad_check or run_configured. Nothing here changes.
    (void)argc; (void)argv;
    return 0;
}

void print_usage() {
    // TODO: copy from Step1/main.cpp; the flags are identical. Only the opening
    //       description changes -- this binary trains the MLP through the
    //       autodiff engine, with no hand-written gradients anywhere.
}

// --- Rung 1 glue: copy these bodies across unchanged ------------------------
Config parse_args(int argc, char** argv, bool& ok) {
    // TODO: copy from Step1/main.cpp (hand-rolled `--key value` parser).
    (void)argc; (void)argv; ok = true;
    return Config{};
}

bool parse_hidden(const std::string& s, std::vector<int>& out) {
    // TODO: copy from Step1/main.cpp ("64,32" -> {64,32}).
    (void)s; (void)out;
    return false;
}

bool parse_activation(const std::string& s, Activation& out) {
    // TODO: copy from Step1/main.cpp (tanh|sigmoid|relu).
    (void)s; (void)out;
    return false;
}

const char* activation_name(Activation a) {
    // TODO: copy from Step1/main.cpp.
    (void)a;
    return "?";
}

void apply_defaults(Config& cfg) {
    // TODO: copy from Step1/main.cpp. Per-dataset defaults:
    //   xor    --hidden 8  --activation tanh --lr 0.5 --epochs 2000 --batch 4
    //   mnist  --hidden 32 --activation relu --lr 0.1 --epochs 15   --batch 64 --limit 10000
    (void)cfg;
}

Data make_xor() {
    // TODO: copy from Step1/main.cpp. XOR as 2-class one-hot: X is the 4 corners,
    //       Y is {1,0},{0,1},{0,1},{1,0}.
    return Data{};
}

Data load_mnist(const Config& cfg) {
    // TODO: copy from Step1/main.cpp, along with its static helpers
    //       (read_be_u32, resolve_path, load_idx_images, load_idx_labels,
    //       load_split). Big-endian idx parsing, pixels scaled to [0,1],
    //       labels one-hot to 10 classes.
    (void)cfg;
    return Data{};
}

// Copy the rows idx[start .. start+bs) of `src` into a fresh (bs x cols) matrix.
static Matrix gather_rows(const Matrix& src, const std::vector<int>& idx, int start, int bs) {
    // TODO: copy from Step1/main.cpp.
    (void)src; (void)idx; (void)start; (void)bs;
    return Matrix{};
}

// ----------------------------------------------------------------------------
// Evaluation -- forward only. Note it still builds a graph (the ops always
// record their closures) which is then thrown away unused. Correct but wasteful:
// this is precisely what PyTorch's torch.no_grad() suppresses, and a good thing
// to notice now and optimise later via the requires_grad flag on Tensor.
// ----------------------------------------------------------------------------

double loss_of(MLP& mlp, const Matrix& X, const Matrix& Y) {
    // TODO 1: TensorPtr x = input_tensor(X);
    // TODO 2: TensorPtr logits = mlp.forward(x);
    // TODO 3: return op_softmax_cross_entropy(logits, Y)->data.row_values[0];
    //         (the loss node is 1x1 -- element 0 IS the scalar loss).
    (void)mlp; (void)X; (void)Y;
    return 0.0;
}

double accuracy(MLP& mlp, const Matrix& X, const Matrix& Y) {
    // TODO: as Rung 1's accuracy(), but read the logits out of the returned
    //       tensor's ->data. argmax over class columns, compare with the argmax
    //       of the one-hot truth row.
    (void)mlp; (void)X; (void)Y;
    return 0.0;
}

// ----------------------------------------------------------------------------
// Training -- THE payoff. Put this next to Step1's train_mlp() and read them
// together: same loop, but `mlp.backward(grad)` and the per-layer update() calls
// are replaced by loss->backward() and opt.step(), and the explicit
// softmax_cross_entropy_loss_grad() call is gone entirely -- the loss OP now
// owns its own derivative.
//
// The inner loop is the canonical five lines, in this exact order:
//
//     opt.zero_grad();                                 // clear last step
//     TensorPtr logits = mlp.forward(x);               // build the graph
//     TensorPtr loss   = op_softmax_cross_entropy(logits, by);
//     loss->backward();                                // fill every param grad
//     opt.step();                                      // apply them
//
// Order matters and each line has a failure mode worth knowing:
//   * zero_grad AFTER backward -> you erase the gradients you just computed and
//     the model never learns (loss flat).
//   * no zero_grad at all      -> gradients accumulate across steps, the
//     effective lr grows every step, loss explodes.
//   * step BEFORE backward     -> you update on the previous step's gradients.
//
// Also note: a FRESH graph is built every mini-batch and dropped at the end of
// the iteration (the last TensorPtr to it goes out of scope). The parameters
// survive because the model still holds them. Allocating a whole graph per step
// is the obvious inefficiency, and "reuse buffers instead of allocating per op"
// is exactly the optimisation the roadmap flags for this rung.
// ----------------------------------------------------------------------------
void train_mlp(MLP& mlp, SGD& opt, const Config& cfg,
               const Matrix& X, const Matrix& Y, std::mt19937& rng) {
    // TODO 1: set up the shuffled index vector and batch size exactly as Rung 1
    //         (std::iota, then std::shuffle per epoch with `rng`).
    // TODO 2: for each epoch, for each mini-batch:
    //           - gather_rows to build bx / by (plain Matrix)
    //           - TensorPtr x = input_tensor(bx)   -- requires_grad = false
    //           - run the five lines above
    // TODO 3: report loss + train accuracy every max(1, epochs/10) epochs, in the
    //         same format as Rung 1 so the two runs can be diffed line by line.
    (void)mlp; (void)opt; (void)cfg; (void)X; (void)Y; (void)rng;
}

// ----------------------------------------------------------------------------
// Modes
// ----------------------------------------------------------------------------

// Build [features, hidden..., classes] and the matching activations with a
// LINEAR output layer (the softmax lives in the loss op).
static void build_topology(const Config& cfg, const Data& d,
                           std::vector<int>& sizes, std::vector<Activation>& acts) {
    // TODO: copy from Step1/main.cpp.
    (void)cfg; (void)d; (void)sizes; (void)acts;
}

int run_configured(const Config& cfg) {
    // TODO 1: load the dataset (make_xor / load_mnist), exit 2 with a clean
    //         stderr message on failure.
    // TODO 2: std::mt19937 rng(cfg.seed); build_topology; MLP mlp(sizes, acts, rng);
    // TODO 3: SGD opt(mlp.parameters(), cfg.lr);   <-- the new line vs Rung 1
    // TODO 4: print the "=== training: ... ===" banner (same fields as Rung 1).
    // TODO 5: train_mlp(mlp, opt, cfg, d.X_train, d.Y_train, rng);
    // TODO 6: compute final train loss / train acc / test acc.
    // TODO 7: emit the RESULT line -- keep the key set IDENTICAL to Rung 1 so the
    //         service parses both rungs with one code path:
    //
    //   RESULT {"dataset":"xor","topology":"2-8-2","activation":"tanh",
    //           "learning_rate":0.5,"epochs":2000,"batch_size":4,
    //           "train_samples":4,"test_samples":0,"features":2,"classes":2,
    //           "seed":42,"final_loss":0.0012,"train_accuracy":1.0,
    //           "test_accuracy":null,"diverged":false}
    //
    //         Non-finite metrics (a user-supplied lr can diverge the loss to
    //         inf/nan, which is not valid JSON) must be emitted as null with
    //         "diverged":true -- guard with std::isfinite, as in Rung 1.
    // TODO 8: return 0.
    (void)cfg;
    return 0;
}

// The Rung 2 checkpoint. Two independent checks, mirroring Rung 1's pair so the
// same code paths are covered, but now driven through the engine:
//
//   1. a small MULTI-LAYER MLP (TANH hidden, LINEAR output) scored by the fused
//      softmax/cross-entropy -- the exact configuration training uses. Covers
//      matmul, add_bias (broadcast), the tanh backward and the fused loss, and
//      because it is multi-layer it is the check that actually exercises the
//      topological walk and the chain composition across layers -- the part
//      Rung 1's single-Layer checker had no equivalent of.
//   2. a SINGLE Linear(TANH) scored by op_mse -- the non-fused path. Check 1's
//      loss folds the softmax into its own derivative; this one does not, so it
//      is the only check that tests a plain dL/da flowing into an activation
//      backward. Directly mirrors Rung 1's `Layer tanh_layer` + MSE case.
//
// Note check 2 uses a bare Linear, NOT an MLP: the MLP ctor requires a LINEAR
// output layer (the softmax lives in the loss op), so a tanh-output MLP would
// throw. check_gradients takes a plain vector<TensorPtr> precisely so it can
// check a loose layer, a whole model, or a single op you just wrote.
int run_grad_check(const Config& cfg) {
    // TODO 1: std::mt19937 rng(cfg.seed); make a small random input Matrix X
    //         (e.g. batch 5, features 4) and a random one-hot truth Y (3 classes).
    //         Small on purpose -- the check is O(params) forward passes.
    // TODO 2: build a small MLP, e.g. {4, 6, 3} with acts {TANH, LINEAR}.
    // TODO 3: define the loss builder -- a lambda capturing the model and data
    //         that REBUILDS the graph from current weights every call:
    //
    //           LossBuilder build = [&]() {
    //               return op_softmax_cross_entropy(mlp.forward(input_tensor(X)), Y);
    //           };
    //
    //         Rebuilding is mandatory: numerical_grad perturbs a weight, and a
    //         cached graph still holds the OLD forward values in its closures.
    // TODO 4: check_gradients(mlp.parameters(), build, "softmax+CE, 4-6-3 MLP").
    // TODO 5: check 2 -- a bare `Linear layer(4, 3, TANH, rng);` (not an MLP),
    //         a real-valued target Matrix in (-1, 1) to match tanh's range, and
    //         a builder returning op_mse(layer.forward(input_tensor(X)), Y_reg).
    //         Params to check: {layer.weight, layer.bias}.
    // TODO 6: print "Overall: PASS/FAIL"; return 0 on pass, 1 on failure.
    (void)cfg;
    return 1;
}
