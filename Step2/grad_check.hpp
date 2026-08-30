#pragma once
#include <cmath>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <functional>
#include "tensor.hpp"
#include "ops.hpp"

// ============================================================================
// Rung 2 -- the CHECKPOINT: does the engine actually compute correct gradients?
//
// The roadmap's bar: "a numerical gradient check passes (analytical grad ≈
// (f(w+ε) − f(w−ε)) / 2ε)". Same idea as Step1/grad_check.hpp, but generalised
// in the way that matters, and the generalisation is the point:
//
//   Rung 1's checker knew about a Layer. It reached into layer.weight and
//   layer.grad_weight by name, and only ever tested THOSE two members. A new
//   layer type would have needed a new checker.
//
//   This one knows about nothing. It takes a list of parameter TENSORS and a
//   callable that produces a scalar loss. It will therefore check an MLP, an
//   LSTM, a transformer, or a single op you just wrote -- unchanged, forever.
//   That is the same "write it once, works for every architecture" property the
//   engine itself has, applied to the test.
//
// The other simplification: Rung 1's checker had a long warning about pairing a
// loss with its matching gradient function, because a mismatched pair silently
// double-counted the activation derivative. That entire class of bug is gone.
// There is no separate gradient function to mismatch -- the loss op IS the
// gradient. You can only test the thing you actually run.
// ============================================================================

// Rebuild the graph from scratch and return the scalar loss node.
//
// It must be a FRESH graph each call, not a cached one, for two reasons: the
// forward values baked into each closure are only valid for the weights that
// produced them, and a finite-difference probe deliberately changes a weight.
// Reusing a graph after perturbing a parameter measures nothing.
using LossBuilder = std::function<TensorPtr()>;

inline double relative_error(double analytical, double numerical, double floor = 1e-8) {
    double diff  = std::abs(analytical - numerical);
    double denom = std::max({std::abs(analytical), std::abs(numerical), floor});
    return diff / denom;
}

// ---------------------------------------------------------------------------
// The two halves being compared
// ---------------------------------------------------------------------------

// ANALYTICAL: what the engine claims. Zero every grad, build the graph, call the
// one line this whole rung exists to implement, then read the answers off the
// parameter tensors.
inline void compute_analytical_grads(const std::vector<TensorPtr>& params,
                                     const LossBuilder& build_loss) {
    // TODO 1: zero_grad() every param -- otherwise this run's gradients are
    //         added to whatever was left over, and the check fails confusingly.
    // TODO 2: TensorPtr loss = build_loss();
    // TODO 3: loss->backward();
    //         Afterwards each params[k]->grad holds dL/d(that parameter).
    (void)params; (void)build_loss;
}

// NUMERICAL: what calculus says, measured with no reference to the engine's
// internals at all -- nudge one number, see how much the loss moves.
//
//     dL/dw ≈ ( L(w + ε) − L(w − ε) ) / 2ε
//
// The CENTRAL difference (both sides), not the one-sided (L(w+ε) − L(w))/ε: its
// error is O(ε²) rather than O(ε), which is what makes 1e-5 accurate enough to
// catch real bugs without drowning in floating-point noise.
//
// This is an INDEPENDENT check precisely because it never touches ->grad, never
// calls backward(), and never looks at a closure. It only calls the forward
// pass. If the two agree to ~1e-7, the backward half is right.
inline double numerical_grad(const TensorPtr& param, std::size_t index,
                             const LossBuilder& build_loss, double epsilon) {
    // TODO 1: save the original value at param->data.row_values[index].
    // TODO 2: set it to original + epsilon, then L+ = build_loss()->data.row_values[0].
    //         (build_loss() runs a forward pass only -- no backward call here.)
    // TODO 3: set it to original - epsilon, then L- likewise.
    // TODO 4: RESTORE the original value. Skipping this leaves the model
    //         perturbed and every subsequent check wrong -- restore even on the
    //         error path.
    // TODO 5: return (L+ - L-) / (2 * epsilon).
    (void)param; (void)index; (void)build_loss; (void)epsilon;
    return 0.0;   // TODO: replace
}

// ---------------------------------------------------------------------------
// The check itself
// ---------------------------------------------------------------------------
// Runs one analytical pass, then re-derives EVERY entry of EVERY parameter
// numerically and compares. Prints a table in the same format as Rung 1's so the
// two are directly comparable.
//
// Tolerances: epsilon = 1e-5 and tol = 1e-4 are the standard compromise. Too
// large an epsilon and the finite difference stops approximating the derivative;
// too small and catastrophic cancellation in (L+ − L−) destroys the precision --
// you are subtracting two nearly equal doubles. Both failure modes look like
// "the gradient is slightly wrong", which is why the numbers are not arbitrary.
//
// If a check fails, the pattern tells you where to look:
//   * ALL entries wrong by the same factor  -> a missing/extra 1/batch scaling
//   * every entry wrong by exactly 2x       -> assignment where accumulation was
//                                              needed, or vice versa (the += bug)
//   * only the LAST layer right             -> the topological walk is visiting
//                                              nodes before their grads are complete
//   * only relu entries wrong               -> the derivative is reading z where
//                                              it should read a = f(z)
inline bool check_gradients(const std::vector<TensorPtr>& params,
                            const LossBuilder& build_loss,
                            const std::string& title,
                            double epsilon = 1e-5,
                            double tol = 1e-4) {
    // TODO 1: compute_analytical_grads(params, build_loss).
    // TODO 2: print the header (see Step1/grad_check.hpp for the exact table
    //         format: param name / analytical / numerical / rel_error / status).
    // TODO 3: for each param k, for each element index i:
    //           - analytical = params[k]->grad.row_values[i]
    //           - numerical  = numerical_grad(params[k], i, build_loss, epsilon)
    //           - rel        = relative_error(analytical, numerical)
    //           - ok         = (rel < tol);  track all_pass
    //           - print the row, naming it with params[k]->label plus the index
    //             (this is what the label field on Tensor is for).
    // TODO 4: print PASS/FAIL and return all_pass.
    (void)params; (void)build_loss; (void)title; (void)epsilon; (void)tol;
    return false;   // TODO: replace
}
