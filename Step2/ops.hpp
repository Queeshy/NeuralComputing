#pragma once
#include <memory>
#include <stdexcept>
#include <cmath>
#include "matrix.hpp"
#include "math.hpp"
#include "tensor.hpp"

// ============================================================================
// Rung 2 -- the autodiff engine, part 2: the OPERATIONS.
//
// READ THIS FIRST, it is the whole shape of the file:
//
//   The FORWARD half of every op below is already solved. It is a call into the
//   Rung 1 kernels in matrix.hpp / math.hpp -- matmul, element_wise_add_,
//   hadamard_, apply_, softmax. Nothing new.
//
//   The NEW thing -- all of Rung 2 -- is the BACKWARD CLOSURE each op attaches
//   to its output. That is where every TODO in this file lives.
//
// Each op follows the identical five-step shape, so once you have written one
// the rest are variations:
//
//   1. validate shapes (fail loudly here, not with silent wrong numbers)
//   2. compute the forward result as a Matrix, using the Rung 1 kernels
//   3. wrap it in a new Tensor
//   4. record the parents (the graph edge)
//   5. attach out->backward_fn: a closure that reads out->grad and ACCUMULATES
//      the local chain-rule contribution into each parent's grad
//
// The local rule in step 5 is the only calculus you will ever write again. Once
// every op has one, an MLP, an LSTM and a transformer all differentiate
// themselves for free, because they are just compositions of these ops.
// ============================================================================

// ---------------------------------------------------------------------------
// The one invariant that makes the whole engine correct
// ---------------------------------------------------------------------------
// dst += src, elementwise, same shape.
//
// Every backward closure funnels through this, and it must be `+=`, never `=`.
// Why: a tensor can feed MORE THAN ONE consumer. Think of a weight matrix used
// on two timesteps of an RNN, or an activation feeding both a residual branch
// and the main path. Each consumer computes a gradient contribution for it, and
// the true dL/dx is their SUM (the multivariable chain rule: sum over every path
// from x to L). Assigning instead of adding keeps only the last path visited --
// a bug that never crashes, never NaNs, and just makes the model learn slightly
// wrong. It is the classic autodiff bug; this one-line function is where it is
// either present or absent.
//
// NOTE: matrix.hpp's element_wise_add_ broadcasts a 1-ROW bias across rows; it
// is not a same-shape add. This is the same-shape one.
inline void accumulate_grad(Matrix& dst, const Matrix& src) {
    // TODO 1: throw std::invalid_argument if the shapes differ.
    // TODO 2: for every index i: dst.row_values[i] += src.row_values[i].
    (void)dst; (void)src;   // TODO: remove once implemented
}

// Small convenience: build the output node and wire its parents. Pure
// bookkeeping -- the interesting part is always the closure the caller attaches
// afterwards.
inline TensorPtr make_result(Matrix data, std::vector<TensorPtr> parents, std::string label) {
    // An op's output needs a gradient if ANY of its inputs did -- that is how
    // requires_grad propagates forward through the graph.
    bool needs_grad = false;
    for (const auto& p : parents) needs_grad = needs_grad || p->requires_grad;

    TensorPtr out = make_tensor(std::move(data), needs_grad, std::move(label));
    out->parents = std::move(parents);
    return out;
}

// ---------------------------------------------------------------------------
// 1. matmul:  OUT = A @ B          (m x n) @ (n x p) -> (m x p)
// ---------------------------------------------------------------------------
// Local rule (the two you derived by hand in Rung 1's Layer::backward, now
// stated once and reused everywhere):
//
//     dL/dA = dL/dOUT @ B^T          (m x p) @ (p x n) -> (m x n)   ✓ shape of A
//     dL/dB = A^T @ dL/dOUT          (n x m) @ (m x p) -> (n x p)   ✓ shape of B
//
// Shape-checking the transposes is the fastest way to remember which side each
// factor goes on: there is only one arrangement that produces the right shape.
inline TensorPtr op_matmul(const TensorPtr& a, const TensorPtr& b) {
    // TODO 1: validate a->columns() == b->rows(), else throw std::invalid_argument.
    // TODO 2: forward -- Matrix out_data = matmul(a->data, b->data);
    // TODO 3: TensorPtr out = make_result(std::move(out_data), {a, b}, "matmul");
    // TODO 4: attach the closure. Capture `a` and `b` BY VALUE (shared_ptr --
    //         they must outlive the forward pass) and the output as a raw
    //         pointer `Tensor* o = out.get()` (capturing `out` itself would make
    //         the node own itself: a leak).
    //
    //         out->backward_fn = [a, b, o]() {
    //             accumulate_grad(a->grad, matmul(o->grad, transpose(b->data)));
    //             accumulate_grad(b->grad, matmul(transpose(a->data), o->grad));
    //         };
    //
    //         (Optimisation to note for later: this allocates two fresh matrices
    //         and two transposes on EVERY backward call. Real engines write into
    //         preallocated buffers -- matrix.hpp already has the out-buffer
    //         matmul overload for exactly this.)
    // TODO 5: return out;
    (void)a; (void)b;
    return nullptr;   // TODO: replace
}

// ---------------------------------------------------------------------------
// 2. add_bias:  OUT = Z + b        Z is (batch x k), b is (1 x k), BROADCAST
// ---------------------------------------------------------------------------
// Broadcasting is the first place autodiff stops being "just transpose things".
// The forward copies one bias row to every one of the `batch` rows, so b
// influences the loss through `batch` separate paths -- and by the sum-over-
// paths rule the gradient must SUM back over exactly those paths:
//
//     dL/dZ = dL/dOUT                        (identity: Z contributes 1:1)
//     dL/db = column-wise sum of dL/dOUT     (1 x k) -- collapse the batch dim
//
// This is literally the grad_bias accumulation loop from Rung 1's
// Layer::backward. Same maths, now owned by the op instead of by the layer.
//
// General rule worth internalising: BROADCAST IN THE FORWARD == SUM IN THE
// BACKWARD, over whichever dimension was broadcast.
inline TensorPtr op_add_bias(const TensorPtr& z, const TensorPtr& b) {
    // TODO 1: validate b->rows() == 1 and b->columns() == z->columns().
    // TODO 2: forward -- element_wise_add(z->data, b->data)  (the PURE form:
    //         z->data is a cached graph value and must not be mutated).
    // TODO 3: make_result(..., {z, b}, "add_bias").
    // TODO 4: closure:
    //           - accumulate_grad(z->grad, o->grad)                 // identity
    //           - build a (1 x k) Matrix by summing o->grad down each column,
    //             then accumulate_grad(b->grad, that).
    // TODO 5: return out;
    (void)z; (void)b;
    return nullptr;   // TODO: replace
}

// ---------------------------------------------------------------------------
// 3. add:  OUT = A + B             same shape, no broadcasting
// ---------------------------------------------------------------------------
// The easiest local rule in the engine, and the one that makes residual
// connections (Rung 9) free: addition just FORWARDS the gradient unchanged to
// both inputs. dL/dA = dL/dOUT, dL/dB = dL/dOUT.
//
// That is also the intuition for why residual connections fix deep nets: an
// addition is a gradient highway that neither shrinks nor grows what flows
// through it.
inline TensorPtr op_add(const TensorPtr& a, const TensorPtr& b) {
    // TODO 1: validate identical shapes.
    // TODO 2: forward -- elementwise sum into a fresh Matrix.
    // TODO 3: make_result(..., {a, b}, "add").
    // TODO 4: closure -- accumulate o->grad into BOTH a->grad and b->grad.
    //         (Note what happens when a and b are the SAME tensor, i.e. x + x:
    //          accumulation makes its grad correctly 2 * o->grad. Assignment
    //          would have given 1. This is the += invariant paying off.)
    // TODO 5: return out;
    (void)a; (void)b;
    return nullptr;   // TODO: replace
}

// ---------------------------------------------------------------------------
// 4. hadamard:  OUT = A ⊙ B        elementwise product, same shape
// ---------------------------------------------------------------------------
// Local rule -- each side is scaled by the OTHER side's forward value:
//     dL/dA = dL/dOUT ⊙ B
//     dL/dB = dL/dOUT ⊙ A
//
// Not needed for the MLP, but it is the operation LSTM gating is built from
// (Rung 6: c_t = f ⊙ c_{t-1} + i ⊙ g). Writing it now means the LSTM cell
// differentiates itself later for free.
inline TensorPtr op_hadamard(const TensorPtr& a, const TensorPtr& b) {
    // TODO 1: validate identical shapes.
    // TODO 2: forward -- hadamard(a->data, b->data)  (PURE form).
    // TODO 3: make_result(..., {a, b}, "hadamard").
    // TODO 4: closure -- accumulate hadamard(o->grad, b->data) into a->grad,
    //         and hadamard(o->grad, a->data) into b->grad. Note this needs the
    //         forward INPUTS retained, which the captured shared_ptrs guarantee.
    // TODO 5: return out;
    (void)a; (void)b;
    return nullptr;   // TODO: replace
}

// ---------------------------------------------------------------------------
// 5. Activations: OUT = f(Z), elementwise
// ---------------------------------------------------------------------------
// Local rule for any elementwise f:
//     dL/dZ = dL/dOUT ⊙ f'(z)
//
// And exactly as in Rung 1's math.hpp, each f' is expressed in terms of the
// OUTPUT a = f(z), not the input z -- so backward recomputes no exp and no tanh,
// it just reads the value the forward already produced:
//
//     tanh:     f'(a) = 1 - a^2
//     sigmoid:  f'(a) = a(1 - a)
//     relu:     f'(a) = (a > 0) ? 1 : 0
//
// The output tensor is captured by the closure anyway (it needs o->grad), so `a`
// is already in hand -- this is free. Passing z here instead of a is the same
// silent gradient bug it was in Rung 1.

inline TensorPtr op_tanh(const TensorPtr& z) {
    // TODO 1: forward -- apply(z->data, tanh_act)  (PURE: do not mutate z->data).
    // TODO 2: make_result(..., {z}, "tanh").
    // TODO 3: closure -- for each element i:
    //           z->grad[i] += o->grad[i] * tanh_deriv(o->data[i])
    //         i.e. build apply(o->data, tanh_deriv), hadamard_ it with o->grad,
    //         and accumulate_grad the result into z->grad.
    // TODO 4: return out;
    (void)z;
    return nullptr;   // TODO: replace
}

inline TensorPtr op_sigmoid(const TensorPtr& z) {
    // TODO: same shape as op_tanh, with sigmoid / sigmoid_deriv.
    (void)z;
    return nullptr;   // TODO: replace
}

inline TensorPtr op_relu(const TensorPtr& z) {
    // TODO: same shape as op_tanh, with relu / relu_deriv.
    //       relu_deriv is a 0/1 mask -- this is the op that literally switches
    //       gradient flow off for dead units. Worth printing the mask once.
    (void)z;
    return nullptr;   // TODO: replace
}

// ---------------------------------------------------------------------------
// 6. Losses -- the ops that REDUCE to a scalar
// ---------------------------------------------------------------------------
// Every op above is shape-preserving-ish; these are different in kind, and the
// difference is what makes `loss.backward()` work at all.
//
// backward() seeds a single number, dL/dL = 1.0, which means the graph MUST
// terminate in a 1x1 tensor. A loss is a reduction: it takes a (batch x classes)
// prediction and collapses it to one number. Its backward is therefore an
// EXPANSION -- it takes that scalar 1.0 and fans it back out to a full
// (batch x classes) gradient matrix. Every other op then just relays.
//
// Because the seed is a scalar, each loss closure multiplies its local
// derivative by o->grad.row_values[0] (which is 1.0 at the root, but need not be
// -- scaling a loss, or summing two losses, works correctly precisely because
// you propagate that factor rather than assuming it is 1).

// Fused softmax + cross-entropy on RAW LOGITS. Returns a 1x1 tensor.
//
// Fused for the same two reasons as in Rung 1:
//   * numerical stability -- softmax's max-shift trick lives inside, and
//     log(softmax(z)) is computed without ever forming a tiny probability;
//   * the gradient collapses. Separately, dL/dp then dp/dz is a full Jacobian
//     per row. Fused, the algebra cancels into the famous one-liner:
//
//         dL/dlogits = (softmax(logits) - truth) / batch
//
// That cancellation is exactly the "why frameworks fuse operations" story in
// the roadmap: fusion is not only about memory traffic, it is about a cheaper,
// better-conditioned derivative.
//
// `truth` is one-hot (batch x classes) and is a constant, not a graph node --
// hence a plain Matrix, and hence only ONE parent.
inline TensorPtr op_softmax_cross_entropy(const TensorPtr& logits, const Matrix& truth) {
    // TODO 1: validate logits->rows() == truth.rows and columns match.
    // TODO 2: forward -- Matrix probs = logits->data; softmax(probs);
    //                    double loss = cross_entropy_loss(probs, truth);
    //         Keep `probs`: the backward needs it, and recomputing softmax in
    //         the backward pass would be pure waste.
    // TODO 3: wrap the scalar -- Matrix(1, 1, std::vector<double>{loss}) --
    //         via make_result(..., {logits}, "softmax_ce").
    // TODO 4: closure, capturing `probs` BY VALUE (it must survive the forward):
    //           Matrix g = element_wise_subtract(probs, truth);   // p - y
    //           scale_(g, o->grad.row_values[0] / batch);         // seed / N
    //           accumulate_grad(logits->grad, g);
    // TODO 5: return out;
    (void)logits; (void)truth;
    return nullptr;   // TODO: replace
}

// Mean squared error against a constant target. Returns a 1x1 tensor.
//
// Kept because it is the honest second test case: unlike softmax+CE it does NOT
// fuse away an activation, so pairing it with a tanh op exercises the
// activation-derivative path that the LINEAR + softmax+CE path never touches.
// Same reasoning as Rung 1's grad_check having two cases.
//
//     L = sum((pred - y)^2) / batch     ->     dL/dpred = 2(pred - y) / batch
inline TensorPtr op_mse(const TensorPtr& pred, const Matrix& truth) {
    // TODO 1: validate shapes match.
    // TODO 2: forward -- mse_loss(pred->data, truth), wrapped as a 1x1 Matrix.
    // TODO 3: make_result(..., {pred}, "mse").
    // TODO 4: closure -- mse_loss_grad(pred->data, truth), scaled by
    //         o->grad.row_values[0], accumulated into pred->grad.
    // TODO 5: return out;
    (void)pred; (void)truth;
    return nullptr;   // TODO: replace
}

// ---------------------------------------------------------------------------
// 7. Generic reductions -- not needed for the MLP, but they complete the story
// ---------------------------------------------------------------------------
// A reduction's backward is a BROADCAST, the exact mirror of add_bias (where a
// broadcast's backward was a sum). Once you have these you can write a loss as
// ordinary ops and let the engine differentiate it, instead of hand-fusing one.

// OUT = sum(all elements of A), as 1x1.
//   dL/dA = dL/dOUT broadcast to every element (each contributes with weight 1).
inline TensorPtr op_sum(const TensorPtr& a) {
    // TODO 1: forward -- accumulate every element of a->data into one double.
    // TODO 2: make_result(Matrix(1,1,{total}), {a}, "sum").
    // TODO 3: closure -- add o->grad.row_values[0] to EVERY element of a->grad.
    // TODO 4: return out;
    (void)a;
    return nullptr;   // TODO: replace
}

// OUT = mean(all elements of A), as 1x1.
//   dL/dA = dL/dOUT / count, broadcast -- the 1/N you have been writing by hand
//   in every loss now falls out of the graph automatically.
inline TensorPtr op_mean(const TensorPtr& a) {
    // TODO: as op_sum, but divide the forward by the element count and scale the
    //       backward contribution by 1.0 / count.
    (void)a;
    return nullptr;   // TODO: replace
}
