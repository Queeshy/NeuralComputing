#pragma once
#include <memory>
#include <functional>
#include <vector>
#include <string>
#include <unordered_set>
#include <random>
#include "matrix.hpp"

// ============================================================================
// Rung 2 -- the autodiff engine, part 1: the NODE.
//
// In Rung 1 a Layer knew how to differentiate itself: Layer::backward() was a
// hand-derived formula for that specific layer. Every new layer type meant new
// calculus on paper. That does not scale -- an LSTM cell has ~10 operations and
// you would derive all of them by hand.
//
// The fix is to stop attaching gradients to LAYERS and attach them to
// OPERATIONS. Every op (matmul, add, tanh, ...) knows one small local rule:
// "given dL/d(my output), here is dL/d(each of my inputs)". If every op records
// that rule as it runs, the chain rule can be applied mechanically afterwards by
// walking the recorded operations in reverse. That recording is the "tape", or
// computation graph, and this file defines the node that graph is made of.
//
//   forward pass  -> ops run on Matrix data AND record how to undo themselves
//   loss.backward() -> walk the recording in reverse, applying each local rule
//
// The whole engine is three ideas:
//   1. a Tensor = data + grad + parents + a "how to backprop through me" closure
//   2. a topological sort, so a node is only visited once ALL its consumers have
//      contributed their share of its gradient
//   3. gradient ACCUMULATION (+=), so a tensor used twice collects both shares
// ============================================================================

struct Tensor;

// Ownership model: nodes are shared. A single weight Tensor is referenced by the
// model that owns it, by the optimiser that updates it, and by every graph node
// that consumed it this step -- so no one owner can be responsible for its
// lifetime. shared_ptr is exactly that: the node dies when the last of those
// goes away. Every op below takes and returns TensorPtr, uniformly.
using TensorPtr = std::shared_ptr<Tensor>;

struct Tensor {
    // The forward value. Same flat Matrix as Rung 1 -- the engine changes how
    // gradients are COMPUTED, not how numbers are stored.
    Matrix data;

    // dL/d(this), same shape as data. Filled during the backward pass, read by
    // the optimiser. Starts at zero: gradients are ACCUMULATED into it.
    Matrix grad;

    // The tensors this one was computed FROM (its inputs). These are the edges
    // of the graph, walked in reverse by backward(). A leaf (an input batch, a
    // weight matrix) has no parents -- nothing produced it.
    std::vector<TensorPtr> parents;

    // "How to backprop through the op that produced me."
    //
    // Set by whichever op in ops.hpp created this tensor. When called, it reads
    // THIS tensor's already-filled `grad` (dL/d(my output)) and ADDS the
    // resulting contribution into each parent's `grad`. It captures whatever it
    // needs from the forward pass (the parent pointers, cached values) in its
    // closure -- which is precisely the "cache_input / cache_output" trick from
    // Rung 1's Layer, except now it is per-operation and automatic.
    //
    // Empty for a leaf: nothing produced it, so there is nothing to undo.
    //
    // LIFETIME WARNING: this closure lives INSIDE the tensor it belongs to, so
    // it must capture its parents (shared_ptr, keeps the graph alive) but its
    // OWN tensor only as a raw `this` pointer. Capturing shared_from_this() here
    // makes the node own itself -- a reference cycle that never frees.
    std::function<void()> backward_fn;

    // Does anything downstream need dL/d(this)? Parameters: yes. The input batch:
    // no -- you never update your data. Purely an optimisation (and a useful bit
    // of teaching vocabulary); the engine is correct if this is always true.
    bool requires_grad = false;

    // Human-readable name ("W0", "logits", "loss"). Debugging autodiff means
    // staring at graphs, and an unlabelled graph is unreadable.
    std::string label;

    // A leaf node: wraps a Matrix that no operation produced. grad is allocated
    // to the same shape and zeroed, so ops can always `+=` into it blindly.
    Tensor(Matrix d, bool needs_grad = false, std::string name = "")
        : data(std::move(d)),
          grad(data.rows, data.columns),
          requires_grad(needs_grad),
          label(std::move(name)) {}

    // --- shape helpers, so ops can validate and read as maths ---------------
    int rows()    const { return data.rows; }
    int columns() const { return data.columns; }
    bool is_leaf() const { return !backward_fn; }

    // Reset dL/d(this) to zero.
    //
    // MANDATORY between training steps, and the reason is the single most
    // important invariant in this engine: backward ACCUMULATES with += rather
    // than assigning with =. If you forget to zero, step 2's gradients are
    // step 1's plus step 2's, and the model quietly trains on stale gradients.
    // (This is exactly why PyTorch makes you write optimizer.zero_grad().)
    void zero_grad() {
        // TODO: fill this tensor's `grad` with 0.0.
        //       Do NOT reallocate -- the shape never changes, and reallocating
        //       every step is precisely the per-op allocation the roadmap's
        //       "reuse buffers" optimisation is about.
    }

    // The one-liner the whole rung exists to expand: loss.backward().
    //
    // Called on the SCALAR loss node (1x1). Three steps:
    //
    //   1. Topologically sort the graph reachable from here (see build_topo).
    //   2. Seed this node's grad with 1.0 -- dL/dL = 1. Every other gradient in
    //      the graph is derived from that single number by the chain rule.
    //   3. Walk the sorted order in REVERSE, calling each node's backward_fn.
    //      Reverse-topological order guarantees a node's own grad is complete
    //      (every consumer has already added its share) before that node passes
    //      anything on to its parents. Visiting in the wrong order silently
    //      propagates half-finished gradients -- no crash, just wrong numbers.
    //
    // NOTE: this does NOT zero gradients first. Accumulation is the default
    // (it is what makes gradient accumulation over micro-batches work); zeroing
    // is the caller's job, via the optimiser.
    void backward() {
        // TODO 1: guard -- backward() is only meaningful on a scalar loss.
        //         Throw std::invalid_argument if data.rows != 1 || data.columns != 1.
        // TODO 2: build the topological order (call build_topo on `this`).
        // TODO 3: seed grad.row_values[0] = 1.0.
        // TODO 4: iterate the order in reverse; for each node, if it has a
        //         backward_fn, call it.
    }
};

// ---------------------------------------------------------------------------
// Topological sort
// ---------------------------------------------------------------------------
// Produces an order in which every node appears AFTER all of its parents. Walk
// it forwards and you replay the forward pass; walk it backwards and every node
// is visited only once all of its consumers already have been -- which is the
// precondition for its grad being complete.
//
// Implemented as a post-order DFS: recurse into all parents first, then push
// yourself. `visited` makes each node appear exactly once even when it feeds
// several consumers (a shared weight, a residual connection).
//
// Raw Tensor* in the output on purpose: the walk is transient and the graph is
// already kept alive by the shared_ptr edges, so there is no reason to touch a
// reference count per node.
inline void build_topo(Tensor* node,
                       std::vector<Tensor*>& order,
                       std::unordered_set<Tensor*>& visited) {
    // TODO 1: if node is null or already in `visited`, return.
    // TODO 2: mark node as visited.
    // TODO 3: for each parent p in node->parents, recurse: build_topo(p.get(), ...).
    // TODO 4: AFTER the loop (post-order -- this is what makes it topological),
    //         push_back(node).
    //
    // Worth knowing, not worth fixing yet: this recurses once per node, so a
    // very deep graph (an RNN unrolled over a long sequence, Rung 5) can blow
    // the C++ stack. Real engines use an explicit stack. Note it and move on.
    (void)node; (void)order; (void)visited;   // TODO: remove once implemented
}

// Convenience wrapper: the whole sort in one call.
inline std::vector<Tensor*> topological_order(Tensor* root) {
    std::vector<Tensor*> order;
    std::unordered_set<Tensor*> visited;
    build_topo(root, order, visited);
    return order;
}

// ---------------------------------------------------------------------------
// Factories -- the only sanctioned way to make a node, so nothing is ever
// stack-allocated into a graph that outlives it.
// ---------------------------------------------------------------------------

// A generic leaf around an existing Matrix.
inline TensorPtr make_tensor(Matrix data, bool requires_grad = false, std::string label = "") {
    return std::make_shared<Tensor>(std::move(data), requires_grad, std::move(label));
}

// Data going IN: no gradient needed (you never update the training set).
inline TensorPtr input_tensor(Matrix data, std::string label = "x") {
    return make_tensor(std::move(data), /*requires_grad=*/false, std::move(label));
}

// A learnable parameter: requires_grad = true, and this is what the optimiser
// collects. Reuses Matrix's rng ctor, so weight init matches Rung 1 exactly --
// the SAME seed should give the SAME initial weights, which makes "Rung 1 and
// Rung 2 agree" a checkable claim rather than a vibe.
inline TensorPtr parameter(int rows, int cols, std::mt19937& rng, std::string label = "W") {
    return make_tensor(Matrix(rows, cols, rng), /*requires_grad=*/true, std::move(label));
}

// A zero-initialised parameter -- for biases, which start at 0 (see Rung 1's Layer).
inline TensorPtr zeros_parameter(int rows, int cols, std::string label = "b") {
    return make_tensor(Matrix(rows, cols), /*requires_grad=*/true, std::move(label));
}
