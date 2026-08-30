#pragma once
#include <vector>
#include <string>
#include <random>
#include <stdexcept>
#include "tensor.hpp"
#include "ops.hpp"

// ============================================================================
// Rung 2 -- the autodiff engine, part 3: the MODEL, rebuilt on the engine.
//
// This file is the CHECKPOINT. Compare it against Step1/layer.hpp side by side:
//
//   Rung 1's Layer had  forward()  +  backward()  +  update()
//   Rung 2's Linear has forward()                 +  parameters()
//
// The backward() is GONE. Not moved, not shortened -- deleted, along with every
// derivative in it: the activation derivative, the hadamard, the grad_bias
// accumulation loop, the transposes, `matmul(temp, transpose(weight))`. All of
// it. The chain rule that Layer::backward spelled out by hand is now assembled
// automatically by the closures the ops record in forward().
//
// The update() is gone too, but for a different reason: it moves to the
// Optimizer (optim.hpp), which is what parameters() exists to feed.
//
// If you write a single derivative in this file, something has gone wrong.
// The rule for the rest of the roadmap: YOU ONLY EVER WRITE FORWARD PASSES.
// ============================================================================

// Which nonlinearity a Linear applies after its affine part. Same enum as Rung 1
// (activation as data, not as a subclass), but it now selects an OP rather than
// a function-pointer pair -- there is no separate derivative table to keep in
// sync, because each op carries its own derivative in its closure. One fewer
// place for the two halves to disagree.
enum Activation {
    TANH,
    SIGMOID,
    RELU,
    LINEAR,   // identity: the output layer hands back raw logits, because
              // op_softmax_cross_entropy fuses the softmax into the loss.
};

// Apply the activation as a graph op. The whole "derivative dispatch" of Rung 1
// (activation_deriv_fn) has no counterpart here -- that is the point.
inline TensorPtr apply_activation(Activation act, const TensorPtr& z) {
    // TODO: switch on act -> op_tanh / op_sigmoid / op_relu; for LINEAR return z
    //       unchanged (the identity op would be a correct no-op node, but adding
    //       a node that only relays its gradient is pure overhead).
    //       Throw std::invalid_argument on an unknown value.
    (void)act;
    return z;   // TODO: replace
}

// ---------------------------------------------------------------------------
// Linear: one affine transform + activation.   a = f(x @ W + b)
// ---------------------------------------------------------------------------
struct Linear {
    // The parameters are now TENSORS, not Matrices, and that single change is
    // what buys everything. A Tensor carries its own grad buffer alongside its
    // data, so there is no grad_weight / grad_bias member to declare, size,
    // zero, or keep in sync -- and no cache_input / cache_output either. The
    // graph IS the cache: the closures hold shared_ptrs to whatever the backward
    // pass needs, and it is freed automatically when the graph is dropped.
    TensorPtr weight;   // (fan_in x fan_out), requires_grad
    TensorPtr bias;     // (1 x fan_out),      requires_grad
    Activation activation_type;

    // Same signature as Rung 1's Layer ctor, and deliberately the same init
    // (N(0, 1/sqrt(fan_in)) weights, zero bias) so that with an identical seed
    // this model STARTS from identical weights to the Rung 1 one -- which turns
    // "the engine reproduces hand-written backprop" into a testable claim.
    //
    // `name` prefixes the parameter labels ("W0"/"b0", "W1"/"b1", ...). Worth
    // the extra argument: the grad-check table prints one row per parameter
    // ELEMENT, so with every layer labelling itself plain "W" a failing
    // multi-layer check gives you a screen of identical `W[2,3]` rows and no way
    // to tell which layer broke.
    Linear(int fan_in, int fan_out, Activation activation, std::mt19937& rng,
           const std::string& name = "0")
        : weight(parameter(fan_in, fan_out, rng, "W" + name)),
          bias(zeros_parameter(1, fan_out, "b" + name)),
          activation_type(activation) {}

    // Forward AND, implicitly, backward: each op call below records its own
    // chain-rule closure, so by the time this returns, the machinery to
    // differentiate the whole layer has already been built as a side effect.
    TensorPtr forward(const TensorPtr& x) {
        // TODO 1: TensorPtr z = op_matmul(x, weight);
        // TODO 2: z = op_add_bias(z, bias);
        // TODO 3: return apply_activation(activation_type, z);
        //
        // Three lines. Rung 1's forward + backward was ~40. That contraction is
        // the teaching payload of this rung -- keep both open when you write it.
        (void)x;
        return nullptr;   // TODO: replace
    }

    // Hand the learnable tensors to the optimiser. `out` is appended to, so an
    // enclosing model can collect from every sub-module into one flat list.
    void parameters(std::vector<TensorPtr>& out) const {
        // TODO: push_back weight and bias.
        (void)out;
    }
};

// ---------------------------------------------------------------------------
// MLP: a stack of Linears. Compare with Step1/MLP.hpp.
// ---------------------------------------------------------------------------
struct MLP {
    std::vector<int> layer_sizes;
    std::vector<Activation> activations;
    std::vector<Linear> layers;

    //  layer_sizes: e.g. {2, 4, 2} = 2 inputs -> 4 hidden -> 2 outputs.
    //  activations: one per layer (size == layer_sizes.size() - 1); the last
    //  must be LINEAR, because the softmax lives inside the fused loss op.
    MLP(const std::vector<int>& l_sizes, const std::vector<Activation>& acts, std::mt19937& rng)
        : layer_sizes(l_sizes), activations(acts) {
        // TODO 1: throw if layer_sizes.size() < 2.
        // TODO 2: throw if activations.size() != layer_sizes.size() - 1.
        // TODO 3: throw if activations.back() != LINEAR (op_softmax_cross_entropy
        //         expects raw logits -- feeding it probabilities is a silent bug,
        //         exactly as in Rung 1).
        // TODO 4: layers.reserve(...) then emplace_back one Linear per activation,
        //         mapping layer_sizes[i] -> layer_sizes[i+1], passing
        //         std::to_string(i) as the name so params label as W0/b0, W1/b1...
        (void)rng;
    }

    // Note what is NOT here: MLP::backward. Rung 1 needed one to thread the
    // upstream gradient back through the layer list in reverse. The topological
    // sort does that now, for any graph shape -- including ones that are not a
    // straight line at all (branches, skip connections, weight sharing), which
    // the Rung 1 reverse-iterator loop could never have handled.
    TensorPtr forward(const TensorPtr& x) {
        // TODO: chain the layers -- current = layer.forward(current) -- and
        //       return the final tensor (raw logits).
        (void)x;
        return nullptr;   // TODO: replace
    }

    // Flat list of every learnable tensor, in a stable order, for the optimiser.
    std::vector<TensorPtr> parameters() const {
        std::vector<TensorPtr> out;
        // TODO: for each layer, call layer.parameters(out).
        return out;
    }
};
