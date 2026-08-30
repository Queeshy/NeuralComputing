#pragma once
#include <vector>
#include "tensor.hpp"

// ============================================================================
// Rung 2 -- the autodiff engine, part 4: the OPTIMISER.
//
// Deliberately minimal. Rung 3 is where optimisers become the subject (Adam,
// momentum, per-parameter state, schedules); here we need exactly enough to
// close the loop and prove the engine trains, so this is plain SGD -- the same
// `w -= lr * grad` that Rung 0's single neuron did, just applied to a list.
//
// The reason it is a separate object at all is that the engine has SEPARATED
// three things Rung 1 had welded together in Layer:
//
//     computing values      -> forward ops        (nn.hpp / ops.hpp)
//     computing gradients   -> backward closures  (ops.hpp, run by Tensor::backward)
//     applying gradients    -> the optimiser      (here)
//
// Once they are separate, you can swap any one without touching the others --
// which is exactly how Rung 3 drops Adam in without editing a single layer.
//
// The training loop this enables is the PyTorch loop, line for line:
//
//     opt.zero_grad();               // clear last step's accumulation
//     auto logits = mlp.forward(x);  // build the graph
//     auto loss   = op_softmax_cross_entropy(logits, y);
//     loss->backward();              // fill every param's grad
//     opt.step();                    // apply them
// ============================================================================

struct SGD {
    // The tensors to update -- shared with the model, which is the whole reason
    // Tensor is held by shared_ptr: the optimiser writes to the SAME node the
    // model reads from. A copy here would silently train a second, discarded
    // set of weights.
    std::vector<TensorPtr> params;
    double lr;

    SGD(std::vector<TensorPtr> parameters, double learning_rate)
        : params(std::move(parameters)), lr(learning_rate) {}

    // Clear every parameter's accumulated gradient.
    //
    // Must be called ONCE PER STEP, before backward(). Backward accumulates
    // (`+=`, see ops.hpp) because a tensor may be reached by several paths;
    // the flip side is that nothing ever resets it for you. Forget this and
    // gradients from every past step keep adding up, the effective learning rate
    // grows without bound, and training diverges for no visible reason.
    void zero_grad() {
        // TODO: call zero_grad() on every parameter.
    }

    // The update itself: p.data -= lr * p.grad, elementwise, in place.
    void step() {
        // TODO: for each param, for each element index i:
        //           p->data.row_values[i] -= lr * p->grad.row_values[i];
        //
        // In place on the Matrix, NOT through the graph -- this is not a
        // differentiable operation and must not record anything. (In PyTorch
        // this is what `with torch.no_grad():` around the update is for.)
        //
        // Note also that the graph from the last forward pass is dead by now:
        // dropping the loss TensorPtr releases every intermediate node, while
        // the parameters survive because the model still holds them. That is
        // shared_ptr ownership doing exactly the job it was chosen for.
    }
};
