# Builds the `nn` Rung-2 (autodiff engine) training binary that the webserver's
# backend/services/runner.py executes.
#
# The binary is deliberately NOT committed (see .gitignore) -- it is platform
# specific, so a macOS build will not run in a Linux container. Build it on the
# machine that runs the worker:
#
#     make            # build ./nn
#     make check      # build, then run the numerical gradient check (the Rung-2
#                     # checkpoint: exits 0 only if the engine's gradients match
#                     # finite differences)
#     make clean
#
# C++17 is required (std::max initializer-list overload in grad_check.hpp, etc).
#
# MNIST lives in Step1/data and is not duplicated here -- point at it:
#     ./nn --dataset mnist --data-dir ../Step1/data

CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra

HEADERS := matrix.hpp math.hpp tensor.hpp ops.hpp nn.hpp optim.hpp grad_check.hpp

nn: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

check: nn
	./nn --dataset xor --grad-check

clean:
	rm -f nn

.PHONY: check clean
