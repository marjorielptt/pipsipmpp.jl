# Julia interface for the PIPS-IPM++ solver

By using this extension, you will be able to call the solver [PIPS-IPM++](https://gitlab.com/marjorielptt/pips-ipmpp) from your Julia code.

This wrapper is based on the [C interace](https://gitlab.com/marjorielptt/pips-ipmpp/-/tree/main/PIPS-IPM/Core/Interface/C?ref_type=heads) of PIPS-IPM++.

## Installation

### Requirements

- Compile PIPS-IPM++ with the C interface :
```bash
# Clone the repository
git clone https://gitlab.com/marjorielptt/pips-ipmpp.git
cd pips-ipmpp

# Create and enter the build directory
mkdir build
cd build

# Configure
cmake .. -DCMAKE_BUILD_TYPE=Release

# Compile the C interface shared library
make PIPSIPMCInterface
```

- Install MPI (OpenMPI or MPICH)
- Install Julia : `curl -fsSL https://install.julialang.org | sh`
- Request a MA57, MA27, MA30 or Panua-Pardiso license like explained in the [PIPS-IPM++ documentation](https://pips-ipmpp.gitlab.io/COMPILE.html).

### Setup

- Install the Julia interface :

```bash
cd pips-ipmpp/wrappers/julia

# Install Julia dependencies
julia --project=. -e 'using Pkg; Pkg.instantiate()'

# Configure MPI.jl to use the system MPI 
julia --project=. -e '
using MPIPreferences
MPIPreferences.use_system_binary()
'
```

- Set the library path and run your file :

```bash
# Point Julia to the compiled C library
export PIPS_LIB_PATH="$(pwd)/../../build/PIPS-IPM/Core/Interface/C/libPIPSIPMCInterface.so"

# Run your file
mpirun -n nb_processes \
  -x PIPS_LIB_PATH \
  julia --project=. your_file.jl
```
With n the amount of processes you want to solve the model on.

### Usage

#### Callback-based API (direct, high-performance)

```julia
using MPI, PIPSIPMpp

MPI.Init()

# Define your callbacks
cb_n = @cfunction(...) # number of variables per block
# ... other callbacks ...

root_cb  = PIPSIPMpp.build_callbacks(cb_n, cb_my, ...)
block_cb = root_cb

tree   = PIPSIPMpp.tree_create(10, root_cb, block_cb)
solver = PIPSIPMpp.solver_create(tree)

PIPSIPMpp.set_option("PRESOLVE", false)
PIPSIPMpp.set_option("SCALER",   "geometricmean")

PIPSIPMpp.solve(solver)

obj    = PIPSIPMpp.get_objective(solver)
primal = PIPSIPMpp.get_primal(solver)
println("Objective: $obj")

PIPSIPMpp.solver_destroy(solver)
PIPSIPMpp.tree_destroy(tree)

MPI.Finalize()
```

#### JuMP / MOI interface

```julia
using JuMP
import PIPSIPMpp

model = Model(PIPSIPMpp.Optimizer)
set_attribute(model, "blocks", 32)
set_attribute(model, "cpus",   4)

@variable(model, x[1:2] >= 0)
@objective(model, Min, 2x[1] + 2x[2])
@constraint(model, 2x[1] + 7x[2] == 2)

optimize!(model)
is_solved_and_feasible(model) && println("Objective: ", objective_value(model))
```
 
#### A callbacks file example : test_julia_interface.jl
 
[test_julia_interface.jl](https://gitlab.com/marjorielptt/pipsipmpp.jl/-/blob/main/test/test_julia_interface.jl?ref_type=heads) is a Julia mirror of [callbackExample.cpp](https://gitlab.com/marjorielptt/pips-ipmpp/-/blob/main/PIPS-IPM/Drivers/CallbackExample/callbackExample.cpp?ref_type=heads) using the Julia interface of PIPS-IPM++.

It defines the same bordered block-diagonal LP and expects **objective = 14**.
 
```bash
export PIPS_LIB_PATH="/path/to/build/PIPS-IPM/Core/Interface/C/libPIPSIPMCInterface.so"
 
mpirun -n 2 julia --project=. test/test_julia_interface.jl
```

## Contribution

This package is a contribution to the
[PEREGRINE Hackathon 2026](https://pips2026@zib.de).

**Author :** Marjorie Lapointe
**Language :** Julia 
**Last version :** June 2026