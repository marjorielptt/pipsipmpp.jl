# PIPSIPMpp.jl

Julia wrapper for the [PIPS-IPM++](https://gitlab.com/marjorielptt/pips-ipmpp)
parallel interior-point solver, via the C API defined in `PIPSIPMCInterface.h`.

## Installation

```julia
using Pkg
Pkg.add(url="https://gitlab.com/marjorielptt/PIPSIPMpp.jl")
```

## Requirements

- PIPS-IPM++ compiled with the C interface (`libPIPSIPMCInterface.so`)
- MPI installed (OpenMPI or MPICH)
- Set `ENV["PIPS_LIB_PATH"]` to point to `libPIPSIPMCInterface.so`

## Usage

### Callback-based API (direct, high-performance)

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

### File-based API (MPS + DEC)

```julia
using PIPSIPMpp

obj, primal, dual_eq, dual_ineq = PIPSIPMpp.solve_from_files(
    "model.mps", "model.dec";
    blocks = 32
)
println("Objective: $obj")
```

### JuMP / MOI interface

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

## Architecture

```
PIPSIPMpp.jl
├── src/
│   ├── PIPSIPMpp.jl       ← package entry point, re-exports everything
│   ├── CInterface.jl      ← low-level ccall wrappers around PIPSIPMCInterface.h
│   ├── Callbacks.jl       ← Julia types and helpers for building C callbacks
│   ├── MOIWrapper.jl      ← MathOptInterface / JuMP Optimizer
│   └── FileInterface.jl   ← solve_from_files() high-level helper
└── test/
    ├── runtests.jl
    └── test_julia_interface.jl  ← Julia mirror of callbackExample.cpp
```

## Relationship to pipstools

This wrapper uses the **callback-based API** — the user provides the block
structure directly in memory. This is different from the pipstools pipeline
which detects block structure automatically from MPS files.

The callback approach is more performant (no automatic annotation needed)
and is the recommended path for modelling frameworks that already know their
block structure (e.g. time steps in energy system models).

# test_julia_interface.jl
 
Julia mirror of `callbackExample.cpp` using the PIPSIPMpp.jl wrapper.
Defines the same bordered block-diagonal LP and expects objective = 14.0.
 
## Prerequisites
 
- PIPS-IPM++ compiled with the C interface (`libPIPSIPMCInterface.so`)
- Julia 1.8+ installed (`curl -fsSL https://install.julialang.org | sh`)
- MPI installed (OpenMPI or MPICH)
- Panua license at `$HOME/panua.lic`
## Setup
 
```bash
cd wrappers/julia
 
# Install Julia dependencies
julia --project=. -e 'using Pkg; Pkg.instantiate()'
 
# Configure MPI.jl to use the system MPI
julia --project=. -e '
using MPIPreferences
MPIPreferences.use_system_binary()
'
```
 
## Run
 
```bash
export PIPS_LIB_PATH="/path/to/build/PIPS-IPM/Core/Interface/C/libPIPSIPMCInterface.so"
 
mpirun -n 1 julia --project=. test/test_julia_interface.jl
```


## Contributing

This package is a contribution to the
[PEREGRINE Hackathon 2026](https://pips2026@zib.de).
The C API it wraps lives at
`PIPS-IPM/Core/Interface/C/PIPSIPMCInterface.h`
in the [PIPS-IPM++ repository](https://gitlab.com/marjorielptt/pips-ipmpp).