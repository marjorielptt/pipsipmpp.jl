# Julia interface for the PIPS-IPM++ solver

By using this extension, you can call the [PIPS-IPM++ solver](https://gitlab.com/marjorielptt/pips-ipmpp) from your Julia code.

It exposes PIPS-IPM++ through three APIs :
- a JuMP drop-in solver (the idiomatic way)
- a StructJuMP interface (for declaring the block structure explicitely)
- a one-to-one wrapper of the [C interace](https://gitlab.com/marjorielptt/pips-ipmpp/-/tree/main/PIPS-IPM/Core/Interface/C?ref_type=heads) (callbacks files)

Both are built on the [C interace](https://gitlab.com/marjorielptt/pips-ipmpp/-/tree/main/PIPS-IPM/Core/Interface/C?ref_type=heads) of PIPS-IPM++.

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
- Request a supported linear solver license (MA57, MA27, MA30 or Panua-Pardiso) like explained in the [PIPS-IPM++ documentation](https://pips-ipmpp.gitlab.io/COMPILE.html).

### Setup

- Install the Julia interface :

```bash
cd pips-ipmpp/Core/Interface/Julia

# Install Julia dependencies
julia --project=. -e 'using Pkg; Pkg.instantiate()'

# Configure MPI.jl to use the system MPI 
julia --project=. -e '
using MPIPreferences
MPIPreferences.use_system_binary()
'
```

### Running

```bash
# Point Julia to the compiled C library
export PIPS_LIB_PATH="$(pwd)/../../build/PIPS-IPM/Core/Interface/C/libPIPSIPMCInterface.so"

# Run your file
mpirun -n <nb_processes> \
  -x PIPS_LIB_PATH \
  julia --project=. your_file.jl
```

## Usage

### A. JuMP drop-in solver 

Build an ordinary flat JuMP model with `Model(PIPSIPMpp.Optimizer)`, and declare the block of each non-root variable with the `VariableBlock` attribute (`0` = root/first stage, `k` = block `k`, which is the default).

```julia
using JuMP, MPI
import PIPSIPMpp
MPI.Init()

model = Model(PIPSIPMpp.Optimizer)

@variable(model, x[1:2] >= 0)        # root (block 0, default)
@variable(model, y[1:2] >= 0)        # block 1
set_attribute.(y, Ref(PIPSIPMpp.VariableBlock()), 1)

@constraint(model, 2x[1] == 2)             # root constraint
@constraint(model, 2x[1] + y[1] == 3)      # couples root x and block-1 y → local to block 1
@constraint(model, x[1] + y[1] <= 4)       # touches several blocks → linking constraint
@objective(model, Min, 2x[1] + 2x[2] + 2y[1] + 2y[2])

optimize!(model)

@show termination_status(model)      # OPTIMAL
@show objective_value(model)
@show value.(x)
@show value.(y)

MPI.Finalize()
```

Constraints are routed automatically: a constraint touching a single block (plus the root) is local to that block; one touching two or more blocks becomes a linking row.

**Fine control (optional).** Two constraint attributes let you reproduce a given matrix structure exactly:

- `ConstraintBlock` — pin a constraint to a specific node, e.g. a constraint on root variables only that must nonetheless belong to a block:
  ```julia
  c = @constraint(model, 2x[1] == 2)
  set_attribute(c, PIPSIPMpp.ConstraintBlock(), 2)        # force into block 2
  ```
- `ConstraintZeroPad` — add variables with a coefficient of 0 (a *structural zero*), since JuMP prunes exact-zero terms:
  ```julia
  set_attribute(c, PIPSIPMpp.ConstraintZeroPad(), [index(z[1])])
  ```

The raw PIPS solution vectors (primal, dual_eq, dual_ineq) are available via:

```julia
sol = PIPSIPMpp.raw_solution(unsafe_backend(model))
# sol.objective, sol.primal, sol.dual_eq, sol.dual_ineq, sol.status
```

### B. StructJuMP 

Build a `StructuredModel`: the root carries the first-stage variables, each child block is created with `parent=` and `id=`, and a constraint stored on the root that references child variables becomes a linking constraint.

```julia
using StructJuMP, MPI
import PIPSIPMpp
MPI.Init()

nBlocks = 2
m = StructuredModel(num_scenarios=nBlocks)

@variable(m, x[1:2] >= 0)
@constraint(m, 2x[1] == 2)
@objective(m, Min, 2x[1] + 2x[2])

for k in 1:nBlocks
    bl = StructuredModel(parent=m, id=k)
    @variable(bl, y[1:2] >= 0)
    @constraint(bl, 2x[1] + y[1] == 3)      # couples parent x and own y
    @objective(bl, Min, 2y[1] + 2y[2])
end

# Linking constraint: stored on the root, referencing child variables
# @constraint(m, x[1] + y_of_block1[1] + y_of_block2[1] <= 4)

result = PIPSIPMpp.solve_structured(m)
# result.objective, result.primal, result.dual_eq, result.dual_ineq, result.status
println("Objective: ", result.objective)

MPI.Finalize()
```

### C. Low-level C interface

For advanced users who want to feed PIPS-IPM++ their own matrices directly, `CInterface.jl` wraps the C API one-to-one (`tree_create`, `solver_create`, `solve`, `get_objective`, `get_primal`, …) and the problem is described through C-style callbacks. This is verbose and uses raw pointers; the two APIs above are built on top of it and should be preferred. See [test_julia_interface.jl](https://gitlab.com/marjorielptt/pipsipmpp.jl/-/blob/main/test/test_julia_interface.jl) for a complete callback example.

## Contribution

This package is a contribution to the
[PEREGRINE Hackathon 2026](https://pips2026@zib.de).

**Author :** Marjorie Lapointe         
**Language :** Julia          
**Last version :** June 2026