"""
    test_moi_interface.jl

Drop-in JuMP workflow (PEREGRINE Hackathon slide 22) via PIPSIPMpp.Optimizer.

Same bordered block-diagonal LP as callbackExample.cpp / test_structjump.jl,
but written as a FLAT JuMP model whose block structure is declared through the
`PIPSIPMpp.VariableBlock` attribute. Expected objective = 14.0.

Run:
    mpirun -n 2 julia --project=. test/test_moi_interface.jl
    julia --project=. test/test_moi_interface.jl          # single process
"""

using MPI
MPI.Init()

using JuMP
import PIPSIPMpp
using Printf

rank = MPI.Comm_rank(MPI.COMM_WORLD)

# ── Flat JuMP model ───────────────────────────────────────────────────────────
model = Model(PIPSIPMpp.Optimizer)

@variable(model, x[1:2] >= 0)        # root (first stage) — block 0 (default)
@variable(model, y[1:2] >= 0)        # block 1
@variable(model, z[1:4] >= 0)        # block 2

# Declare the block of each non-root variable.
set_attribute.(y, Ref(PIPSIPMpp.VariableBlock()), 1)
set_attribute.(z, Ref(PIPSIPMpp.VariableBlock()), 2)

# Root constraints (only root variables)
@constraint(model, 2x[1] == 2.0)
@constraint(model, 7x[2] == 7.0)
@constraint(model, 2x[1] <= 5.0)

# Block 1 constraints (root + block-1 variables → local to block 1)
@constraint(model, 2x[1] + y[1] == 3.0)
@constraint(model, 5x[2] + 2y[2] == 7.0)
@constraint(model, 2x[1] + 3y[1] <= 5.0)

# Block 2 constraints (matEqStage1/2 id=2, matIneqStage1/2 id=2, vecEqRhs id=2 = [2,7])
# Block-2 row 0 is `2x0 + 0*z0 = 2` in callbackExample.cpp: it is pinned to block 2
# (ConstraintBlock) and carries the structural zero on z[1] (ConstraintZeroPad), since
# JuMP prunes 0-coefficient terms. Both are needed to reproduce the reference dual of
# this redundant equality bit-for-bit.
@constraint(model, b2_eq1, 2x[1] == 2.0)
set_attribute(b2_eq1, PIPSIPMpp.ConstraintBlock(), 2)
set_attribute(b2_eq1, PIPSIPMpp.ConstraintZeroPad(), [index(z[1])])
@constraint(model, 4x[2] + 3z[2] == 7.0)
@constraint(model, 2x[1] + 3z[1] <= 5.0)

# Linking constraints (touch ≥2 blocks → routed to Bl/Dl automatically)
@constraint(model, x[1] + x[2] + y[1] + y[2] + z[2] + z[4] == 6.0)
@constraint(model, x[1]        + y[1]        + z[3] + z[4] == 4.0)
@constraint(model, x[1] + y[1] + z[1] <= 4.0)

@objective(model, Min, 2x[1] + 2x[2] + 2y[1] + 2y[2] + sum(2z[i] for i in 1:4))

# ── Solve via the standard JuMP entry point ───────────────────────────────────
rank == 0 && println("Solving via Model(PIPSIPMpp.Optimizer) / optimize!(model)...")
optimize!(model)

# ── Results ───────────────────────────────────────────────────────────────────
if rank == 0
    # Raw PIPS-IPM++ vectors behind the optimizer (same layout as the other tests).
    sol = PIPSIPMpp.raw_solution(unsafe_backend(model))

    @printf "solving finished ... objective value: %g\n" objective_value(model)
    @printf "termination: %s\n" termination_status(model)

    println("\n--- Primal Solution (variables) ---")
    for (i, v) in enumerate(sol.primal)
        @printf " x%-10d %20g\n" (i-1) v
    end

    println("\n--- Dual Solution (equality) ---")
    for (i, v) in enumerate(sol.dual_eq)
        @printf " e%-10d %20g\n" (i-1) v
    end

    println("\n--- Dual Solution (inequality) ---")
    for (i, v) in enumerate(sol.dual_ineq)
        @printf " i%-10d %20g\n" (i-1) v
    end

    # JuMP-idiomatic per-variable values (the drop-in workflow).
    println("\n--- JuMP variable values ---")
    println(" x = ", value.(x))
    println(" y = ", value.(y))
    println(" z = ", value.(z))

    ok = true

    if termination_status(model) != MOI.OPTIMAL; ok = false end

    if abs(objective_value(model) - 14.0) > 1e-4; ok = false end

    if !isapprox(value.(x), [1.0, 1.0]; atol = 1e-4); ok = false end

    if isempty(sol.primal); ok = false end

    if isempty(sol.dual_eq); ok = false end

    if isempty(sol.dual_ineq); ok = false end

    println(ok ? "\ntest_moi_interface.jl validated" : "\ntest_moi_interface.jl FAILED")
end

MPI.Finalize()
