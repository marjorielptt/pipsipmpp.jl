"""
    test_structjump.jl

StructJuMP mirror of callbackExample.cpp using PIPSIPMpp.solve_structured().

Defines the exact same bordered block-diagonal LP via StructJuMP syntax
instead of manual callbacks, and expects objective = 14.0.

This demonstrates the JuMP-native workflow described in
PEREGRINE Hackathon slide 23 (DLR, 16.06.2026):

    m = StructuredModel(num_scenarios=nBlocks)
    ...
    result = PIPSIPMpp.solve_structured(m)

Run:
    mpirun -n 2 julia --project=. test/test_structjump.jl

Source: PIPS-IPM/Drivers/CallbackExample/callbackExample.cpp
"""

using MPI
MPI.Init()

using StructJuMP
import PIPSIPMpp
using Printf

rank = MPI.Comm_rank(MPI.COMM_WORLD)

# ═══════════════════════════════════════════════════════════════════════════════
# BUILD THE MODEL — StructJuMP equivalent of callbackExample.cpp
#
# Bordered block-diagonal LP, minimise the sum of 2*every variable.
#
#   Root (first-stage, x[1:2] >= 0)
#       2 x1            = 2          (eq, matEqStage1 / vecEqRhs id=0)
#             7 x2      = 7
#       2 x1           <= 5          (ineq, matIneqStage1 id=0)
#
#   Block k (own variables y_k >= 0; couples to root x)
#       A_k x + B_k y_k = b_k        (eq: matEqStage1 + matEqStage2)
#       C_k x + D_k y_k <= 5         (ineq: matIneqStage1 + matIneqStage2)
#
#   Linking rows (couple root + all blocks: matEqLink / matIneqLink)
#       sum ... = 6,  sum ... = 4    (eq)
#       sum ... <= 4                 (ineq)
#
# Expected objective: 14.0
# ═══════════════════════════════════════════════════════════════════════════════

nBlocks = 2

# ── Root ─────────────────────────────────────────────────────────────────────
m = StructuredModel(num_scenarios=nBlocks)

@variable(m, x[1:2] >= 0)

# Root equality (matEqStage1 id=0 = [[2,0],[0,7]], vecEqRhs id=0 = [2,7])
@constraint(m, root_eq1, 2x[1]       == 2.0)
@constraint(m, root_eq2,       7x[2] == 7.0)

# Root inequality (matIneqStage1 id=0 = [2,0], vecIneqRhs = 5)
@constraint(m, root_ineq, 2x[1] <= 5.0)

@objective(m, Min, 2x[1] + 2x[2])

# ── Block 1 (id=1, y[1:2]) ──────────────────────────────────────────────────
b1 = StructuredModel(parent=m, id=1)
@variable(b1, y[1:2] >= 0)

# Eq: A id=1 = [[2,0],[0,5]] on x, B id=1 = [[1,0],[0,2]] on y, rhs = [3,7]
@constraint(b1, b1_eq1, 2x[1] +  y[1]        == 3.0)
@constraint(b1, b1_eq2,        5x[2] + 2y[2] == 7.0)

# Ineq: C id=1 = [2,0] on x, D id=1 = [3,0] on y, rhs = 5
@constraint(b1, b1_ineq, 2x[1] + 3y[1] <= 5.0)

@objective(b1, Min, 2y[1] + 2y[2])

# ── Block 2 (id=2, z[1:4]) ──────────────────────────────────────────────────
b2 = StructuredModel(parent=m, id=2)
@variable(b2, z[1:4] >= 0)

# Eq: A id=2 = [[2,0],[0,4]] on x, B id=2 = [[0,..],[3,..]] on z, rhs = [2,7]
@constraint(b2, b2_eq1, 2x[1]              == 2.0)   # B row is 0*z (structural zero)
@constraint(b2, b2_eq2,        4x[2] + 3z[2] == 7.0)

# Ineq: C id=2 = [2,0] on x, D id=2 = [3,0,0,0] on z, rhs = 5
@constraint(b2, b2_ineq, 2x[1] + 3z[1] <= 5.0)

@objective(b2, Min, sum(2z[i] for i in 1:4))

# ── Linking constraints (stored on the root, referencing child variables) ────
# matEqLink / vecLinkRhs = [6, 4]
@constraint(m, link_eq1, x[1] + x[2] + y[1] + y[2] + z[2] + z[4] == 6.0)
@constraint(m, link_eq2, x[1]        + y[1]        + z[3] + z[4] == 4.0)

# matIneqLink / vecIneqRhsLink = 4
@constraint(m, link_ineq, x[1] + y[1] + z[1] <= 4.0)

# ═══════════════════════════════════════════════════════════════════════════════
# SOLVE
# ═══════════════════════════════════════════════════════════════════════════════

rank == 0 && println("Solving via PIPSIPMpp.solve_structured()...")

result = PIPSIPMpp.solve_structured(m)

# ═══════════════════════════════════════════════════════════════════════════════
# RESULTS AND VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════

if rank == 0
    @printf "solving finished ... objective value: %g\n" result.objective

    println("\n--- Primal Solution (variables) ---")
    for (i, v) in enumerate(result.primal)
        @printf " x%-10d %20g\n" (i-1) v
    end

    println("\n--- Dual Solution (equality) ---")
    for (i, v) in enumerate(result.dual_eq)
        @printf " e%-10d %20g\n" (i-1) v
    end

    println("\n--- Dual Solution (inequality) ---")
    for (i, v) in enumerate(result.dual_ineq)
        @printf " i%-10d %20g\n" (i-1) v
    end

    println("\n═══════════════════════════════════════")
    println(" PIPSIPMpp.jl StructJuMP — VALIDATION")
    println("═══════════════════════════════════════")

    ok = true

    if result.status != PIPSIPMpp.PIPS_OPTIMAL &&
       result.status != PIPSIPMpp.PIPS_DID_NOT_RUN
        println(" [FAIL] Status: $(PIPSIPMpp.status_to_string(result.status))")
        ok = false
    else
        println(" [PASS] Status: $(PIPSIPMpp.status_to_string(result.status))")
    end

    if abs(result.objective - 14.0) > 1e-4
        println(" [FAIL] Objective: $(result.objective) (expected: 14.0)")
        ok = false
    else
        println(" [PASS] Objective: $(result.objective) (expected: 14.0)")
    end

    length(result.primal) == 0 ?
        (println(" [FAIL] Primal empty"); ok = false) :
        println(" [PASS] Primal: $(length(result.primal)) variables")

    println("\n MVP status: $(ok ? "VALIDATED ✓" : "FAILED ✗")")
    println("═══════════════════════════════════════")
    println()
    println(" Cross-validate with:")
    println("   mpirun -n 2 julia --project=. test/test_julia_interface.jl")
    println("   Expected: objective value: 14")
end

MPI.Finalize()
