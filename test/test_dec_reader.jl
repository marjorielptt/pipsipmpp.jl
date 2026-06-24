"""
    test_dec_reader.jl

Reads an MPS problem + its `.dec` decomposition (SCIP/GCG format) in pure Julia
and solves it with PIPS-IPM++ — no GAMS / mps2gms involved.

Instance: docker/controller/testing/instances/small/{small.mps, small.dec}
  2 blocks, 8 variables, 9 constraints (c9 = master/linking). Optimal = 3.0.

Run:
    mpirun -n 2 julia --project=. test/test_dec_reader.jl
"""

using MPI
MPI.Init()

import PIPSIPMpp
using Printf

rank = MPI.Comm_rank(MPI.COMM_WORLD)

const INSTANCE = joinpath(@__DIR__, "..", "..", "..",
                          "docker", "controller", "testing", "instances", "small")
const MPS = joinpath(INSTANCE, "small.mps")
const DEC = joinpath(INSTANCE, "small.dec")

rank == 0 && println("Reading MPS+DEC and solving via PIPSIPMpp.solve_dec()...")

data   = PIPSIPMpp.read_dec(MPS, DEC)
result = PIPSIPMpp.solve_dec(MPS, DEC)

if rank == 0
    @printf "solving finished ... objective value: %g\n" result.objective

    println("\n--- Block structure (from .dec) ---")
    @printf " root%-6s %d vars\n" "" data.root.num_col
    for (k, b) in enumerate(data.blocks)
        @printf " block %-2d %d vars, %d eq, %d ineq\n" k b.num_col b.num_eq b.num_ineq
    end
    @printf " linking: %d eq, %d ineq\n" data.num_link_eq data.num_link_ineq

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

    ok = true

    if result.status != PIPSIPMpp.PIPS_OPTIMAL && result.status != PIPSIPMpp.PIPS_DID_NOT_RUN; ok = false end

    if abs(result.objective - 3.0) > 1e-4; ok = false end

    if isempty(result.primal); ok = false end

    if isempty(result.dual_ineq); ok = false end

    println(ok ? "\ntest_dec_reader.jl validated" : "\ntest_dec_reader.jl FAILED")
end

MPI.Finalize()
