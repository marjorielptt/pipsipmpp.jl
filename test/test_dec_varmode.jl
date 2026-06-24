"""
    test_dec_varmode.jl

Reads a *variable-mode* `.dec` (BLOCKVARS / LINKINGVARS — the Pyomo/PIPS
convention) together with its MPS and solves it with PIPS-IPM++. Exercises the
auto-detection and the variable-mode decoder added to DecReader.jl.

Instance: examples/block_lp_3.{mps,dec}
  3 independent blocks (gen_k, unmet_k each), one shared first-stage capacity
  `cap`, one global linking budget row. Optimal objective = 1238.4.

Run:
    mpirun -n 3 julia --project=. test/test_dec_varmode.jl
"""

using MPI
MPI.Init()

import PIPSIPMpp
using Printf

rank = MPI.Comm_rank(MPI.COMM_WORLD)

const EXDIR = joinpath(@__DIR__, "..", "examples")
const MPS   = joinpath(EXDIR, "block_lp_3.mps")
const DEC   = joinpath(EXDIR, "block_lp_3.dec")

rank == 0 && println("Reading variable-mode MPS+DEC and solving via solve_dec()...")

data   = PIPSIPMpp.read_dec(MPS, DEC)
result = PIPSIPMpp.solve_dec(MPS, DEC)

if rank == 0
    @printf "solving finished ... objective value: %g\n" result.objective

    println("\n--- Block structure (auto-detected variable mode) ---")
    @printf " root%-6s %d vars\n" "" data.root.num_col
    for (k, b) in enumerate(data.blocks)
        @printf " block %-2d %d vars, %d eq, %d ineq\n" k b.num_col b.num_eq b.num_ineq
    end
    @printf " linking: %d eq, %d ineq\n" data.num_link_eq data.num_link_ineq

    ok = true
    PIPSIPMpp._detect_dec_mode(DEC) == :variable || (ok = false)
    data.num_blocks == 3                          || (ok = false)
    data.root.num_col == 1                        || (ok = false)   # the shared cap
    data.num_link_ineq == 1                       || (ok = false)   # the budget row
    (result.status == PIPSIPMpp.PIPS_OPTIMAL ||
        result.status == PIPSIPMpp.PIPS_DID_NOT_RUN) || (ok = false)
    abs(result.objective - 1238.4) < 1e-3         || (ok = false)
    isempty(result.primal)                        && (ok = false)

    println(ok ? "\ntest_dec_varmode.jl validated" : "\ntest_dec_varmode.jl FAILED")
end

MPI.Finalize()
