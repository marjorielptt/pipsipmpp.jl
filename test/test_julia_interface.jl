"""
    test_julia_interface.jl

Julia mirror of callbackExample.cpp using the PIPSIPMpp.jl wrapper.

Defines the exact same bordered block-diagonal LP and expects objective = 14.0.

Run:
    julia --project=. test/test_julia_interface.jl

Or via the test suite:
    julia --project=. -e "using Pkg; Pkg.test()"

Source: PIPS-IPM/Drivers/CallbackExample/callbackExample.cpp
        PIPS-IPM/Core/Interface/C/test_c_interface.c
"""

using MPI
using Printf
MPI.Init()

import PIPSIPMpp

rank = MPI.Comm_rank(MPI.COMM_WORLD)

# ═══════════════════════════════════════════════════════════════════════════════
# PipsNodeCallbacksRaw layout
#
# Must match the C struct PipsNodeCallbacks in PIPSIPMCInterface.h EXACTLY.
# Each field is a function pointer (Ptr{Cvoid}) or user_data (Ptr{Cvoid}).
#
# Order (37 function pointers + 1 user_data):
#   n, my, myl, mz, mzl,
#   nnzQ, nnzA, nnzB, nnzBl, nnzC, nnzD, nnzDl,
#   Q, A, B, Bl, C, D, Dl,
#   c, b, bl,
#   clow, cupp, iclow, icupp,
#   dllow, dlupp, idllow, idlupp,
#   xlow, xupp, ixlow, ixupp,
#   ixtyp, objconst,
#   user_data
#
# Source: PIPSIPMCInterface.h :: typedef struct { ... } PipsNodeCallbacks
# ═══════════════════════════════════════════════════════════════════════════════

struct PipsNodeCallbacksRaw
    n::Ptr{Cvoid};   my::Ptr{Cvoid};  myl::Ptr{Cvoid}
    mz::Ptr{Cvoid};  mzl::Ptr{Cvoid}
    nnzQ::Ptr{Cvoid};  nnzA::Ptr{Cvoid};  nnzB::Ptr{Cvoid};  nnzBl::Ptr{Cvoid}
    nnzC::Ptr{Cvoid};  nnzD::Ptr{Cvoid};  nnzDl::Ptr{Cvoid}
    Q::Ptr{Cvoid};   A::Ptr{Cvoid};   B::Ptr{Cvoid};   Bl::Ptr{Cvoid}
    C::Ptr{Cvoid};   D::Ptr{Cvoid};   Dl::Ptr{Cvoid}
    c::Ptr{Cvoid};   b::Ptr{Cvoid};   bl::Ptr{Cvoid}
    clow::Ptr{Cvoid};  cupp::Ptr{Cvoid};  iclow::Ptr{Cvoid};  icupp::Ptr{Cvoid}
    dllow::Ptr{Cvoid}; dlupp::Ptr{Cvoid}; idllow::Ptr{Cvoid}; idlupp::Ptr{Cvoid}
    xlow::Ptr{Cvoid};  xupp::Ptr{Cvoid};  ixlow::Ptr{Cvoid};  ixupp::Ptr{Cvoid}
    ixtyp::Ptr{Cvoid}
    objconst::Ptr{Cvoid}
    user_data::Ptr{Cvoid}
end

# ═══════════════════════════════════════════════════════════════════════════════
# DEFAULT CALLBACKS — zero/empty
# ═══════════════════════════════════════════════════════════════════════════════

# These are module-level to prevent garbage collection of @cfunction pointers

const _cb_zero_int = @cfunction(
    (data, id, val) -> (unsafe_store!(val, Cint(0)); Cint(0)),
    Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}))

const _cb_zero_vec = @cfunction(
    (data, id, vec, len) -> begin
        for i in 1:len; unsafe_store!(vec, 0.0, i); end
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint))

const _cb_zero_mat = @cfunction(
    (data, id, krow, jcol, M) -> Cint(0),
    Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}))

# ═══════════════════════════════════════════════════════════════════════════════
# PROBLEM CALLBACKS
# Source: callbackExample.cpp :: all callbacks
# ═══════════════════════════════════════════════════════════════════════════════

# ── Sizes ──────────────────────────────────────────────────────────────────────

# Source: callbackExample.cpp :: nSize
const _cb_n = @cfunction(
    (data, id, val) -> begin
        unsafe_store!(val, id == Cint(2) ? Cint(4) : Cint(2))
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}))

# Source: callbackExample.cpp :: mySize
const _cb_my = @cfunction(
    (data, id, val) -> (unsafe_store!(val, Cint(2)); Cint(0)),
    Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}))

# Source: callbackExample.cpp :: mylSize
const _cb_myl = @cfunction(
    (data, id, val) -> (unsafe_store!(val, Cint(2)); Cint(0)),
    Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}))

# Source: callbackExample.cpp :: mzSize
const _cb_mz = @cfunction(
    (data, id, val) -> (unsafe_store!(val, Cint(1)); Cint(0)),
    Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}))

# Source: callbackExample.cpp :: mzlSize
const _cb_mzl = @cfunction(
    (data, id, val) -> (unsafe_store!(val, Cint(1)); Cint(0)),
    Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}))

# ── NNZ ────────────────────────────────────────────────────────────────────────

# Source: callbackExample.cpp :: nnzMatEqStage1
const _cb_nnzA = @cfunction(
    (data, id, val) -> (unsafe_store!(val, Cint(2)); Cint(0)),
    Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}))

# Source: callbackExample.cpp :: nnzMatEqStage2
const _cb_nnzB = @cfunction(
    (data, id, val) -> begin
        unsafe_store!(val, id == Cint(0) ? Cint(0) : Cint(2))
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}))

# Source: callbackExample.cpp :: nnzMatEqLink
const _cb_nnzBl = @cfunction(
    (data, id, val) -> begin
        unsafe_store!(val, id == Cint(2) ? Cint(4) : Cint(3))
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}))

# Source: callbackExample.cpp :: nnzMatIneqStage1
const _cb_nnzC = @cfunction(
    (data, id, val) -> (unsafe_store!(val, Cint(1)); Cint(0)),
    Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}))

# Source: callbackExample.cpp :: nnzMatIneqStage2
const _cb_nnzD = @cfunction(
    (data, id, val) -> begin
        unsafe_store!(val, id == Cint(0) ? Cint(0) : Cint(1))
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}))

# Source: callbackExample.cpp :: nnzMatIneqLink
const _cb_nnzDl = @cfunction(
    (data, id, val) -> (unsafe_store!(val, Cint(1)); Cint(0)),
    Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}))

# ── Vectors ────────────────────────────────────────────────────────────────────

# Source: callbackExample.cpp :: vecObj
const _cb_obj = @cfunction(
    (data, id, vec, len) -> begin
        for i in 1:len; unsafe_store!(vec, 2.0, i); end
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint))

# Source: callbackExample.cpp :: vecEqRhs
const _cb_b = @cfunction(
    (data, id, vec, len) -> begin
        if id == Cint(0)
            unsafe_store!(vec, 2.0, 1); unsafe_store!(vec, 7.0, 2)
        elseif id == Cint(1)
            unsafe_store!(vec, 3.0, 1); unsafe_store!(vec, 7.0, 2)
        else
            unsafe_store!(vec, 2.0, 1); unsafe_store!(vec, 7.0, 2)
        end
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint))

# Source: callbackExample.cpp :: vecLinkRhs
const _cb_bl = @cfunction(
    (data, id, vec, len) -> begin
        unsafe_store!(vec, 6.0, 1)
        unsafe_store!(vec, 4.0, 2)
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint))

# Source: callbackExample.cpp :: vecIneqRhs
const _cb_cupp = @cfunction(
    (data, id, vec, len) -> begin
        for i in 1:len; unsafe_store!(vec, 5.0, i); end
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint))

# Source: callbackExample.cpp :: vecIneqRhsActive
const _cb_icupp = @cfunction(
    (data, id, vec, len) -> begin
        for i in 1:len; unsafe_store!(vec, 1.0, i); end
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint))

# Source: callbackExample.cpp :: vecIneqRhsLink
const _cb_dlupp = @cfunction(
    (data, id, vec, len) -> (unsafe_store!(vec, 4.0, 1); Cint(0)),
    Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint))

# Source: callbackExample.cpp :: vecIneqRhsActiveLink
const _cb_idlupp = @cfunction(
    (data, id, vec, len) -> (unsafe_store!(vec, 1.0, 1); Cint(0)),
    Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint))

# Source: callbackExample.cpp :: vecXlb
const _cb_xlow = @cfunction(
    (data, id, vec, len) -> begin
        for i in 1:len; unsafe_store!(vec, 0.0, i); end
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint))

# Source: callbackExample.cpp :: vecXlbActive
const _cb_ixlow = @cfunction(
    (data, id, vec, len) -> begin
        for i in 1:len; unsafe_store!(vec, 1.0, i); end
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint))

# ── Matrices (CSR) ─────────────────────────────────────────────────────────────

# Source: callbackExample.cpp :: matEqStage1
const _cb_A = @cfunction(
    (data, id, krow, jcol, M) -> begin
        if id == Cint(0)
            unsafe_store!(M, 2.0, 1); unsafe_store!(M, 7.0, 2)
        elseif id == Cint(1)
            unsafe_store!(M, 2.0, 1); unsafe_store!(M, 5.0, 2)
        else
            unsafe_store!(M, 2.0, 1); unsafe_store!(M, 4.0, 2)
        end
        unsafe_store!(krow, Cint(0), 1)
        unsafe_store!(krow, Cint(1), 2)
        unsafe_store!(krow, Cint(2), 3)
        unsafe_store!(jcol, Cint(0), 1)
        unsafe_store!(jcol, Cint(1), 2)
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}))

# Source: callbackExample.cpp :: matEqStage2
const _cb_B = @cfunction(
    (data, id, krow, jcol, M) -> begin
        if id == Cint(0)
            unsafe_store!(krow, Cint(0), 1)
            unsafe_store!(krow, Cint(0), 2)
        elseif id == Cint(1)
            unsafe_store!(M, 1.0, 1); unsafe_store!(M, 2.0, 2)
            unsafe_store!(krow, Cint(0), 1)
            unsafe_store!(krow, Cint(1), 2)
            unsafe_store!(krow, Cint(2), 3)
            unsafe_store!(jcol, Cint(0), 1)
            unsafe_store!(jcol, Cint(1), 2)
        else
            unsafe_store!(M, 0.0, 1); unsafe_store!(M, 3.0, 2)
            unsafe_store!(krow, Cint(0), 1)
            unsafe_store!(krow, Cint(1), 2)
            unsafe_store!(krow, Cint(2), 3)
            unsafe_store!(jcol, Cint(0), 1)
            unsafe_store!(jcol, Cint(1), 2)
        end
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}))

# Source: callbackExample.cpp :: matIneqStage1
const _cb_C = @cfunction(
    (data, id, krow, jcol, M) -> begin
        unsafe_store!(M, 2.0, 1)
        unsafe_store!(krow, Cint(0), 1)
        unsafe_store!(krow, Cint(1), 2)
        unsafe_store!(jcol, Cint(0), 1)
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}))

# Source: callbackExample.cpp :: matIneqStage2
const _cb_D = @cfunction(
    (data, id, krow, jcol, M) -> begin
        if id == Cint(0)
            unsafe_store!(krow, Cint(0), 1)
            unsafe_store!(krow, Cint(0), 2)
        else
            unsafe_store!(M, 3.0, 1)
            unsafe_store!(krow, Cint(0), 1)
            unsafe_store!(krow, Cint(1), 2)
            unsafe_store!(jcol, Cint(0), 1)
        end
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}))

# Source: callbackExample.cpp :: matEqLink
const _cb_Bl = @cfunction(
    (data, id, krow, jcol, M) -> begin
        if id == Cint(2)
            unsafe_store!(M, 1.0, 1); unsafe_store!(M, 1.0, 2)
            unsafe_store!(M, 1.0, 3); unsafe_store!(M, 1.0, 4)
            unsafe_store!(krow, Cint(0), 1)
            unsafe_store!(krow, Cint(2), 2)
            unsafe_store!(krow, Cint(4), 3)
            unsafe_store!(jcol, Cint(1), 1); unsafe_store!(jcol, Cint(3), 2)
            unsafe_store!(jcol, Cint(2), 3); unsafe_store!(jcol, Cint(3), 4)
        else
            unsafe_store!(M, 1.0, 1); unsafe_store!(M, 1.0, 2)
            unsafe_store!(M, 1.0, 3)
            unsafe_store!(krow, Cint(0), 1)
            unsafe_store!(krow, Cint(2), 2)
            unsafe_store!(krow, Cint(3), 3)
            unsafe_store!(jcol, Cint(0), 1); unsafe_store!(jcol, Cint(1), 2)
            unsafe_store!(jcol, Cint(0), 3)
        end
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}))

# Source: callbackExample.cpp :: matIneqLink
const _cb_Dl = @cfunction(
    (data, id, krow, jcol, M) -> begin
        unsafe_store!(M, 1.0, 1)
        unsafe_store!(krow, Cint(0), 1)
        unsafe_store!(krow, Cint(1), 2)
        unsafe_store!(jcol, Cint(0), 1)
        Cint(0)
    end, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble}))

# ═══════════════════════════════════════════════════════════════════════════════
# ASSEMBLE PipsNodeCallbacksRaw
# ═══════════════════════════════════════════════════════════════════════════════

callbacks_raw = PipsNodeCallbacksRaw(
    _cb_n, _cb_my, _cb_myl, _cb_mz, _cb_mzl,
    _cb_zero_int,                    # nnzQ  — LP: no quadratic term
    _cb_nnzA, _cb_nnzB, _cb_nnzBl,
    _cb_nnzC, _cb_nnzD, _cb_nnzDl,
    _cb_zero_mat,                    # Q     — LP: zero Hessian
    _cb_A, _cb_B, _cb_Bl,
    _cb_C, _cb_D, _cb_Dl,
    _cb_obj, _cb_b, _cb_bl,
    _cb_zero_vec, _cb_cupp,          # clow=0 (inactive), cupp
    _cb_zero_vec, _cb_icupp,         # iclow=0 (inactive), icupp
    _cb_zero_vec, _cb_dlupp,         # dllow=0 (inactive), dlupp
    _cb_zero_vec, _cb_idlupp,        # idllow=0 (inactive), idlupp
    _cb_xlow, _cb_zero_vec,          # xlow, xupp=0 (no upper bound)
    _cb_ixlow, _cb_zero_vec,         # ixlow, ixupp=0 (no upper bound)
    C_NULL,                          # ixtyp  — NULL = all continuous (LP)
    C_NULL,                          # objconst — NULL = no constant term
    C_NULL                           # user_data — not needed for hard-coded data
)

# Wrap in Ref to get a stable pointer for ccall
# Same callbacks for root and all child blocks
root_ref  = Ref(callbacks_raw)
block_ref = Ref(callbacks_raw)

# ═══════════════════════════════════════════════════════════════════════════════
# SOLVE — mirrors callbackExample.cpp :: main()
# ═══════════════════════════════════════════════════════════════════════════════

nBlocks = 2

# Step 1: Create tree
tree = PIPSIPMpp.tree_create(
    nBlocks,
    Ptr{Cvoid}(pointer_from_objref(root_ref)),
    Ptr{Cvoid}(pointer_from_objref(block_ref))
)

# Step 2: Set options — mirrors callbackExample.cpp
# pipsipmpp_options::set_parameter("PRESOLVE", false)
# pipsipmpp_options::set_parameter("SCALER", "geometricmean")
PIPSIPMpp.set_option("PRESOLVE", false)
PIPSIPMpp.set_option("SCALER",   "geometricmean")

# Step 3: Create solver
solver = PIPSIPMpp.solver_create(tree)

rank == 0 && println("PIPSIPMppInterface created")
rank == 0 && println("solving...")

# Step 4: Solve
status = PIPSIPMpp.solve(solver)

# Step 5: Retrieve results — mirrors callbackExample.cpp output block
obj       = PIPSIPMpp.get_objective(solver)
primal    = PIPSIPMpp.get_primal(solver)
dual_vb   = PIPSIPMpp.get_dual_var_bounds(solver)
eq_vals   = PIPSIPMpp.get_equality_values(solver)
ineq_vals = PIPSIPMpp.get_inequality_values(solver)
dual_eq   = PIPSIPMpp.get_dual_eq(solver)
dual_ineq = PIPSIPMpp.get_dual_ineq(solver)

# Step 6: Print and validate — mirrors test_pips_c_api.c output
if rank == 0
    @printf "solving finished ... objective value: %g\n" obj

    println("\n--- Primal Solution (variables) ---")
    for (i, v) in enumerate(primal)
        @printf " x%-10d %20g\n" (i-1) v
    end

    println("\n--- Dual Solution (variable bounds) ---")
    for (i, v) in enumerate(dual_vb)
        @printf " x%-10d %20g\n" (i-1) v
    end

    println("\n--- Constraint Levels (equality first, then inequalities) ---")
    for (i, v) in enumerate(eq_vals)
        @printf " e%-10d %20g\n" (i-1) v
    end
    for (i, v) in enumerate(ineq_vals)
        @printf " i%-10d %20g\n" (i-1) v
    end

    println("\n--- Dual Solution (equality first, then inequalities) ---")
    for (i, v) in enumerate(dual_eq)
        @printf " e%-10d %20g\n" (i-1) v
    end
    for (i, v) in enumerate(dual_ineq)
        @printf " i%-10d %20g\n" (i-1) v
    end
end

# Step 7: Cleanup
PIPSIPMpp.solver_destroy(solver)
PIPSIPMpp.tree_destroy(tree)

MPI.Finalize()