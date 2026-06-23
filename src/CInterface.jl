"""
    CInterface.jl

Minimal Julia wrappers around PIPSIPMCInterface.h.
Only the functions needed to run the callback example MVP.

Source: PIPS-IPM/Core/Interface/C/PIPSIPMCInterface.h
"""

# ── Status constants ───────────────────────────────────────────────────────────
# Mirrors PipsStatus enum in PIPSIPMCInterface.h

const PIPS_DID_NOT_RUN = Cint(0)
const PIPS_OPTIMAL     = Cint(1)
const PIPS_INFEASIBLE  = Cint(2)
const PIPS_UNBOUNDED   = Cint(3)
const PIPS_ERROR       = Cint(4)

function status_to_string(s::Cint)
    s == PIPS_DID_NOT_RUN && return "DID_NOT_RUN (solved in presolve)"
    s == PIPS_OPTIMAL     && return "OPTIMAL"
    s == PIPS_INFEASIBLE  && return "INFEASIBLE"
    s == PIPS_UNBOUNDED   && return "UNBOUNDED"
    return "ERROR ($s)"
end

# ── Tree ───────────────────────────────────────────────────────────────────────

"""
    tree_create(num_blocks, root_cb_ptr, block_cb_ptr) -> Ptr{Cvoid}

Wraps pips_tree_create().
`root_cb_ptr` and `block_cb_ptr` must be raw Ptr{Cvoid} pointing to
PipsNodeCallbacksRaw structs (built manually or via Ref).

C signature:
    void* pips_tree_create(int, const PipsNodeCallbacks*, const PipsNodeCallbacks*)
"""
function tree_create(num_blocks::Integer,
                     root_cb_ptr::Ptr{Cvoid},
                     block_cb_ptr::Ptr{Cvoid})
    ptr = ccall((:pips_tree_create, _libpips_path[]),
                Ptr{Cvoid},
                (Cint, Ptr{Cvoid}, Ptr{Cvoid}),
                Cint(num_blocks), root_cb_ptr, block_cb_ptr)
    ptr == C_NULL && error("pips_tree_create returned NULL")
    return ptr
end

"""
    tree_destroy(tree::Ptr{Cvoid})

Wraps pips_tree_destroy(). Call after solver_destroy().
"""
function tree_destroy(tree::Ptr{Cvoid})
    ccall((:pips_tree_destroy, _libpips_path[]), Cvoid, (Ptr{Cvoid},), tree)
end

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

# ── Solver ─────────────────────────────────────────────────────────────────────

"""
    solver_create(tree; options_file=nothing) -> Ptr{Cvoid}

Wraps pips_solver_create().
Pass options_file path or nothing to use default "PIPSIPMpp.opt".

C signature:
    void* pips_solver_create(void* tree, const char* options_file)
"""
function solver_create(tree::Ptr{Cvoid};
                       options_file::Union{String,Nothing}=nothing)
    opt_ptr = options_file === nothing ?
                Ptr{Cchar}(C_NULL) :
                Base.unsafe_convert(Ptr{Cchar},
                    Base.cconvert(Cstring, options_file))
    ptr = ccall((:pips_solver_create, _libpips_path[]),
                Ptr{Cvoid},
                (Ptr{Cvoid}, Ptr{Cchar}),
                tree, opt_ptr)
    ptr == C_NULL && error("pips_solver_create returned NULL")
    return ptr
end

"""
    solver_destroy(solver::Ptr{Cvoid})

Wraps pips_solver_destroy().
"""
function solver_destroy(solver::Ptr{Cvoid})
    ccall((:pips_solver_destroy, _libpips_path[]), Cvoid, (Ptr{Cvoid},), solver)
end

"""
    solve(solver::Ptr{Cvoid}) -> Cint

Wraps pips_solve(). Returns a PipsStatus integer.
Callbacks are called here for the first time.

C signature: PipsStatus pips_solve(void* solver)
"""
function solve(solver::Ptr{Cvoid})
    return ccall((:pips_solve, _libpips_path[]), Cint, (Ptr{Cvoid},), solver)
end

# ── Results ────────────────────────────────────────────────────────────────────

"""
    get_objective(solver::Ptr{Cvoid}) -> Float64

Wraps pips_get_objective().
"""
function get_objective(solver::Ptr{Cvoid})
    return Float64(ccall((:pips_get_objective, _libpips_path[]),
                         Cdouble, (Ptr{Cvoid},), solver))
end

"""
    get_primal(solver::Ptr{Cvoid}) -> Vector{Float64}

Wraps pips_get_primal(). Returns the full primal solution vector.
"""
function get_primal(solver::Ptr{Cvoid})
    out_ptr  = Ref{Ptr{Cdouble}}(C_NULL)
    out_size = Ref{Cint}(0)
    ret = ccall((:pips_get_primal, _libpips_path[]),
                Cint,
                (Ptr{Cvoid}, Ptr{Ptr{Cdouble}}, Ptr{Cint}),
                solver, out_ptr, out_size)
    ret != 0 && error("pips_get_primal failed ($ret)")
    n = Int(out_size[])
    return copy(unsafe_wrap(Array, out_ptr[], n; own=true))
end

"""
    get_dual_eq(solver::Ptr{Cvoid}) -> Vector{Float64}

Wraps pips_get_dual_eq(). Returns dual variables for equality constraints.
"""
function get_dual_eq(solver::Ptr{Cvoid})
    out_ptr  = Ref{Ptr{Cdouble}}(C_NULL)
    out_size = Ref{Cint}(0)
    ret = ccall((:pips_get_dual_eq, _libpips_path[]),
                Cint,
                (Ptr{Cvoid}, Ptr{Ptr{Cdouble}}, Ptr{Cint}),
                solver, out_ptr, out_size)
    ret != 0 && error("pips_get_dual_eq failed ($ret)")
    n = Int(out_size[])
    return copy(unsafe_wrap(Array, out_ptr[], n; own=true))
end

"""
    get_dual_ineq(solver::Ptr{Cvoid}) -> Vector{Float64}

Wraps pips_get_dual_ineq(). Returns dual variables for inequality constraints.
"""
function get_dual_ineq(solver::Ptr{Cvoid})
    out_ptr  = Ref{Ptr{Cdouble}}(C_NULL)
    out_size = Ref{Cint}(0)
    ret = ccall((:pips_get_dual_ineq, _libpips_path[]),
                Cint,
                (Ptr{Cvoid}, Ptr{Ptr{Cdouble}}, Ptr{Cint}),
                solver, out_ptr, out_size)
    ret != 0 && error("pips_get_dual_ineq failed ($ret)")
    n = Int(out_size[])
    return copy(unsafe_wrap(Array, out_ptr[], n; own=true))
end

"""
    get_dual_var_bounds(solver::Ptr{Cvoid}) -> Vector{Float64}

Wraps pips_get_dual_var_bounds().
"""
function get_dual_var_bounds(solver::Ptr{Cvoid})
    out_ptr  = Ref{Ptr{Cdouble}}(C_NULL)
    out_size = Ref{Cint}(0)
    ret = ccall((:pips_get_dual_var_bounds, _libpips_path[]),
                Cint,
                (Ptr{Cvoid}, Ptr{Ptr{Cdouble}}, Ptr{Cint}),
                solver, out_ptr, out_size)
    ret != 0 && error("pips_get_dual_var_bounds failed ($ret)")
    n = Int(out_size[])
    return copy(unsafe_wrap(Array, out_ptr[], n; own=true))
end

"""
    get_equality_values(solver::Ptr{Cvoid}) -> Vector{Float64}

Wraps pips_get_equality_values().
"""
function get_equality_values(solver::Ptr{Cvoid})
    out_ptr  = Ref{Ptr{Cdouble}}(C_NULL)
    out_size = Ref{Cint}(0)
    ret = ccall((:pips_get_equality_values, _libpips_path[]),
                Cint,
                (Ptr{Cvoid}, Ptr{Ptr{Cdouble}}, Ptr{Cint}),
                solver, out_ptr, out_size)
    ret != 0 && error("pips_get_equality_values failed ($ret)")
    n = Int(out_size[])
    return copy(unsafe_wrap(Array, out_ptr[], n; own=true))
end

"""
    get_inequality_values(solver::Ptr{Cvoid}) -> Vector{Float64}

Wraps pips_get_inequality_values().
"""
function get_inequality_values(solver::Ptr{Cvoid})
    out_ptr  = Ref{Ptr{Cdouble}}(C_NULL)
    out_size = Ref{Cint}(0)
    ret = ccall((:pips_get_inequality_values, _libpips_path[]),
                Cint,
                (Ptr{Cvoid}, Ptr{Ptr{Cdouble}}, Ptr{Cint}),
                solver, out_ptr, out_size)
    ret != 0 && error("pips_get_inequality_values failed ($ret)")
    n = Int(out_size[])
    return copy(unsafe_wrap(Array, out_ptr[], n; own=true))
end

# ── Options ────────────────────────────────────────────────────────────────────

"""
    set_option(name::String, value)

Sets a solver option. Must be called before solver_create().
Dispatches to the correct C function based on value type:
  - Bool   → pips_set_bool_option
  - Int    → pips_set_int_option
  - Float64 → pips_set_double_option
  - String → pips_set_string_option

# Examples
    set_option("PRESOLVE", false)
    set_option("SCALER",   "geometricmean")
    set_option("MAX_ITER", 300)
"""
function set_option(name::String, value::Bool)
    ccall((:pips_set_bool_option, _libpips_path[]),
          Cint, (Cstring, Cint), name, Cint(value))
end

function set_option(name::String, value::Integer)
    ccall((:pips_set_int_option, _libpips_path[]),
          Cint, (Cstring, Cint), name, Cint(value))
end

function set_option(name::String, value::Float64)
    ccall((:pips_set_double_option, _libpips_path[]),
          Cint, (Cstring, Cdouble), name, Cdouble(value))
end

function set_option(name::String, value::String)
    ccall((:pips_set_string_option, _libpips_path[]),
          Cint, (Cstring, Cstring), name, value)
end