"""
    StructJuMPInterface.jl

Bridge between StructJuMP structured models and the PIPS-IPM++ C API.

Translates a `StructuredModel` (root + child blocks) into the bordered
block-diagonal structure PIPS-IPM++ expects, including:

  * the parent/own coupling split (matrices A and B),
  * first- and second-stage inequalities (C and D),
  * linking equality / inequality constraints across all blocks (Bl, Dl).

A constraint is recognised as *linking* when it is stored on the root model
but references variables that belong to one or more child blocks. Its terms
are partitioned per node: each node contributes the columns of its own
variables to the linking matrices, exactly like `matEqLink` / `matIneqLink`
in callbackExample.cpp.

# Usage
```julia
using StructJuMP, MPI
import PIPSIPMpp

MPI.Init()

nBlocks = 2
m = StructuredModel(num_scenarios=nBlocks)

@variable(m, x[1:2] >= 0)
@constraint(m, 2x[1] == 2.0)
@objective(m, Min, 2x[1] + 2x[2])

for i in 1:nBlocks
    bl = StructuredModel(parent=m, id=i)
    @variable(bl, y[1:2] >= 0)
    @constraint(bl, 2x[1] + y[1] == 3.0)   # couples parent x and own y
    @objective(bl, Min, 2y[1] + 2y[2])
end

# A linking constraint is one stored on the root that references child
# variables, e.g. @constraint(m, x[1] + y_of_block1[1] + z_of_block2[1] <= 4)

result = PIPSIPMpp.solve_structured(m)
println("Objective: ", result.objective)

MPI.Finalize()
```
"""

using StructJuMP
import MathOptInterface as MOI

# ═══════════════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════════════

"""
    CSR

Compressed-sparse-row matrix in the exact layout the PIPS callbacks expect:
`start` holds `nrow + 1` 0-based row pointers; `index` / `value` hold the
0-based column indices and the non-zeros.
"""
struct CSR
    nrow::Int
    start::Vector{Cint}
    index::Vector{Cint}
    value::Vector{Float64}
end

@inline csr_nnz(c::CSR) = Int(c.start[end])

"""
    build_csr(rows) -> CSR

`rows[i]` is a vector of `(col0based, value)` tuples for row `i`.
Entries are sorted by column inside each row.
"""
function build_csr(rows::Vector{Vector{Tuple{Int,Float64}}})
    nrow = length(rows)
    nnz  = sum(length, rows; init=0)
    start = zeros(Cint, nrow + 1)
    index = zeros(Cint, max(nnz, 1))
    value = zeros(Float64, max(nnz, 1))
    ptr = 1
    for (i, row) in enumerate(rows)
        start[i] = Cint(ptr - 1)
        for (c, v) in sort(row, by=first)
            index[ptr] = Cint(c)
            value[ptr] = v
            ptr += 1
        end
    end
    start[nrow + 1] = Cint(ptr - 1)
    return CSR(nrow, start, index, value)
end

"""
    NodeData

Per-node (root or one block) problem data.

`A`/`C` index the *root* (first-stage) variables; `B`/`D` index the node's
*own* variables (empty for the root). `Bl`/`Dl` are this node's portion of the
global linking rows, indexed by the node's own variables.
"""
mutable struct NodeData
    num_col::Int
    col_cost::Vector{Float64}
    col_lower::Vector{Float64}
    col_upper::Vector{Float64}
    num_eq::Int
    eq_rhs::Vector{Float64}
    num_ineq::Int
    ineq_lower::Vector{Float64}
    ineq_upper::Vector{Float64}
    A::CSR
    B::CSR
    C::CSR
    D::CSR
    Bl::CSR
    Dl::CSR
end

"""
    StructJuMPAllData

Whole-tree data shared with every callback through `user_data`.
Linking sizes / right-hand sides are global (returned for any `id`).
"""
mutable struct StructJuMPAllData
    num_blocks::Int
    num_link_eq::Int
    link_eq_rhs::Vector{Float64}
    num_link_ineq::Int
    link_ineq_lower::Vector{Float64}
    link_ineq_upper::Vector{Float64}
    root::NodeData
    blocks::Vector{NodeData}
end

@inline function _get_node(d::StructJuMPAllData, id::Cint)
    id == Cint(0) ? d.root : d.blocks[id]
end

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Extract the bordered block structure from the StructuredModel
# ═══════════════════════════════════════════════════════════════════════════════

# Decompose an affine constraint set into (lower, upper, is_equality) for its
# row, moving the function constant onto the right-hand side.
function _row_bounds(set, constant::Float64)
    if set isa MOI.EqualTo{Float64}
        v = set.value - constant
        return (v, v, true)
    elseif set isa MOI.LessThan{Float64}
        return (-Inf, set.upper - constant, false)
    elseif set isa MOI.GreaterThan{Float64}
        return (set.lower - constant, Inf, false)
    elseif set isa MOI.Interval{Float64}
        return (set.lower - constant, set.upper - constant, false)
    else
        error("Unsupported constraint set: $(typeof(set))")
    end
end

"""
    extract_all(m::StructuredModel) -> StructJuMPAllData

Walk the StructJuMP tree and build the per-node `NodeData` plus the global
linking data.
"""
function extract_all(m::StructuredModel)
    children  = StructJuMP.getchildren(m)
    block_ids = sort(collect(keys(children)))

    # node id (0 = root) -> model
    node_models = Dict{Int,StructuredModel}(0 => m)
    for id in block_ids
        node_models[id] = children[id]
    end

    # Per-node columns, cost and bounds.
    col_dict = Dict{Int,Dict{Int,Int}}()                 # node -> (varidx -> 0-based col)
    num_col  = Dict{Int,Int}()
    col_cost = Dict{Int,Vector{Float64}}()
    col_low  = Dict{Int,Vector{Float64}}()
    col_upp  = Dict{Int,Vector{Float64}}()
    for (nid, mod) in node_models
        vidx = sort(collect(keys(mod.variables)))
        n = length(vidx)
        col_dict[nid] = Dict(v => i - 1 for (i, v) in enumerate(vidx))
        cost = zeros(Float64, n); lower = fill(-Inf, n); upper = fill(Inf, n)
        pos = Dict(v => i for (i, v) in enumerate(vidx))
        for (i, v) in enumerate(vidx)
            info = mod.variables[v].info
            info.has_lb && (lower[i] = Float64(info.lower_bound))
            info.has_ub && (upper[i] = Float64(info.upper_bound))
        end
        sgn = (mod.objective_sense == MOI.MAX_SENSE) ? -1.0 : 1.0
        for (vref, coef) in mod.objective_function.terms
            haskey(pos, vref.idx) && (cost[pos[vref.idx]] += sgn * coef)
        end
        num_col[nid] = n; col_cost[nid] = cost; col_low[nid] = lower; col_upp[nid] = upper
    end

    block_of(vref) = vref.model === m ? 0 :
        only(nid for (nid, mod) in node_models if vref.model === mod)
    col_of(vref) = col_dict[block_of(vref)][vref.idx]

    is_linking(con) = any(vref.model !== m for (vref, _) in con.func.terms)

    # A constraint belongs to the node it is declared on; a root constraint that
    # references child variables is a global linking row.
    local_cons = Dict{Int,Vector{Any}}(nid => [] for nid in keys(node_models))
    link_cons  = Any[]
    for (nid, mod) in node_models
        for (_, con) in sort(collect(mod.constraints), by = x -> x[1])
            terms = Tuple{Any,Float64}[(vref, Float64(c)) for (vref, c) in con.func.terms]
            lo, hi, iseq = _row_bounds(con.set, Float64(con.func.constant))
            if nid == 0 && is_linking(con)
                push!(link_cons, (terms, lo, hi, iseq))
            else
                push!(local_cons[nid], (terms, lo, hi, iseq))
            end
        end
    end

    return _assemble(block_ids, num_col, col_cost, col_low, col_upp,
                     block_of, col_of, local_cons, link_cons)
end

"""
    _assemble(block_ids, num_col, col_cost, col_lower, col_upper,
              block_of, col_of, local_cons, link_cons) -> StructJuMPAllData

Front-end-independent core: builds the per-node `NodeData` and the global linking
data from an abstract description. Shared by the StructJuMP (`extract_all`) and
MOI (`Optimizer`) paths.

  * `block_of(v)`     — node id owning variable `v` (0 = root)
  * `col_of(v)`       — 0-based column of `v` within its owning node
  * `local_cons[nid]` — Vector of `(terms, lo, hi, iseq)` local to node `nid`
  * `link_cons`       — Vector of `(terms, lo, hi, iseq)` global linking rows
  * `terms`           — Vector of `(variable, coefficient)`

`A`/`C` collect coefficients on root (first-stage) variables; `B`/`D` on the
node's own variables; `Bl`/`Dl` the node's columns within each linking row.
"""
function _assemble(block_ids, num_col, col_cost, col_lower, col_upper,
                   block_of, col_of, local_cons, link_cons)
    link_eq   = [(t, hi)     for (t, lo, hi, iseq) in link_cons if iseq]
    link_ineq = [(t, lo, hi) for (t, lo, hi, iseq) in link_cons if !iseq]

    function build_node(nid::Int)
        eqA = Vector{Tuple{Int,Float64}}[]; eqB = Vector{Tuple{Int,Float64}}[]
        eq_rhs = Float64[]
        iqC = Vector{Tuple{Int,Float64}}[]; iqD = Vector{Tuple{Int,Float64}}[]
        iq_lo = Float64[]; iq_hi = Float64[]

        for (terms, lo, hi, iseq) in local_cons[nid]
            a_row = Tuple{Int,Float64}[]   # coefficients on root (first-stage) variables
            b_row = Tuple{Int,Float64}[]   # coefficients on this node's own variables
            for (v, c) in terms
                ob = block_of(v)
                if ob == 0
                    push!(a_row, (col_of(v), c))
                elseif ob == nid
                    push!(b_row, (col_of(v), c))
                else
                    error("Constraint local to node $nid references block $ob")
                end
            end
            if iseq
                push!(eqA, a_row); push!(eqB, b_row); push!(eq_rhs, hi)
            else
                push!(iqC, a_row); push!(iqD, b_row); push!(iq_lo, lo); push!(iq_hi, hi)
            end
        end

        Bl_rows = Vector{Tuple{Int,Float64}}[
            [(col_of(v), c) for (v, c) in t if block_of(v) == nid] for (t, _) in link_eq]
        Dl_rows = Vector{Tuple{Int,Float64}}[
            [(col_of(v), c) for (v, c) in t if block_of(v) == nid] for (t, _, _) in link_ineq]

        return NodeData(
            num_col[nid], col_cost[nid], col_lower[nid], col_upper[nid],
            length(eq_rhs), eq_rhs,
            length(iq_lo),  iq_lo, iq_hi,
            build_csr(eqA), build_csr(eqB),
            build_csr(iqC), build_csr(iqD),
            build_csr(Bl_rows), build_csr(Dl_rows),
        )
    end

    root   = build_node(0)
    blocks = NodeData[build_node(id) for id in block_ids]

    return StructJuMPAllData(
        length(block_ids),
        length(link_eq),   [r[2] for r in link_eq],
        length(link_ineq), [r[2] for r in link_ineq], [r[3] for r in link_ineq],
        root, blocks,
    )
end

# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Callbacks
# ═══════════════════════════════════════════════════════════════════════════════

@inline function _store_csr(csr::CSR, krow::Ptr{Cint}, jcol::Ptr{Cint}, M::Ptr{Cdouble})
    for i in 1:length(csr.start)
        unsafe_store!(krow, csr.start[i], i)
    end
    for i in 1:csr_nnz(csr)
        unsafe_store!(jcol, csr.index[i], i)
        unsafe_store!(M,    csr.value[i], i)
    end
    Cint(0)
end

@inline _data(ptr) = unsafe_pointer_to_objref(ptr)::StructJuMPAllData

# ── Sizes ────────────────────────────────────────────────────────────────────
_sj_n(p, id, v)        = (unsafe_store!(v, Cint(_get_node(_data(p), id).num_col));  Cint(0))
_sj_my(p, id, v)       = (unsafe_store!(v, Cint(_get_node(_data(p), id).num_eq));   Cint(0))
_sj_mz(p, id, v)       = (unsafe_store!(v, Cint(_get_node(_data(p), id).num_ineq)); Cint(0))
_sj_myl(p, id, v)      = (unsafe_store!(v, Cint(_data(p).num_link_eq));             Cint(0))
_sj_mzl(p, id, v)      = (unsafe_store!(v, Cint(_data(p).num_link_ineq));           Cint(0))
_sj_zero_int(p, id, v) = (unsafe_store!(v, Cint(0)); Cint(0))

# ── Non-zero counts ──────────────────────────────────────────────────────────
_sj_nnzA(p, id, v)  = (unsafe_store!(v, Cint(csr_nnz(_get_node(_data(p), id).A)));  Cint(0))
_sj_nnzB(p, id, v)  = (unsafe_store!(v, Cint(csr_nnz(_get_node(_data(p), id).B)));  Cint(0))
_sj_nnzC(p, id, v)  = (unsafe_store!(v, Cint(csr_nnz(_get_node(_data(p), id).C)));  Cint(0))
_sj_nnzD(p, id, v)  = (unsafe_store!(v, Cint(csr_nnz(_get_node(_data(p), id).D)));  Cint(0))
_sj_nnzBl(p, id, v) = (unsafe_store!(v, Cint(csr_nnz(_get_node(_data(p), id).Bl))); Cint(0))
_sj_nnzDl(p, id, v) = (unsafe_store!(v, Cint(csr_nnz(_get_node(_data(p), id).Dl))); Cint(0))

# ── Matrices ─────────────────────────────────────────────────────────────────
_sj_mat_A(p, id, k, j, M)    = _store_csr(_get_node(_data(p), id).A,  k, j, M)
_sj_mat_B(p, id, k, j, M)    = _store_csr(_get_node(_data(p), id).B,  k, j, M)
_sj_mat_C(p, id, k, j, M)    = _store_csr(_get_node(_data(p), id).C,  k, j, M)
_sj_mat_D(p, id, k, j, M)    = _store_csr(_get_node(_data(p), id).D,  k, j, M)
_sj_mat_Bl(p, id, k, j, M)   = _store_csr(_get_node(_data(p), id).Bl, k, j, M)
_sj_mat_Dl(p, id, k, j, M)   = _store_csr(_get_node(_data(p), id).Dl, k, j, M)
_sj_zero_mat(p, id, k, j, M) = Cint(0)

# ── Vectors ──────────────────────────────────────────────────────────────────
function _sj_obj(p, id, vec, len)
    b = _get_node(_data(p), id)
    for i in 1:b.num_col; unsafe_store!(vec, b.col_cost[i], i); end
    Cint(0)
end
function _sj_eqrhs(p, id, vec, len)
    b = _get_node(_data(p), id)
    for i in 1:b.num_eq; unsafe_store!(vec, b.eq_rhs[i], i); end
    Cint(0)
end
function _sj_linkeqrhs(p, id, vec, len)
    d = _data(p)
    for i in 1:d.num_link_eq; unsafe_store!(vec, d.link_eq_rhs[i], i); end
    Cint(0)
end

# value vs active-indicator writers over a (lower, upper) pair
@inline _val_lo(lo) = (isfinite(lo) && lo > -1e30) ? lo  : 0.0
@inline _val_hi(hi) = (isfinite(hi) && hi <  1e30) ? hi  : 0.0
@inline _act_lo(lo) = (isfinite(lo) && lo > -1e30) ? 1.0 : 0.0
@inline _act_hi(hi) = (isfinite(hi) && hi <  1e30) ? 1.0 : 0.0

# local inequalities (clow / cupp / iclow / icupp)
function _sj_clow(p, id, vec, len)
    b = _get_node(_data(p), id)
    for i in 1:b.num_ineq; unsafe_store!(vec, _val_lo(b.ineq_lower[i]), i); end
    Cint(0)
end
function _sj_cupp(p, id, vec, len)
    b = _get_node(_data(p), id)
    for i in 1:b.num_ineq; unsafe_store!(vec, _val_hi(b.ineq_upper[i]), i); end
    Cint(0)
end
function _sj_iclow(p, id, vec, len)
    b = _get_node(_data(p), id)
    for i in 1:b.num_ineq; unsafe_store!(vec, _act_lo(b.ineq_lower[i]), i); end
    Cint(0)
end
function _sj_icupp(p, id, vec, len)
    b = _get_node(_data(p), id)
    for i in 1:b.num_ineq; unsafe_store!(vec, _act_hi(b.ineq_upper[i]), i); end
    Cint(0)
end

# linking inequalities (dllow / dlupp / idllow / idlupp) — global
function _sj_dllow(p, id, vec, len)
    d = _data(p)
    for i in 1:d.num_link_ineq; unsafe_store!(vec, _val_lo(d.link_ineq_lower[i]), i); end
    Cint(0)
end
function _sj_dlupp(p, id, vec, len)
    d = _data(p)
    for i in 1:d.num_link_ineq; unsafe_store!(vec, _val_hi(d.link_ineq_upper[i]), i); end
    Cint(0)
end
function _sj_idllow(p, id, vec, len)
    d = _data(p)
    for i in 1:d.num_link_ineq; unsafe_store!(vec, _act_lo(d.link_ineq_lower[i]), i); end
    Cint(0)
end
function _sj_idlupp(p, id, vec, len)
    d = _data(p)
    for i in 1:d.num_link_ineq; unsafe_store!(vec, _act_hi(d.link_ineq_upper[i]), i); end
    Cint(0)
end

# variable bounds (xlow / xupp / ixlow / ixupp)
function _sj_xlow(p, id, vec, len)
    b = _get_node(_data(p), id)
    for i in 1:b.num_col; unsafe_store!(vec, _val_lo(b.col_lower[i]), i); end
    Cint(0)
end
function _sj_xupp(p, id, vec, len)
    b = _get_node(_data(p), id)
    for i in 1:b.num_col; unsafe_store!(vec, _val_hi(b.col_upper[i]), i); end
    Cint(0)
end
function _sj_ixlow(p, id, vec, len)
    b = _get_node(_data(p), id)
    for i in 1:b.num_col; unsafe_store!(vec, _act_lo(b.col_lower[i]), i); end
    Cint(0)
end
function _sj_ixupp(p, id, vec, len)
    b = _get_node(_data(p), id)
    for i in 1:b.num_col; unsafe_store!(vec, _act_hi(b.col_upper[i]), i); end
    Cint(0)
end

# ── @cfunction pointers ──────────────────────────────────────────────────────
#
# IMPORTANT: these MUST be created at run time, not as module-level `const`s.
# `@cfunction` evaluated while the module is *precompiled* bakes a raw pointer
# into the cache image that is invalid in the running process and segfaults on
# the first call. Building them inside this function (invoked during the solve)
# yields valid, process-local pointers.
#
# Field order must match PipsNodeCallbacksRaw / PipsNodeCallbacks exactly:
#   n, my, myl, mz, mzl,
#   nnzQ, nnzA, nnzB, nnzBl, nnzC, nnzD, nnzDl,
#   Q, A, B, Bl, C, D, Dl,
#   c, b, bl,
#   clow, cupp, iclow, icupp,
#   dllow, dlupp, idllow, idlupp,
#   xlow, xupp, ixlow, ixupp,
#   ixtyp, objconst, user_data
function _make_sj_callbacks_raw(ud_ptr::Ptr{Cvoid})
    return PipsNodeCallbacksRaw(
        @cfunction(_sj_n,   Cint, (Ptr{Cvoid}, Cint, Ptr{Cint})),
        @cfunction(_sj_my,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cint})),
        @cfunction(_sj_myl, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint})),
        @cfunction(_sj_mz,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cint})),
        @cfunction(_sj_mzl, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint})),
        @cfunction(_sj_zero_int, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint})),   # nnzQ
        @cfunction(_sj_nnzA,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cint})),
        @cfunction(_sj_nnzB,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cint})),
        @cfunction(_sj_nnzBl, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint})),
        @cfunction(_sj_nnzC,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cint})),
        @cfunction(_sj_nnzD,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cint})),
        @cfunction(_sj_nnzDl, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint})),
        @cfunction(_sj_zero_mat, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble})),  # Q
        @cfunction(_sj_mat_A,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble})),
        @cfunction(_sj_mat_B,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble})),
        @cfunction(_sj_mat_Bl, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble})),
        @cfunction(_sj_mat_C,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble})),
        @cfunction(_sj_mat_D,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble})),
        @cfunction(_sj_mat_Dl, Cint, (Ptr{Cvoid}, Cint, Ptr{Cint}, Ptr{Cint}, Ptr{Cdouble})),
        @cfunction(_sj_obj,       Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        @cfunction(_sj_eqrhs,     Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        @cfunction(_sj_linkeqrhs, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        @cfunction(_sj_clow,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        @cfunction(_sj_cupp,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        @cfunction(_sj_iclow, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        @cfunction(_sj_icupp, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        @cfunction(_sj_dllow,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        @cfunction(_sj_dlupp,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        @cfunction(_sj_idllow, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        @cfunction(_sj_idlupp, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        @cfunction(_sj_xlow,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        @cfunction(_sj_xupp,  Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        @cfunction(_sj_ixlow, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        @cfunction(_sj_ixupp, Cint, (Ptr{Cvoid}, Cint, Ptr{Cdouble}, Cint)),
        C_NULL, C_NULL,                                      # ixtyp, objconst
        ud_ptr
    )
end

# ═══════════════════════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════════

"""
    solve_structured(m::StructuredModel; presolve=false, scaler="geometricmean")

Solves a StructJuMP model via PIPS-IPM++ callbacks. Returns a named tuple with
`objective`, `primal`, `dual_eq`, `dual_ineq`, `status`.
"""
function solve_structured(m::StructuredModel;
                           presolve::Bool=false,
                           scaler::String="geometricmean")

    data = extract_all(m)
    @info "Extracting StructJuMP model: $(data.num_blocks) blocks, " *
          "$(data.num_link_eq) linking eq, $(data.num_link_ineq) linking ineq"
    @info "  Root: $(data.root.num_col) vars, $(data.root.num_eq) eq, $(data.root.num_ineq) ineq"
    for (k, b) in enumerate(data.blocks)
        @info "  Block $k: $(b.num_col) vars, $(b.num_eq) eq, $(b.num_ineq) ineq"
    end
    @info "Creating PIPS tree ($(data.num_blocks) blocks)..."

    return _solve_assembled(data; presolve = presolve, scaler = scaler)
end

"""
    _solve_assembled(data::StructJuMPAllData; presolve=false, scaler="geometricmean")

Hands an already-assembled `StructJuMPAllData` to PIPS-IPM++ and returns a named
tuple `(objective, primal, dual_eq, dual_ineq, status)`. Shared by
`solve_structured` and the MOI `Optimizer`.
"""
function _solve_assembled(data::StructJuMPAllData;
                          presolve::Bool=false,
                          scaler::String="geometricmean")
    all_vec   = [data]
    ud_ptr    = Ptr{Cvoid}(pointer_from_objref(all_vec[1]))
    cb_raw    = _make_sj_callbacks_raw(ud_ptr)
    cb_vec    = [cb_raw]
    root_ref  = Ref(cb_vec[1])
    block_ref = Ref(cb_vec[1])

    set_option("PRESOLVE", presolve)
    !isempty(scaler) && set_option("SCALER", scaler)

    # GC.@preserve keeps the data and callback structs alive while PIPS holds
    # and dereferences these raw pointers during the solve.
    local objective, primal, dual_eq, dual_ineq, status
    GC.@preserve all_vec cb_vec root_ref block_ref begin
        tree = tree_create(
            data.num_blocks,
            Ptr{Cvoid}(pointer_from_objref(root_ref)),
            Ptr{Cvoid}(pointer_from_objref(block_ref))
        )
        solver = solver_create(tree)
        status    = solve(solver)
        objective = get_objective(solver)
        primal    = get_primal(solver)
        dual_eq   = get_dual_eq(solver)
        dual_ineq = get_dual_ineq(solver)
        solver_destroy(solver)
        tree_destroy(tree)
    end

    return (
        objective = objective,
        primal    = primal,
        dual_eq   = dual_eq,
        dual_ineq = dual_ineq,
        status    = status
    )
end
