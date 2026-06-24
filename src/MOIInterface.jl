"""
    MOIInterface.jl

A MathOptInterface optimizer exposing PIPS-IPM++ as a (point-1) drop-in solver:

```julia
using JuMP
import PIPSIPMpp

model = Model(PIPSIPMpp.Optimizer)
@variable(model, x[1:2] >= 0)
@variable(model, y[1:2] >= 0)
set_attribute.(y, Ref(PIPSIPMpp.VariableBlock()), 1)   # assign y to block 1
@constraint(model, 2x[1] + y[1] == 3)
@objective(model, Min, 2x[1] + 2x[2] + 2y[1] + 2y[2])
optimize!(model)
value.(x)
```

Scope (point 1):
  * Linear programs only (no quadratic objective).
  * Block structure declared **explicitly** through the `VariableBlock` attribute
    (0 = root / first-stage, k = block k). Automatic structure detection is a
    separate effort (`pipstools`).
  * Constraints are routed automatically: a constraint touching a single block
    (plus root) is local to that block; one touching ≥2 blocks is a linking row.
  * Still launched under `mpirun -n N julia …`; in-process MPI spawning is out
    of scope here.

Reuses `_assemble` / `_solve_assembled` from StructJuMPInterface.jl.
"""

const MOIU = MOI.Utilities

# Variable attribute carrying the block id (0 = root/first-stage, k = block k).
struct VariableBlock <: MOI.AbstractVariableAttribute end

# Optional constraint attribute pinning a constraint to a node (0 = root, k = block k),
# overriding the automatic touched-blocks classification. Needed to reproduce a
# reference structure exactly — e.g. a constraint on root variables only that must
# nonetheless belong to a block (matEqStage1 id=k in callbackExample.cpp).
struct ConstraintBlock <: MOI.AbstractConstraintAttribute end

# Optional constraint attribute listing variables to include with coefficient 0
# (a structural zero in the sparse matrix). JuMP/MOI prune exact-zero coefficients,
# so this is the way to reproduce a reference sparsity pattern bit-for-bit — e.g.
# the `0*z0` entry of matEqStage2 id=2 in callbackExample.cpp, which determines the
# (non-unique) dual of the redundant block-2 equality. Value: a Vector of variables.
struct ConstraintZeroPad <: MOI.AbstractConstraintAttribute end

const _SCALAR_SETS = Union{
    MOI.EqualTo{Float64}, MOI.LessThan{Float64},
    MOI.GreaterThan{Float64}, MOI.Interval{Float64},
}

mutable struct Optimizer <: MOI.AbstractOptimizer
    # captured problem
    vars       :: Vector{MOI.VariableIndex}
    var_block  :: Dict{MOI.VariableIndex,Int}
    var_lower  :: Dict{MOI.VariableIndex,Float64}
    var_upper  :: Dict{MOI.VariableIndex,Float64}
    obj_terms  :: Dict{MOI.VariableIndex,Float64}
    obj_const  :: Float64
    sense      :: MOI.OptimizationSense
    aff_cons   :: Vector{Any}   # (terms::Vector{(VariableIndex,Float64)}, lo, hi, iseq, owner)
    # solution
    primal     :: Dict{MOI.VariableIndex,Float64}
    obj_value  :: Float64
    status     :: Cint
    # raw PIPS solution vectors (full on rank 0, empty on other ranks)
    primal_vec :: Vector{Float64}
    dual_eq    :: Vector{Float64}
    dual_ineq  :: Vector{Float64}
    # options
    silent     :: Bool
    presolve   :: Bool
    scaler     :: String
    options    :: Dict{String,Any}
end

Optimizer() = Optimizer(
    MOI.VariableIndex[], Dict{MOI.VariableIndex,Int}(),
    Dict{MOI.VariableIndex,Float64}(), Dict{MOI.VariableIndex,Float64}(),
    Dict{MOI.VariableIndex,Float64}(), 0.0, MOI.MIN_SENSE, Any[],
    Dict{MOI.VariableIndex,Float64}(), NaN, PIPS_DID_NOT_RUN,
    Float64[], Float64[], Float64[],
    false, false, "geometricmean", Dict{String,Any}(),
)

MOI.get(::Optimizer, ::MOI.SolverName) = "PIPS-IPM++"

function MOI.is_empty(o::Optimizer)
    isempty(o.vars) && isempty(o.aff_cons) && isempty(o.obj_terms)
end

function MOI.empty!(o::Optimizer)
    empty!(o.vars); empty!(o.var_block); empty!(o.var_lower); empty!(o.var_upper)
    empty!(o.obj_terms); o.obj_const = 0.0; o.sense = MOI.MIN_SENSE
    empty!(o.aff_cons); empty!(o.primal); o.obj_value = NaN
    o.primal_vec = Float64[]; o.dual_eq = Float64[]; o.dual_ineq = Float64[]
    o.status = PIPS_DID_NOT_RUN
    return
end

# ── Supported features ───────────────────────────────────────────────────────
MOI.supports(::Optimizer, ::MOI.ObjectiveSense) = true
MOI.supports(::Optimizer, ::MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}) = true
MOI.supports(::Optimizer, ::MOI.ObjectiveFunction{MOI.VariableIndex}) = true
MOI.supports(::Optimizer, ::VariableBlock, ::Type{MOI.VariableIndex}) = true
MOI.supports(::Optimizer, ::ConstraintBlock, ::Type{<:MOI.ConstraintIndex}) = true
MOI.supports(::Optimizer, ::ConstraintZeroPad, ::Type{<:MOI.ConstraintIndex}) = true
MOI.supports_constraint(::Optimizer, ::Type{MOI.ScalarAffineFunction{Float64}}, ::Type{<:_SCALAR_SETS}) = true
MOI.supports_constraint(::Optimizer, ::Type{MOI.VariableIndex}, ::Type{<:_SCALAR_SETS}) = true

MOI.supports(::Optimizer, ::MOI.Silent) = true
MOI.get(o::Optimizer, ::MOI.Silent) = o.silent
MOI.set(o::Optimizer, ::MOI.Silent, v::Bool) = (o.silent = v)

MOI.supports(::Optimizer, ::MOI.RawOptimizerAttribute) = true
function MOI.set(o::Optimizer, attr::MOI.RawOptimizerAttribute, v)
    if attr.name == "PRESOLVE"
        o.presolve = Bool(v)
    elseif attr.name == "SCALER"
        o.scaler = String(v)
    else
        # e.g. "blocks", "cpus" — accepted but require an MPI launch (out of scope)
        o.options[attr.name] = v
    end
    return
end
MOI.get(o::Optimizer, attr::MOI.RawOptimizerAttribute) = get(o.options, attr.name, nothing)

# ── Set decoding (no constant; affine subtracts the function constant later) ──
_set_bounds(s::MOI.EqualTo{Float64})    = (s.value, s.value, true)
_set_bounds(s::MOI.LessThan{Float64})   = (-Inf, s.upper, false)
_set_bounds(s::MOI.GreaterThan{Float64})= (s.lower, Inf, false)
_set_bounds(s::MOI.Interval{Float64})   = (s.lower, s.upper, false)

function _block_attr(src, vi)
    try
        b = MOI.get(src, VariableBlock(), vi)
        return b === nothing ? 0 : Int(b)
    catch
        return 0
    end
end

# Optional per-constraint block pin (nothing = auto-classify by touched blocks).
function _cblock_attr(src, ci)
    try
        b = MOI.get(src, ConstraintBlock(), ci)
        return b === nothing ? nothing : Int(b)
    catch
        return nothing
    end
end

# Optional per-constraint structural-zero variables (Vector{MOI.VariableIndex}).
function _czeropad_attr(src, ci)
    try
        p = MOI.get(src, ConstraintZeroPad(), ci)
        return p === nothing ? MOI.VariableIndex[] : collect(MOI.VariableIndex, p)
    catch
        return MOI.VariableIndex[]
    end
end

# ── copy_to: read the flat model + the block annotation ───────────────────────
function MOI.copy_to(dest::Optimizer, src::MOI.ModelLike)
    MOI.empty!(dest)
    idxmap = MOIU.IndexMap()
    for vi in MOI.get(src, MOI.ListOfVariableIndices())
        idxmap[vi] = vi
        push!(dest.vars, vi)
        dest.var_lower[vi] = -Inf
        dest.var_upper[vi] =  Inf
        dest.var_block[vi] = _block_attr(src, vi)
    end

    if MOI.get(src, MOI.ObjectiveSense()) != MOI.FEASIBILITY_SENSE
        dest.sense = MOI.get(src, MOI.ObjectiveSense())
        F = MOI.get(src, MOI.ObjectiveFunctionType())
        _ingest_objective(dest, MOI.get(src, MOI.ObjectiveFunction{F}()))
    end

    for (F, S) in MOI.get(src, MOI.ListOfConstraintTypesPresent())
        for ci in MOI.get(src, MOI.ListOfConstraintIndices{F,S}())
            idxmap[ci] = ci
            f = MOI.get(src, MOI.ConstraintFunction(), ci)
            s = MOI.get(src, MOI.ConstraintSet(), ci)
            if f isa MOI.ScalarAffineFunction{Float64}
                lo, hi, iseq = _set_bounds(s)
                terms = Tuple{MOI.VariableIndex,Float64}[(t.variable, t.coefficient) for t in f.terms]
                for v in _czeropad_attr(src, ci)   # restore pruned structural zeros
                    push!(terms, (v, 0.0))
                end
                push!(dest.aff_cons,
                      (terms, lo - f.constant, hi - f.constant, iseq, _cblock_attr(src, ci)))
            else
                _ingest_constraint(dest, f, s)   # variable bound
            end
        end
    end
    return idxmap
end

_ingest_objective(o::Optimizer, f::MOI.VariableIndex) = (o.obj_terms[f] = 1.0)
function _ingest_objective(o::Optimizer, f::MOI.ScalarAffineFunction{Float64})
    for t in f.terms
        o.obj_terms[t.variable] = get(o.obj_terms, t.variable, 0.0) + t.coefficient
    end
    o.obj_const = f.constant
    return
end

function _ingest_constraint(o::Optimizer, f::MOI.VariableIndex, s)
    lo, hi, iseq = _set_bounds(s)
    if iseq
        o.var_lower[f] = lo; o.var_upper[f] = hi
    else
        isfinite(lo) && (o.var_lower[f] = lo)
        isfinite(hi) && (o.var_upper[f] = hi)
    end
    return
end

# ── Build the bordered structure from the flat model + annotation ─────────────
function _assemble_from_moi(o::Optimizer)
    block_ids = sort(unique(b for b in values(o.var_block) if b != 0))
    node_ids  = vcat(0, block_ids)
    sgn = (o.sense == MOI.MAX_SENSE) ? -1.0 : 1.0

    node_vars = Dict{Int,Vector{MOI.VariableIndex}}(nid => MOI.VariableIndex[] for nid in node_ids)
    for vi in o.vars
        push!(node_vars[o.var_block[vi]], vi)
    end

    colof    = Dict{MOI.VariableIndex,Int}()
    num_col  = Dict{Int,Int}()
    col_cost = Dict{Int,Vector{Float64}}()
    col_low  = Dict{Int,Vector{Float64}}()
    col_upp  = Dict{Int,Vector{Float64}}()
    for nid in node_ids
        vs = node_vars[nid]
        n  = length(vs)
        c  = zeros(Float64, n); lo = fill(-Inf, n); up = fill(Inf, n)
        for (i, vi) in enumerate(vs)
            colof[vi] = i - 1
            c[i]  = sgn * get(o.obj_terms, vi, 0.0)
            lo[i] = o.var_lower[vi]
            up[i] = o.var_upper[vi]
        end
        num_col[nid] = n; col_cost[nid] = c; col_low[nid] = lo; col_upp[nid] = up
    end

    block_of(vi) = o.var_block[vi]
    col_of(vi)   = colof[vi]

    local_cons = Dict{Int,Vector{Any}}(nid => [] for nid in node_ids)
    link_cons  = Any[]
    for (terms, lo, hi, iseq, owner) in o.aff_cons
        if owner !== nothing
            # explicit pin (ConstraintBlock)
            haskey(local_cons, owner) ||
                error("Constraint pinned to block $owner, which has no variables")
            push!(local_cons[owner], (terms, lo, hi, iseq))
            continue
        end
        touched = unique(Int[o.var_block[v] for (v, _) in terms if o.var_block[v] != 0])
        if length(touched) <= 1
            push!(local_cons[isempty(touched) ? 0 : touched[1]], (terms, lo, hi, iseq))
        else
            push!(link_cons, (terms, lo, hi, iseq))
        end
    end

    data = _assemble(block_ids, num_col, col_cost, col_low, col_upp,
                     block_of, col_of, local_cons, link_cons)

    # Global primal order PIPS gathers: node-major (0, blocks…), local-column order.
    gtable = Dict{Tuple{Int,Int},Int}()
    g = 1
    for nid in node_ids, col in 0:(num_col[nid] - 1)
        gtable[(nid, col)] = g
        g += 1
    end
    return data, gtable, colof
end

# ── Solve ─────────────────────────────────────────────────────────────────────
function MOI.optimize!(o::Optimizer)
    data, gtable, colof = _assemble_from_moi(o)
    # Forward generic PIPS options set via set_attribute(model, "NAME", value).
    # Dispatch by Julia type: Bool→bool, Integer→int, Float64→double, String→string.
    # "blocks"/"cpus" are MPI-launch hints, not PIPS options, so they are skipped.
    for (name, val) in o.options
        name in ("blocks", "cpus") && continue
        set_option(name, val)
    end
    res = _solve_assembled(data; presolve = o.presolve, scaler = o.scaler)
    sgn = (o.sense == MOI.MAX_SENSE) ? -1.0 : 1.0
    o.status    = res.status
    o.obj_value = sgn * res.objective + o.obj_const
    o.primal_vec = res.primal
    o.dual_eq    = res.dual_eq
    o.dual_ineq  = res.dual_ineq
    empty!(o.primal)
    # PIPS gathers the full primal only on rank 0; other ranks get an empty vector.
    if !isempty(res.primal)
        for vi in o.vars
            o.primal[vi] = res.primal[gtable[(o.var_block[vi], colof[vi])]]
        end
    end
    return
end

"""
    raw_solution(o::Optimizer) -> NamedTuple

Raw PIPS-IPM++ solution vectors behind the MOI optimizer, in PIPS's own ordering
(node-major). Useful to print primal/dual vectors as in the callback tests. Pass
the inner optimizer, e.g. `raw_solution(unsafe_backend(model))`. On MPI ranks
other than 0 the vectors are empty (PIPS gathers them on rank 0 only).
"""
raw_solution(o::Optimizer) = (
    objective = o.obj_value,
    primal    = o.primal_vec,
    dual_eq   = o.dual_eq,
    dual_ineq = o.dual_ineq,
    status    = o.status,
)

# ── Result queries ────────────────────────────────────────────────────────────
MOI.get(o::Optimizer, ::MOI.RawStatusString) = status_to_string(o.status)
MOI.get(o::Optimizer, ::MOI.ResultCount) = isempty(o.primal) ? 0 : 1

function MOI.get(o::Optimizer, ::MOI.TerminationStatus)
    isempty(o.primal)            && return MOI.OPTIMIZE_NOT_CALLED
    o.status == PIPS_OPTIMAL     && return MOI.OPTIMAL
    o.status == PIPS_DID_NOT_RUN && return MOI.OPTIMAL        # solved in presolve
    o.status == PIPS_INFEASIBLE  && return MOI.INFEASIBLE
    o.status == PIPS_UNBOUNDED   && return MOI.DUAL_INFEASIBLE
    return MOI.OTHER_ERROR
end

function MOI.get(o::Optimizer, attr::MOI.PrimalStatus)
    (attr.result_index == 1 && !isempty(o.primal)) ? MOI.FEASIBLE_POINT : MOI.NO_SOLUTION
end
MOI.get(::Optimizer, ::MOI.DualStatus) = MOI.NO_SOLUTION

function MOI.get(o::Optimizer, attr::MOI.ObjectiveValue)
    MOI.check_result_index_bounds(o, attr)
    return o.obj_value
end

function MOI.get(o::Optimizer, attr::MOI.VariablePrimal, vi::MOI.VariableIndex)
    MOI.check_result_index_bounds(o, attr)
    return o.primal[vi]
end
