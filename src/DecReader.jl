"""
    DecReader.jl

Read an `MPS` problem together with a `.dec` decomposition file (the SCIP/GCG
format) and build the PIPS-IPM++ bordered block structure directly in Julia —
no GAMS / `mps2gms` required.

A `.dec` file assigns each *constraint* (row) to a block or to the master:

```
PRESOLVED
0
NBLOCKS
2
BLOCK 0
c1
c2
BLOCK 1
c5
c6
MASTERCONSS
c9
```

Variables are derived from the matrix:
  * a variable appearing in the constraints of **two or more blocks** is a
    *linking* variable → PIPS root (first stage);
  * a variable confined to a single block belongs to that block;
  * `MASTERCONSS` become the linking rows (Bl / Dl).

The MPS file is parsed with `MathOptInterface.FileFormats.MPS`, so the full MPS
syntax (ROWS / COLUMNS / RHS / RANGES / BOUNDS) is supported for free.

# Usage
```julia
import PIPSIPMpp
result = PIPSIPMpp.solve_dec("model.mps", "model.dec")
println(result.objective)
```
"""

# ── .dec parser ───────────────────────────────────────────────────────────────

"""
    _parse_dec(path) -> (nblocks, block_of_con, master_cons)

`block_of_con` maps a constraint name to its 0-based `.dec` block; `master_cons`
is the set of master (linking) constraint names.
"""
function _parse_dec(path::AbstractString)
    nblocks = 0
    block_of_con = Dict{String,Int}()
    master_cons  = Set{String}()
    section  = :none
    curblock = -1
    for raw in eachline(path)
        line = strip(raw)
        isempty(line) && continue
        u = uppercase(line)

        if u == "PRESOLVED"
            section = :presolved; continue
        elseif u == "NBLOCKS"
            section = :nblocks; continue
        elseif u == "MASTERCONSS"
            section = :master; continue
        elseif (m = match(r"^BLOCK(?:CONSS)?\s+(\d+)$", u)) !== nothing
            section = :block; curblock = parse(Int, m.captures[1]); continue
        elseif (m = match(r"^(BLOCKVARS|MASTERVARS|LINKINGVARS)", u)) !== nothing
            section = :ignore; continue            # variable sections not needed (derived)
        end

        # data line for the current section
        if section == :nblocks
            nblocks = parse(Int, line)
        elseif section == :block
            block_of_con[line] = curblock
        elseif section == :master
            push!(master_cons, line)
        end
        # :presolved / :ignore data lines are skipped
    end
    return nblocks, block_of_con, master_cons
end

# ── MPS variable-bound helper ─────────────────────────────────────────────────

function _apply_var_bound!(lower, upper, col, s)
    if s isa MOI.EqualTo{Float64}
        lower[col] = s.value; upper[col] = s.value
    elseif s isa MOI.GreaterThan{Float64}
        lower[col] = s.lower
    elseif s isa MOI.LessThan{Float64}
        upper[col] = s.upper
    elseif s isa MOI.Interval{Float64}
        lower[col] = s.lower; upper[col] = s.upper
    end
    return
end

# ── Public: read MPS + .dec into the bordered structure ───────────────────────

"""
    read_dec(mps_path, dec_path) -> StructJuMPAllData

Parse an MPS problem and its `.dec` decomposition and assemble the PIPS-IPM++
bordered block structure (reusing `_assemble`).
"""
function read_dec(mps_path::AbstractString, dec_path::AbstractString)
    nblocks, block_of_con, master_cons = _parse_dec(dec_path)

    model = MOI.FileFormats.MPS.Model()
    MOI.read_from_file(model, mps_path)

    vis = MOI.get(model, MOI.ListOfVariableIndices())
    sort!(vis, by = v -> v.value)
    nvar = length(vis)
    vpos = Dict(v => i for (i, v) in enumerate(vis))     # global 1-based position

    # objective
    sense = MOI.get(model, MOI.ObjectiveSense())
    sgn   = (sense == MOI.MAX_SENSE) ? -1.0 : 1.0
    objcoef = zeros(Float64, nvar)
    if sense != MOI.FEASIBILITY_SENSE
        F    = MOI.get(model, MOI.ObjectiveFunctionType())
        objf = MOI.get(model, MOI.ObjectiveFunction{F}())
        if objf isa MOI.ScalarAffineFunction{Float64}
            for t in objf.terms
                objcoef[vpos[t.variable]] += t.coefficient
            end
        elseif objf isa MOI.VariableIndex
            objcoef[vpos[objf]] += 1.0
        end
    end

    # variable bounds (MPS default: 0 ≤ x), affine rows tagged with their name
    lower = zeros(Float64, nvar)
    upper = fill(Inf, nvar)
    affcons = Tuple{String,Vector{Tuple{MOI.VariableIndex,Float64}},Float64,Float64,Bool}[]
    for (F, S) in MOI.get(model, MOI.ListOfConstraintTypesPresent())
        for ci in MOI.get(model, MOI.ListOfConstraintIndices{F,S}())
            f = MOI.get(model, MOI.ConstraintFunction(), ci)
            s = MOI.get(model, MOI.ConstraintSet(), ci)
            if f isa MOI.VariableIndex
                _apply_var_bound!(lower, upper, vpos[f], s)
            elseif f isa MOI.ScalarAffineFunction{Float64}
                name = MOI.get(model, MOI.ConstraintName(), ci)
                lo, hi, iseq = _row_bounds(s, f.constant)
                terms = Tuple{MOI.VariableIndex,Float64}[(t.variable, t.coefficient) for t in f.terms]
                push!(affcons, (name, terms, lo, hi, iseq))
            end
        end
    end

    # constraint name -> node:  ≥1 = block, 0 = master(linking), -1 = unassigned
    function con_node(name)
        haskey(block_of_con, name) && return block_of_con[name] + 1
        (name in master_cons)      && return 0
        return -1
    end

    # variable -> block: blocks touched by its block-local (non-master) constraints
    touched = Dict{MOI.VariableIndex,Set{Int}}(v => Set{Int}() for v in vis)
    for (name, terms, _, _, _) in affcons
        node = con_node(name)
        node >= 1 || continue
        for (v, _) in terms
            push!(touched[v], node)
        end
    end
    varblock = Dict{MOI.VariableIndex,Int}()
    for v in vis
        varblock[v] = length(touched[v]) == 1 ? first(touched[v]) : 0   # 0 = root
    end

    # per-node columns / cost / bounds
    block_ids = collect(1:nblocks)
    node_ids  = vcat(0, block_ids)
    node_vars = Dict(n => MOI.VariableIndex[] for n in node_ids)
    for v in vis
        push!(node_vars[varblock[v]], v)
    end
    colof   = Dict{MOI.VariableIndex,Int}()
    num_col = Dict{Int,Int}()
    col_cost = Dict{Int,Vector{Float64}}()
    col_low  = Dict{Int,Vector{Float64}}()
    col_upp  = Dict{Int,Vector{Float64}}()
    for n in node_ids
        vs = node_vars[n]; k = length(vs)
        c = zeros(Float64, k); lo = fill(-Inf, k); up = fill(Inf, k)
        for (i, v) in enumerate(vs)
            colof[v] = i - 1
            c[i]  = sgn * objcoef[vpos[v]]
            lo[i] = lower[vpos[v]]
            up[i] = upper[vpos[v]]
        end
        num_col[n] = k; col_cost[n] = c; col_low[n] = lo; col_upp[n] = up
    end

    block_of(v) = varblock[v]
    col_of(v)   = colof[v]

    # local / linking constraints
    local_cons = Dict{Int,Vector{Any}}(n => [] for n in node_ids)
    link_cons  = Any[]
    for (name, terms, lo, hi, iseq) in affcons
        node = con_node(name)
        if node >= 1
            push!(local_cons[node], (terms, lo, hi, iseq))
        else                                  # master or unassigned → linking row
            push!(link_cons, (terms, lo, hi, iseq))
        end
    end

    return _assemble(block_ids, num_col, col_cost, col_low, col_upp,
                     block_of, col_of, local_cons, link_cons)
end

"""
    solve_dec(mps_path, dec_path; presolve=false, scaler="geometricmean")

Read an MPS + `.dec` pair and solve it with PIPS-IPM++. Returns a named tuple
`(objective, primal, dual_eq, dual_ineq, status)`.
"""
function solve_dec(mps_path::AbstractString, dec_path::AbstractString;
                   presolve::Bool=false, scaler::String="geometricmean")
    data = read_dec(mps_path, dec_path)
    @info "Read MPS+DEC: $(data.num_blocks) blocks, root $(data.root.num_col) vars, " *
          "$(data.num_link_eq) linking eq, $(data.num_link_ineq) linking ineq"
    return _solve_assembled(data; presolve = presolve, scaler = scaler)
end
