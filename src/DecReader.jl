"""
    DecReader.jl

Read an `MPS` problem together with a `.dec` decomposition file (the SCIP/GCG
format) and build the PIPS-IPM++ bordered block structure directly in Julia —
no GAMS / `mps2gms` required.

Two `.dec` conventions are supported and **auto-detected**:

  * **Constraint mode** (`BLOCK`/`BLOCKCONSS` + `MASTERCONSS`): the `.dec`
    assigns each *constraint* (row) to a block or to the master; variables are
    derived from the matrix (the original SCIP/GCG convention).

  * **Variable mode** (`BLOCKVARS` + `LINKINGVARS`): the `.dec` assigns each
    *variable* (column) to a block or to the first stage; the constraint side is
    induced by propagation. This is the convention emitted by Pyomo/PIPS tooling
    (e.g. `pips.write_dec`).

Constraint mode `.dec`:

```
PRESOLVED
0
NBLOCKS
2
BLOCK 0
c1
c2
MASTERCONSS
c9
```

Variable mode `.dec`:

```
PRESOLVED
0
NBLOCKS
2
BLOCKVARS 1
x1
x2
LINKINGVARS
cap
```

In both cases:
  * a variable confined to a single block belongs to that block;
  * a variable shared by two or more blocks is a *linking* variable → PIPS root
    (first stage);
  * a constraint touching a single block (plus root) is local to that block;
  * a constraint touching two or more blocks becomes a linking row (Bl / Dl).

The MPS file is parsed with `MathOptInterface.FileFormats.MPS`, so the full MPS
syntax (ROWS / COLUMNS / RHS / RANGES / BOUNDS) is supported for free.

# Usage
```julia
import PIPSIPMpp
result = PIPSIPMpp.solve_dec("model.mps", "model.dec")   # mode auto-detected
println(result.objective)
```
"""

# ── .dec mode detection ───────────────────────────────────────────────────────

"""
    _detect_dec_mode(path) -> :variable | :constraint

Scan the `.dec` for the first section keyword that reveals its convention.
`BLOCKVARS`/`LINKINGVARS`/`MASTERVARS` → variable mode; `BLOCKCONSS`/`BLOCK n`/
`MASTERCONSS` → constraint mode. Defaults to constraint mode if undecidable.
"""
function _detect_dec_mode(path::AbstractString)
    for raw in eachline(path)
        line = strip(raw)
        (isempty(line) || startswith(line, "*")) && continue
        u = uppercase(line)
        (startswith(u, "BLOCKVARS") || startswith(u, "LINKINGVARS") ||
            startswith(u, "MASTERVARS")) && return :variable
        (startswith(u, "BLOCKCONSS") || u == "MASTERCONSS" ||
            match(r"^BLOCK\s+\d+$", u) !== nothing) && return :constraint
    end
    return :constraint
end

# ── .dec parsers ──────────────────────────────────────────────────────────────

"""
    _parse_dec(path) -> (nblocks, block_of_con, master_cons)

Constraint-mode parser. `block_of_con` maps a constraint name to its 0-based
`.dec` block; `master_cons` is the set of master (linking) constraint names.
"""
function _parse_dec(path::AbstractString)
    nblocks = 0
    block_of_con = Dict{String,Int}()
    master_cons  = Set{String}()
    section  = :none
    curblock = -1
    for raw in eachline(path)
        line = strip(raw)
        (isempty(line) || startswith(line, "*")) && continue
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

"""
    _parse_dec_vars(path) -> (var_label, linking_vars)

Variable-mode parser. `var_label` maps a variable name to its raw `BLOCKVARS`
label; `linking_vars` is the set of `LINKINGVARS`/`MASTERVARS` (first-stage)
variable names. The raw labels are renumbered to consecutive PIPS block ids by
the caller.
"""
function _parse_dec_vars(path::AbstractString)
    var_label    = Dict{String,Int}()
    linking_vars = Set{String}()
    section  = :none
    curblock = -1
    for raw in eachline(path)
        line = strip(raw)
        (isempty(line) || startswith(line, "*")) && continue
        u = uppercase(line)

        if u == "PRESOLVED"
            section = :presolved; continue
        elseif u == "NBLOCKS"
            section = :nblocks; continue
        elseif (m = match(r"^BLOCKVARS\s+(\d+)$", u)) !== nothing
            section = :blockvars; curblock = parse(Int, m.captures[1]); continue
        elseif u == "LINKINGVARS" || u == "MASTERVARS"
            section = :linking; continue
        elseif (m = match(r"^(BLOCK|BLOCKCONSS|MASTERCONSS)", u)) !== nothing
            section = :ignore; continue            # constraint sections not needed (induced)
        end

        if section == :blockvars
            var_label[line] = curblock
        elseif section == :linking
            push!(linking_vars, line)
        end
        # :presolved / :nblocks / :ignore data lines are skipped
    end
    return var_label, linking_vars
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

# ── MPS reader (shared by both modes) ─────────────────────────────────────────

"""
    _read_mps(mps_path) -> NamedTuple

Parse an MPS file into the pieces both decomposition modes need: the variable
list `vis` (sorted), the position map `vpos`, the variable-name map `vi2name`,
the objective sign `sgn` and coefficients `objcoef`, variable bounds
`lower`/`upper`, and the affine rows `affcons` as
`(name, terms, lo, hi, iseq)` with `terms :: Vector{(VariableIndex, coef)}`.
"""
function _read_mps(mps_path::AbstractString)
    model = MOI.FileFormats.MPS.Model()
    MOI.read_from_file(model, mps_path)

    vis = MOI.get(model, MOI.ListOfVariableIndices())
    sort!(vis, by = v -> v.value)
    nvar = length(vis)
    vpos = Dict(v => i for (i, v) in enumerate(vis))         # global 1-based position
    vi2name = Dict(v => MOI.get(model, MOI.VariableName(), v) for v in vis)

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

    return (; vis, vpos, vi2name, sgn, objcoef, lower, upper, affcons)
end

# ── Mode decoders: produce (varblock, block_ids, con_owner) ───────────────────
#
# `varblock`  : Dict{VariableIndex,Int}   final PIPS node id (0 = root, k ≥ 1 = block)
# `block_ids` : Vector{Int}               the PIPS block ids (1..K)
# `con_owner` : (name, terms) -> Int | :link
#                 Int  k ≥ 1 → constraint local to block k
#                 Int  0     → constraint local to the root (first stage)
#                 :link      → global linking row

function _decode_constraint_mode(dec_path::AbstractString, mps)
    nblocks, block_of_con, _ = _parse_dec(dec_path)

    # A constraint goes to its assigned block (1-based here); master / unassigned
    # rows become linking. Variable ownership is then induced by propagation.
    con_owner(name, terms) =
        haskey(block_of_con, name) ? block_of_con[name] + 1 : :link

    touched = Dict{MOI.VariableIndex,Set{Int}}(v => Set{Int}() for v in mps.vis)
    for (name, terms, _, _, _) in mps.affcons
        o = con_owner(name, terms)
        o isa Int || continue
        for (v, _) in terms
            push!(touched[v], o)
        end
    end
    varblock = Dict{MOI.VariableIndex,Int}()
    for v in mps.vis
        varblock[v] = length(touched[v]) == 1 ? first(touched[v]) : 0   # 0 = root
    end

    return varblock, collect(1:nblocks), con_owner
end

function _decode_variable_mode(dec_path::AbstractString, mps)
    var_label, linking_vars = _parse_dec_vars(dec_path)

    # Renumber the raw BLOCKVARS labels to consecutive PIPS block ids 1..K.
    labels   = sort(unique(values(var_label)))
    labelmap = Dict(L => k for (k, L) in enumerate(labels))

    varblock = Dict{MOI.VariableIndex,Int}()
    matched  = 0
    for v in mps.vis
        nm = mps.vi2name[v]
        if haskey(var_label, nm) && !(nm in linking_vars)
            varblock[v] = labelmap[var_label[nm]]
            matched += 1
        else
            varblock[v] = 0                       # LINKINGVARS or unlisted → root
        end
    end
    if matched == 0
        @warn "Variable-mode .dec matched 0 variables against the MPS — check that \
               the MPS was written with symbolic names matching the .dec."
    end

    # A constraint is local to a block iff all its non-root variables live in that
    # single block; it is a linking row iff its variables span two or more blocks.
    function con_owner(name, terms)
        bs = unique(Int[varblock[v] for (v, _) in terms if varblock[v] != 0])
        isempty(bs)        && return 0            # only first-stage variables
        length(bs) == 1    && return bs[1]
        return :link
    end

    return varblock, collect(1:length(labels)), con_owner
end

# ── Shared assembly tail ──────────────────────────────────────────────────────

function _assemble_dec(mps, varblock, block_ids, con_owner)
    node_ids  = vcat(0, block_ids)
    node_vars = Dict(n => MOI.VariableIndex[] for n in node_ids)
    for v in mps.vis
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
            c[i]  = mps.sgn * mps.objcoef[mps.vpos[v]]
            lo[i] = mps.lower[mps.vpos[v]]
            up[i] = mps.upper[mps.vpos[v]]
        end
        num_col[n] = k; col_cost[n] = c; col_low[n] = lo; col_upp[n] = up
    end

    block_of(v) = varblock[v]
    col_of(v)   = colof[v]

    local_cons = Dict{Int,Vector{Any}}(n => [] for n in node_ids)
    link_cons  = Any[]
    for (name, terms, lo, hi, iseq) in mps.affcons
        o = con_owner(name, terms)
        if o === :link
            push!(link_cons, (terms, lo, hi, iseq))
        else
            push!(local_cons[o], (terms, lo, hi, iseq))
        end
    end

    return _assemble(block_ids, num_col, col_cost, col_low, col_upp,
                     block_of, col_of, local_cons, link_cons)
end

# ── Public: read MPS + .dec into the bordered structure ───────────────────────

"""
    read_dec(mps_path, dec_path) -> StructJuMPAllData

Parse an MPS problem and its `.dec` decomposition (mode auto-detected) and
assemble the PIPS-IPM++ bordered block structure (reusing `_assemble`).
"""
function read_dec(mps_path::AbstractString, dec_path::AbstractString)
    mode = _detect_dec_mode(dec_path)
    mps  = _read_mps(mps_path)
    varblock, block_ids, con_owner = mode == :variable ?
        _decode_variable_mode(dec_path, mps) :
        _decode_constraint_mode(dec_path, mps)
    return _assemble_dec(mps, varblock, block_ids, con_owner)
end

"""
    solve_dec(mps_path, dec_path; presolve=false, scaler="geometricmean")

Read an MPS + `.dec` pair (mode auto-detected) and solve it with PIPS-IPM++.
Returns a named tuple `(objective, primal, dual_eq, dual_ineq, status)`.
"""
function solve_dec(mps_path::AbstractString, dec_path::AbstractString;
                   presolve::Bool=false, scaler::String="geometricmean")
    data = read_dec(mps_path, dec_path)
    @info "Read MPS+DEC [$(_detect_dec_mode(dec_path)) mode]: $(data.num_blocks) blocks, " *
          "root $(data.root.num_col) vars, " *
          "$(data.num_link_eq) linking eq, $(data.num_link_ineq) linking ineq"
    return _solve_assembled(data; presolve = presolve, scaler = scaler)
end
