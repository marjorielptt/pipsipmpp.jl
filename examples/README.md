# Scalable block-structured test instances

These instances exercise the `.dec` reader (`PIPSIPMpp.solve_dec`) and let you
demonstrate **PIPS-IPM++ distributed scalability** on a cluster such as JURECA.

## The problem

A capacity-expansion-style LP with a *clean* bordered block-diagonal structure:

- **root / first stage** — one shared capacity variable `cap`;
- **block `k`** (`k = 1..N`) — owns `gen_k` (generation) and `unmet_k` (unserved
  demand), with
  - a local **balance** equality  `gen_k + unmet_k = demand_k`,
  - a local **capacity** inequality `gen_k - cap ≤ 0` (couples block `k` to `cap`);
- **one global linking row** — a budget `Σ_k gen_k ≤ 0.8 · Σ_k demand_k`.

Each block is independent except for the single linking row and the shared
first-stage variable — the ideal arrow structure for PIPS. This is exactly what
makes it a good scalability benchmark: the work parallelises across blocks, so
adding MPI ranks should reduce wall-clock roughly proportionally.

The `.dec` is **variable-mode** (`BLOCKVARS` / `LINKINGVARS`), the convention
Pyomo/PIPS tooling emits; `DecReader` auto-detects it.

## Files

- `block_lp_3.mps` / `block_lp_3.dec` — tiny 3-block instance, optimal **1238.4**
  (used by `test/test_dec_varmode.jl`).
- `gen_block_lp.jl` — generator for arbitrary `N`.

## Generate a large instance

```bash
julia gen_block_lp.jl 1000 block_lp_1000     # 1000 blocks, 2001 vars, 1 linking row
```

The generator prints the expected optimal objective so any run can be validated.

## Solve locally (shared memory)

```bash
mpirun -n 4 julia --project=. -e '
    import PIPSIPMpp
    r = PIPSIPMpp.solve_dec("block_lp_1000.mps", "block_lp_1000.dec")
    println("objective = ", r.objective)'
```

## Solve on JURECA (distributed memory)

```bash
# build PIPS-IPM++ + the C interface, then point the wrapper at the .so:
export PIPS_LIB_PATH=/path/to/libPIPSIPMCInterface.so

srun -n 64 julia --project=. -e '
    import PIPSIPMpp
    r = PIPSIPMpp.solve_dec("block_lp_1000.mps", "block_lp_1000.dec")
    println("objective = ", r.objective, "  status = ", r.status)'
```

Scaling study: generate one large instance, then rerun the same `srun` with
`-n 16, 32, 64, 128 …` and compare wall-clock — the linking row count stays at 1,
so the per-rank work shrinks as ranks grow.
