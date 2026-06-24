"""
    PIPSIPMpp

Julia wrapper for the PIPS-IPM++ parallel interior-point solver,
via the C API defined in PIPSIPMCInterface.h.

MVP: callback-based interface only.
     Mirrors the workflow of test_pips_c_api.c in pure Julia.

# Usage
```julia
using MPI
import PIPSIPMpp

MPI.Init()

# 1. Build callbacks (see test/ for a complete example)
# 2. Create tree
tree = PIPSIPMpp.tree_create(2, root_cb_ptr, block_cb_ptr)
# 3. Create solver and set options
solver = PIPSIPMpp.solver_create(tree)
PIPSIPMpp.set_option("PRESOLVE", false)
PIPSIPMpp.set_option("SCALER", "geometricmean")
# 4. Solve
status = PIPSIPMpp.solve(solver)
# 5. Get results
obj    = PIPSIPMpp.get_objective(solver)
primal = PIPSIPMpp.get_primal(solver)
# 6. Cleanup
PIPSIPMpp.solver_destroy(solver)
PIPSIPMpp.tree_destroy(tree)

MPI.Finalize()
```
"""
module PIPSIPMpp

using Libdl
using MPI

# ── Load C library ─────────────────────────────────────────────────────────────

const _libpips_path = Ref{String}("")

function __init__()
    lib = get(ENV, "PIPS_LIB_PATH", "libPIPSIPMCInterface")
    try
        Libdl.dlopen(lib)  # validate it loads
        _libpips_path[] = lib
    catch e
        error("""
        Could not load libPIPSIPMCInterface.
        Set ENV["PIPS_LIB_PATH"] = "/path/to/libPIPSIPMCInterface.so"
        Error: $e
        """)
    end
end

# ── Include modules ─────────────────────────────────────────────────────────────
include("CInterface.jl")
include("StructJuMPInterface.jl")
include("MOIInterface.jl")
include("DecReader.jl")

end # module