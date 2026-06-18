using Test, MPI

MPI.Init()

@testset "PIPSIPMpp.jl" begin
    include("test_julia_interface.jl")
end

MPI.Finalize()