module GridapMLRunTests

using Test

@time @testset "InversePoisson" begin include("InversePoissonTests/runtests.jl") end


end # module
