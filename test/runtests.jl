module MablaRunTests

using Mabla
using Test

# @testset "PINNsTests" begin include("PINNsTests/runtests.jl") end

@testset "FEINNsTests" begin
  include("FEINNsTests/runtests.jl")
end

end # module
