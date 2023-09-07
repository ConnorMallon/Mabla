module MablaRunTests

using Mabla
using Test

@testset "PINNsTests" begin include("PINNsTests/runtests.jl") end

end # module
