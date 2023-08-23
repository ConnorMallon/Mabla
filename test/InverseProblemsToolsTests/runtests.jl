module InverseProblemsToolsTests

using Test

@testset "InverseProblemsToolsTests" begin
  include("InverseProblemsToolsTests.jl")
end

@testset "InverseProblemsToolsMPITests" begin
  include("mpi/runtests.jl")
end

end  # module
