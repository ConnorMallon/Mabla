module FEINNsMPITests

using MPI, Test

mpidir = @__DIR__
juliacmd = Base.julia_cmd()

function run_test(file)
  filepath = joinpath(mpidir, file)
  mpiexec() do cmd
    run(`$cmd -n 2 $juliacmd $filepath`)
  end
end

@testset "FEINNsMPITests" begin
  run_test("InverseDarcyTests.jl")
end

end  # module
