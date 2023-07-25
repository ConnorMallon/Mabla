module OptimizationUtils

using Gridap
using Gridap.Arrays
using ReverseDiff
using ForwardDiff
using DiffResults
using FiniteDifferences
using Flux
using Optim
using LinearAlgebra
using FillArrays
using Mabla.AutoDiffUtils
import Mabla.AutoDiffUtils: GradientFunction

export GenericOptimizer
export OptimizationProblem
export GradientFunction
export rebuild
export CallBackTrace
export optimize!
export OptimizationResults
export minima
export minimizer
export FluxJL
export OptimJL

include("OptimizationUtilsInterface.jl")

include("OptimizationProblem.jl")

include("FluxJLOptimizers.jl")

include("OptimJLOptimizers.jl")

include("Schedulers.jl")

end # module
