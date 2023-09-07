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
using ParameterSchedulers

using Mabla.Helpers: MablaType
using Mabla.DiffUtils
import Mabla.DiffUtils: GradientFunction
using Mabla.LossUtils
using Mabla.TrainableModelSpaces
using Mabla.GenericUtils

export GenericOptimizer
export OptimizationOptions
export OptimizationProblem
export rebuild
export CallBackTrace
export optimize!
export OptimizationResults
export minima
export minimizer
export FluxJL
export OptimJL

"""
  Defining an Optimization problem, provided to hide GenericLoss construction
  and to provide a translation of the high-level mathematical abstraction
"""
abstract type OptimizationProblem <: MablaType end

include("OptimizationUtilsInterface.jl")

include("OptimizationProblem.jl")

include("FluxJLOptimizers.jl")

include("OptimJLOptimizers.jl")

include("Schedulers.jl")

end # module
