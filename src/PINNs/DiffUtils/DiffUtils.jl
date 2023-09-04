module DiffUtils

"""
This restricts to the spatial ADs which are compatible with outer nested
parametric AD like ForwardDiff and ReverseDiff. At the time of writing
ForwardDiff over ReverseDiff is observed to either give wrong results or throw
an error.
"""

using Gridap
using ReverseDiff
using ForwardDiff
using FiniteDifferences
using Zygote
using ChainRules
using ChainRulesCore
using Mabla.Helpers: MablaType
using TaylorDiff

export GradientFunction
export DiffTool
export ADTool
export FDTool
export ReverseDiffJL
export ForwardDiffJL
export ZygoteJL
export FiniteDifferencesJL
export ManualDerivative
export ManualSpatialDerivative
export TaylorDiffJL
export SpatialCompatibleDiffTool

include("GradientFunction.jl")

include("ReverseDiffJLUtils.jl")

include("ForwardDiffJLUtils.jl")

include("FiniteDiffUtils.jl")

include("ZygoteJLUtils.jl")

include("ManualDiffUtils.jl")

include("TaylorDiffUtils.jl")

const SpatialCompatibleDiffTool = Union{ForwardDiffJL,FDTool,ManualSpatialDerivative,TaylorDiffJL}

end # module
