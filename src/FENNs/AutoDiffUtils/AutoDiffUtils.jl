module AutoDiffUtils

using Gridap
using ReverseDiff
using ForwardDiff
using FiniteDifferences
using Zygote
using ChainRules
using ChainRulesCore
using Mabla.Helpers: MablaType

export GradientFunction
export DiffTool
export ADTool
export FDTool
export ReverseDiffJL
export ForwardDiffJL
export ZygoteJL
export FiniteDifferencesJL

include("GradientFunction.jl")

include("ReverseDiffJLUtils.jl")

include("ForwardDiffJLUtils.jl")

include("FiniteDiffUtils.jl")

include("ZygoteJLUtils.jl")

end # module
