module GridapUtils

using Gridap
using Distributions

include("MonteCarloQuadratures.jl")

include("GridapTestUtils.jl")

export montecarlo, CartesianDomain, QuadratureComplex

end # module
