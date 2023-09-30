module GridapUtils

using Gridap
using Distributions
using FillArrays

include("MonteCarloQuadratures.jl")

include("GridapTestUtils.jl")

export montecarlo, CartesianDomain, QuadratureComplex

end # module
