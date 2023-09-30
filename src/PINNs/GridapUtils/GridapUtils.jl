module GridapUtils

using Gridap
using Distributions
using FillArrays
using Random

include("MonteCarloQuadratures.jl")

include("GridapTestUtils.jl")

export montecarlo, CartesianDomain, QuadratureComplex

end # module
