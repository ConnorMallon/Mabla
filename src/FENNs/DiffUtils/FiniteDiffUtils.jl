abstract type FDTool <: DiffTool end

using FiniteDifferences
using FiniteDiff # faster option, test with handwritten one

# have to all test for batch evaluation of gradient, if the libraries allow!

"""
  M - denotes the method (need to have a relevant supertype)
  N - order of the derivative
  I - option for specifying in-place derivative calculation
  S - finite difference stencil used
"""
struct FiniteDifferencesJL{M,N,I,S} <: FDTool
  fds::S
  function FiniteDifferencesJL(
    fds::FiniteDifferences.FiniteDifferenceMethod{M,N}) where {M,N}

    new{M,N,I,typeof(fds)}(fds)
  end
end

function FiniteDifferencesJL(M::Int,N::Int = 1,I::Bool = false)
  fds = central_fdm(M,N)
  FiniteDifferencesJL(fds)
end

function GradientFunction(
  f,
  sample_x::AbstractArray,
  sample_output::Number,
  δ::FiniteDifferencesJL{M,1,false,S}) where {M,S}

  g! = function (x)
    FiniteDifferences.grad(δ.fds,f,x)
  end
  GradientFunction(g!,nothing,f,sample_x,sample_output,δ)
end

# we can have our own Finite Difference rules to make it faster
# check the NeuralPDE code put on julia discourse by @ChrisRackauckas
# see: https://discourse.julialang.org/t/is-it-possible-to-do-nested-ad-elegantly-in-julia-pinns/98888/32

# we also have an other option of FiniteDiff.jl
