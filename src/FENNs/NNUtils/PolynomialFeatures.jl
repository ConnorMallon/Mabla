using Combinatorics

# since we need not adapt the polynomial features to the Polytope we
# do not need to use the Gridap basis functions

# idea of using Combinatorics is taken from https://discourse.julialang.org/t/generation-of-multivariate-polynomial-basis-with-given-degree/60757/3

# It is better to take the indices from Gridap too for consistency with
# projection values of monomials -- TO DO, good to have before enrichment
# is planned to be done

"""
  n ∈ N: length of array, i.e., x ∈ Rⁿ
  d ∈ N: degree
  The monomials have no bias, i.e. no constant part.
  Has been optimized for memory.

  usage example
  p = PolynomialFeatures(Float64,2,1)
  nn1 = Flux.Chain(p, Flux.Dense(2,3,tanh),Flux.Dense(3,1))

  # above is similar to
  k(x) = [x[1],x[2]]
  nn2 = Flux.Chain(k,nn1[2:end]...)

  p can be declared once and reused
"""
struct PolynomialFeatures{S,E,M} <: MablaType
  exponents::E
  scale::M
  n::Int
  d::Int
  l::Int
  # cache::V # can also use SVector here if required

  # Pₖ space of polynomials
  # usually used for simplices
  function PolynomialFeatures(n::Int, d::Int, ::Type{Val{:Pₖ}}, scale::Matrix; const_term::Bool=false)
    _exponents = collect(multiexponents(n, d))
    tmp = 1 - Int(const_term)
    for k in d-1:-1:tmp
      _exponents = [_exponents..., collect(multiexponents(n, k))...]
    end
    l = length(_exponents)
    exponents = Vector{SVector{n,Int}}(undef, l)
    exponents .= _exponents
    # cache = Vector{T}(undef,length(exponents))
    # new{typeof(exponents),typeof(cache)}(exponents,n,d,l,cache)
    nterms = l + Int(const_term)
    new{:Pₖ,typeof(exponents),typeof(scale')}(exponents, scale', n, d, nterms)
  end

  # Qₖ space of polynomials, Pascal's triangle
  # usually used for quads
  function PolynomialFeatures(n::Int, d::Int, ::Type{Val{:Qₖ}}, scale::Matrix; const_term::Bool=true)
    nterms = (d + 1)^n
    exponents = zeros(SVector{n,Int}, 0)
    sizehint!(exponents, nterms)
    orders = NTuple{n,Int}(Fill(d + 1, n))
    cindices = CartesianIndices(orders)

    for c in eachindex(cindices)
      s = SVector(c.I .- 1)
      push!(exponents, s)
    end
    if (!const_term)
      popfirst!(exponents)
      nterms = nterms - 1
    end

    # check if the sizes are compatible for matrix multiplication
    scaleT = scale'
    Gridap.Helpers.@check size(scaleT, 2) == length(exponents)

    new{:Qₖ,typeof(exponents),typeof(scaleT)}(exponents, scaleT, n, d, nterms)
  end
end

PolynomialFeatures(n::Int, d::Int, sym::Symbol, scale::Matrix; kwargs...) = PolynomialFeatures(n::Int, d::Int, Val{sym}, scale::Matrix; kwargs...)

# internal cache in PolynomialFeatures in dangerous because only one
# instance of PolynomialFeatures is shared across all the neural networks

# we can use the cache function below but length check happens again
function (p::PolynomialFeatures)(x::AbstractVector{T}) where {T}
  Gridap.Helpers.@check length(x) == p.n
  tmp = Vector{T}(undef, p.l)
  count = 1
  @inbounds for expon in p.exponents
    tmp[count] = T(1.0)
    for i in 1:p.n
      @inbounds tmp[count] *= x[i]^expon[i]
    end
    count += 1
  end
  p.scale * tmp # p.scale is already transposed
end

function (p::PolynomialFeatures)(cache::AbstractVector{T}, x::AbstractVector{T}) where {T}
  Gridap.Helpers.@check length(x) == p.n
  count = 1
  @inbounds for expon in p.exponents
    cache[count] = T(1.0)
    for i in 1:p.n
      @inbounds cache[count] *= x[i]^expon[i]
    end
    count += 1
  end
end

# no-inplace operations, what we can do is we can also perform Matrix Vector
# operations instead of assembling a whole matrix and performing matrix-matrix
# operations, but the later is definitely faster
# we can also use the Gridap cache machinery here
function (p::PolynomialFeatures)(x::AbstractMatrix{T}) where {T}
  Gridap.Helpers.@check size(x, 1) == p.n
  tmp = Matrix{T}(undef, p.l, size(x, 2))
  for i in 1:size(x, 2)
    p(view(tmp, :, i), view(x, :, i))
  end
  p.scale * tmp # if p.scale is square we can do in-place here
end
