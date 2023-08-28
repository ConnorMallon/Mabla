#= Enzyme over Gridap is the goal and benchmark with other ADs
see https://github.com/EnzymeAD/Enzyme.jl/issues/447
and https://github.com/JuliaTopOpt/TopOptGridap.jl/issues/2
=#
using Enzyme
using LinearAlgebra
using Gridap
using FillArrays
using ForwardDiff
using ReverseDiff
using FiniteDifferences
using Flux

f(x) = sin(norm(x))

x = rand(10)
dx = similar(x)
Enzyme.autodiff(Reverse, f, Duplicated(x, dx))

struct simple_loss{C,M,Q,S,F}
  model::C
  Ω::M
  dΩ::Q
  U::S
  f::F
  function simple_loss(partition::NTuple{D,Int},order::Int,f::Function) where D
    pmin = Point(Fill(0.0,D))
    pmax = Point(Fill(1.0,D))
    model = CartesianDiscreteModel(pmin,pmax,partition)
    Ω = Triangulation(model)
    reffe = ReferenceFE(lagrangian,Float64,order)
    V = TestFESpace(model,reffe,conformity=:H1)
    degree = 2*order+1
    dΩ = Measure(Ω,degree)
    U = TrialFESpace(V)
    new{typeof(model),typeof(Ω),typeof(dΩ),typeof(U),typeof(f)}(model,Ω,dΩ,U,f)
  end
end

function (s::simple_loss)(θ)::eltype(θ)
  diri_values = zeros(eltype(θ),0)
  uh = FEFunction(s.U,θ,diri_values)
  r = uh - s.f
  sum(∫(r*r)*s.dΩ)
end

# At the Gridap side of things its important to remove the error, when
# we push in the Dual or Tracked types of Vectors, possibly by looking at the
# basis floating point type of the Dual or Tracked based types to not throw
# the error

import Gridap: num_free_dofs
num_free_dofs(s::simple_loss) = num_free_dofs(s.U)

s = simple_loss((2,2),2,f)
θ = rand(num_free_dofs(s))
s(θ)
dθ = similar(θ)

grad_fd = ForwardDiff.gradient(s,θ)
grad_rd = ReverseDiff.gradient(s,θ)
grad_finitediff = grad(central_fdm(5,1),s,θ)[1]

Enzyme.autodiff(Forward, s, Duplicated(θ,dθ))

# can try with a simple parameteric model first without Gridap
# a model where the parameters are stored inside the struct by creating
# a new struct or mutating a struct

struct NNModel{D,N,T}
  dsnn::D
  function NNModel(nn::F) where {F<:Flux.Chain}
    θ,dsnn = Flux.destructure(nn)
    new{typeof(dsnn), length(θ), eltype(θ)}(dsnn)
  end
end

function get_random_params(t::NNModel{D,N,T}) where {D,N,T}
  rand(T,N)
end

function (t::NNModel)(θ)
  nn = dsnn(θ)
  nn(Float32[0.1,0.2])[1]
end

t = NNModel(nn)

θ = get_random_params(t)
dθ = similar(θ)
t(θ)
Enzyme.autodiff(Forward, t, Duplicated(θ,dθ))

struct LinearModel{V,N,T}
  coeff::V
  function LinearModel(coeff::Vector{T}) where {T<:Number}
    new{typeof(coeff), length(coeff)-1, eltype(θ)}(coeff)
  end
end

function get_random_params(t::LinearModel{D,N,T}) where {D,N,T}
  rand(T,N)
end

function (t::LinearModel{V,N})(x::Vector{T}) where {V,N,T}
  s = zero(T)
  for i in 1:N
    s += t.coeff[i]*x[i]
  end
  s += coeff[end]
  return s
end

struct loss{M}
  X::M
end


