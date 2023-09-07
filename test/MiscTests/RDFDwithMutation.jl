using ReverseDiff
using ForwardDiff
using Zygote
using LinearAlgebra
using Flux
using Lux
using BenchmarkTools
using Zygote

# can we use Zygote forward mode for the spatial gradients? Try out!

z = rand(10)
v = Number[z...] # creating a Vector of Numbers
# alternatively the below can also be done
v = Number[]
append!(v,z)

subtypes(Real) # contains both ReverseDiff and ForwardDiff type

struct Cache
  c
end

function (t::Cache)(v)
  t.c .= v
  0.5*sum(abs2,t.c)
end

t = Cache(v)
x = rand(10)

grad_rd = ReverseDiff.gradient(t,x)
grad_rd == x
k = collect(promote(t.c...))

grad_fd = ForwardDiff.gradient(t,x)
grad_fd == x
k = collect(promote(t.c...))
# the problem is ForwardDiff.Dual has the function name, exists to avoid
# perturbation confusion, ReverseDiff doesn't have it, hence Gridap used to
# use the "Nothing" tag while setting up the cfg, which we changed as this
# causes perturbation confusion, when have nested ForwardDiff for space
# which is used when the GenericCellField is not based on Polynomial basis
# like in the case of neural networks

# we have a circular dependence if we need to the space to setup loss
# struct but the space setup itself needs the loss struct signature to setup
# the ForwardDiff tag, we can go low level, like Santi mentioned we can have
# it completely revealed to the user.
# NNParamMap space and folow through conceptually need to hold a NNField and
# and its follow ups

# so when NNField and its CellField versions are constructed we need to pass
# in the parameteric AD and spatial AD choices, and later propagate to
# GradientNNField and one of its constructors

# we don't need to this much to have a Dual or Tracked version of our vector
# we can use what happens inside the config constructions

Npoints = 100
Din = 2
Dout = 1
N = 20

nn = Flux.Chain(Flux.Dense(Din,N,tanh),Flux.Dense(N,Dout))
X = rand(Din,Npoints)

ps = Flux.params(nn)
ReverseDiff.gradient(nn([0.1,0.2])[1],ps)
# this doesn't work need to flattened vector


θ,dsnn = Flux.destructure(nn)
rd_cfg = ReverseDiff.GradientConfig(θ)
θ_dual_rd = rd_cfg.input

@time nn = dsnn(θ)
@time nn_dual = dsnn(θ_dual_rd)

ps = Flux.params(nn)
ps_dual = Flux.params(nn_dual)

# A NN for its evaluation can also have a primal dual cache setup
# but this is a bit more complicated as the dual is possibly a nested AD dual

struct PrimalDualNNPair{NP,ND,PP,PD}
  nn::NP
  nn_dual::ND
  ps::PP
  ps_dual::PD
  num_params::Int
  function PrimalDualNNPair(nn::Flux.Chain,nn_dual::Flux.Chain)
    ps = Flux.params(nn)
    ps_dual = Flux.params(nn_dual)
    NP = typeof(nn)
    ND = typeof(nn_dual)
    PP = typeof(ps)
    PD = typeof(ps_dual)
    new{NP,ND,PP,PD}(nn,nn_dual,ps,ps_dual)
  end
end

function update!(
  NNPair::PrimalDualNNPair,θ::AbstractVector{T}) where T <: Number

  θtoParamscopy!(NNPair.ps_dual,θ)
  return NNPair.nn_dual
end

function update!(
  NNPair::PrimalDualNNPair,θ::AbstractVector{T}) where T <: AbstractFloat

  θtoParamscopy!(NNPair.ps,θ)
  return NNPair.nn
end

nnpair = PrimalDualNNPair(nn,nn_dual)

function simple_loss!(θ)
  nn = update!(nnpair,θ)
  sum(nn(X))
end

function simple_loss(θ)
  nn = dsnn(θ) # better to wrap in struct
  sum(nn(X))
end

function simple_loss_zy(ps)
  sum(nn(X))
end

@btime Zygote.gradient(()->simple_loss_zy(),ps)

x = rand(length(θ))

simple_loss(θ_dual_rd)
simple_loss(θ)

grad! = ReverseDiff.gradient(simple_loss!,x)
grad = ReverseDiff.gradient(simple_loss!,x)

const simple_loss_tape = ReverseDiff.GradientTape(simple_loss, x)
const compiled_simple_loss_tape = ReverseDiff.compile(simple_loss_tape)

const simple_loss!_tape = ReverseDiff.GradientTape(simple_loss!, x)
const compiled_simple_loss!_tape = ReverseDiff.compile(simple_loss!_tape)

@btime ReverseDiff.gradient!(grad,compiled_simple_loss_tape,x)
@btime ReverseDiff.gradient!(grad,compiled_simple_loss!_tape,x)

grad! == grad

@btime ReverseDiff.gradient(simple_loss!,x)
@btime ReverseDiff.gradient(simple_loss,x)

# the in-place one is twice as slower compared to the where nn is constructed

@btime simple_loss!(x)
@btime simple_loss(x)

@inline function _memseqwisecopy!(
  num_elems::Integer, p::AbstractArray, p_offset::Integer, x::AbstractArray, x_offset::Integer)

  for j in 1:num_elems
    @inbounds p[p_offset + j] = x[x_offset + j]
  end
end

@inline function _memseqwisecopy!(
  num_elems::Integer, p::AbstractArray, x::AbstractArray)

  for j in 1:num_elems
    @inbounds p[j] = x[j]
  end
end

@inline function _memseqwisecopy!(
  num_elems::Integer, p::AbstractArray, p_offset::Integer, x::AbstractArray)

  for j in 1:num_elems
    @inbounds p[p_offset + j] = x[j]
  end
end

@inline function _memseqwisecopy!(
  num_elems::Integer, p::AbstractArray, x::AbstractArray, x_offset::Integer)

  for j in 1:num_elems
    @inbounds p[j] = x[x_offset + j]
  end
end

# has no allocations is about 8-10x faster compared to that of Zygote
# copy flattened params (obtained from destructure) to Flux.params
function θtoParamscopy!(ps::Flux.Params, θ::AbstractVector)
  @assert length(θ) == sum(length(p) for p in ps)
  i = 0
  for p in ps
    l = length(p)
    _memseqwisecopy!(l,p,θ,i)
    i += l
  end
  # ps
end

function Paramstoθcopy!(θ::AbstractVector, ps::Flux.Params)
  @assert length(θ) == sum(length(p) for p in ps)
  i = 0
  for p in ps
    l = length(p)
    _memseqwisecopy!(l,θ,i,p)
    i += l
  end
  # x
end

# can we use create an use caches for integration in Gridap?
# can we use forward mode AD using Zygote? Need to explore!

struct PDPair{A<:AbstractVector{<:AbstractFloat},B<:AbstractVector{<:Number}}
  v::A
  cache::B
end

function update!(p::PDPair,x::AbstractVector{T}) where T <: AbstractFloat
  p.v .= 2 .* x
  p.v
end

ReverseDiff.@skip function update!(p::PDPair,x::AbstractVector{T}) where T <: Number
  p.cache .= 2 .* x
  p.cache
end

x = rand(10)
cfg_rd = ReverseDiff.GradientConfig(x)
x_dual = cfg_rd.input

p = PDPair(x,x_dual)

# cfg_fd = ForwardDiff.GradientConfig(loss,x)
# x_dual = cfg_fd.duals
# p = PDPair(x,x_dual)

function loss(x)
  y = update!(p,x)
  sum(y)
end

ReverseDiff.gradient(loss,x) # TrackedArrays do not support setindex!
# Can we write a ReverseDiff rule which sort of escapes from this?
# without copy based mutation, how is ReverseDiff with compilation
# non-allocating?

# @time ForwardDiff.gradient(loss,x)
# ForwardDiff.jl supports setindex! and caches
