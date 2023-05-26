
"""
    abstract type NNLoss <: MablaType end

This is the generic type of all possible loss functionals. When solving PDE,
approximating a function or finding the optimum of a Calculus of Variations
problem with NN based Trial function.

A important note is when NNLossFunctional is acted with parameters
new CellField is constructed, this is a requirement when AD from
ForwardDiff.jl and ReverseDiff.jl
"""
abstract type NNLoss <: MablaType end

"""
The SimpleNNLoss is for generic purposes where a loss functional
is readily available by the definition of problem, for example function
approximation or calculus of variation of problem without any constraints
"""
struct SimpleNNLoss{F<:FESpace,L<:Function} <: NNLoss
  U::F
  loss::L
end

function (l::SimpleNNLoss)(uh::Gridap.FESpaces.FEFunction)
  l.loss(uh)
end

function (l::SimpleNNLoss)(θ::Vector{T}) where T<:Number
  uh = FEFunction(U,θ)
  sum(l.loss(uh))
end

"""
A and B can be Functions or also CellFields from a compatible triangulation,
which has to checked through constructors.

Probably better to write as a StrictDiriBCEnforcedTrialSpace and then
restructure the below accordingly
"""
struct StrictDiriBCEnforcedNNLoss{F<:FESpace,A,B,L<:Function} <: NNLoss
  U::FESpace
  ḡ::A
  gₒ::B
  loss::L
end

# Defining the structures and constructors of various loss functions

"""
The following is the loss setup of PINNs (traditionally a collocation method for defining the loss, is equivalent to Least-square loss with Monte-Carlo
quadrature). The quadrature can be MC to obtain traditional PINNs or can even
be Gauss-type quadratures, for generality.

The loss function must be provided by user as a function of uh, dΩ, dΓ and β.
Ideally we would want to have β to be coming from a parameter scheduler based
the training epoch. It must be be written using the Gridap machinery such that
it returns a DomainContribution.

If we can resample dΩ and dΓ inside the same Measures we can can also include
dΩ and dΓ inside this struct itself.

When the domain is triangulated, there are some things that need to be done:
- equi-distribution of points based on the volume of the cell
- required for above is having multiple reference elements also required
  to have truly random points across various cells
- resampling the quadrature points inside the same struct for Mini-Batch or SGD
"""
struct GenericPINNLoss{F<:FESpace,L<:Function} <: NNLoss
  U::F
  loss::L
end

function (l::GenericPINNLoss)(
  uh::Gridap.FESpaces.FEFunction,dΩ::Measure,dΓ::Measure,β::AbstractFloat)

  l.loss(uh,dΩ,dΓ,β)
end

function (l::GenericPINNLoss)(
  θ::AbstractVector{T},
  dΩ::Measure,
  dΓ::Measure,
  β::AbstractFloat) where T<:Number

  uh = FEFunction(l.U,θ)
  sum(l.loss(uh,dΩ,dΓ,β))
end

abstract type GenericLoss <: Mabla.MablaType end

# probably this has to generalized to the weak residual case
struct SingleFieldGenericLoss{
  S<:Union{Gridap.FESpaces.SingleFieldFESpace, SingleFieldGlobalNNSpace},
  F<:Function} <: GenericLoss

  𝓝::S
  loss::F
end

(l::SingleFieldGenericLoss)(uh::CellField) = l.loss(uh)

function (l::SingleFieldGenericLoss{S})(θ::Vector) where S <: SingleFieldGlobalNNSpace
  uh = Gridap.CellData.CellField(l.𝓝,θ)
  l.loss(uh)
end
