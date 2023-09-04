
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
  loss::L
  U::F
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
  loss::L
  U::F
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

# above are older or specific versions that have to be removed
# should also have support original FEFunction (based on polynomials)

abstract type AbstractLoss <: MablaType end
abstract type GenericLoss <: AbstractLoss end

# probably this has to generalized to the weak residual case

"""
the function f which is used to construct the loss needs to provided
as f(uh::CellField,args...;kwargs...) - basically a functional with any
args or kwargs if required.
"""
struct SingleFieldGenericLoss{
  S<:Union{Gridap.FESpaces.SingleFieldFESpace, SingleFieldGlobalNNSpace},
  L<:Function,
  F<:Function,
  P<:Tuple,
  K<:Base.Pairs} <: GenericLoss

  space::S
  loss::L
  f::F
  fargs::P
  fkwargs::K
end

(l::SingleFieldGenericLoss)(uh::CellField) = l.loss(uh)

function (l::SingleFieldGenericLoss{S})(
  θ::AbstractVector) where S <: SingleFieldGlobalNNSpace

  uh = Gridap.CellData.CellField(l.space,θ)
  l.loss(uh)
end

function (l::SingleFieldGenericLoss{S})(
  θ::AbstractVector) where S <: Gridap.FESpaces.SingleFieldFESpace

  uh = Gridap.FESpaces.FEFunction(l.space,θ)
  l.loss(uh)
end

function GenericLoss(
  f::Function,
  U::S,
  fargs...;
  fkwargs...) where S<:Union{Gridap.FESpaces.SingleFieldFESpace, SingleFieldGlobalNNSpace}

  l(uh) = f(uh,fargs...;fkwargs...)
  SingleFieldGenericLoss(U,l,f,fargs,fkwargs)
end

"""
This is useful change some of the components of the loss functional.
For example changing the exponent in the norm, regularization coefficient,
boundary loss weighting parameter, or even the quadrature
"""
function rebuild(ℓ::GenericLoss,fargs...;fkwargs...)
  GenericLoss(ℓ.f,ℓ.space,fargs...;fkwargs...)
end

"""
This changes even the space of the approximation. Not recommended as this
can even change the accepted parameters, and this is more than a rebuild
it is a new problem at hand. But can accommodate adaptivity of approximation
space.
"""
function rebuild(
  ℓ::SingleFieldGenericLoss,
  U::S,
  fargs...;
  fkwargs...) where S<:Union{Gridap.FESpaces.SingleFieldFESpace, SingleFieldGlobalNNSpace}

  GenericLoss(ℓ.f,U,fargs...;fkwargs...)
end

"""
  Loss built from the WeakResidualOperator
  R cannot be subtypes as Bool, but we can check in the
  constructor if R isa Bool, if not throw an error msg.
"""
struct WeakResidualLoss{
  W<:WeakResidualOperator, T<:Real, R} <: AbstractLoss

  op::W
  p::T
  weights::AbstractVector{T}

  function WeakResidualLoss(
    op::W, p::Real, weights::AbstractVector{T}; apply_root::Bool=true
    ) where {W<:WeakResidualOperator,T}

    p = T(p)
    Gridap.Helpers.@check length(weights) == num_free_dofs(op.testspace)
    new{W,T,apply_root}(op, p, weights)
  end
end

function WeakResidualLoss(
  op::W; apply_root::Bool = true) where W <: WeakResidualOperator

  T = get_fp_type(get_vector_type(op.trialspace))
  p = T(2.0)
  weights = Fill(T(1.0),num_free_dofs(op.testspace))
  WeakResidualLoss(op,p,weights;apply_root=apply_root)
end

function WeakResidualLoss(
  op::W, p::Real; apply_root::Bool = true) where W <: WeakResidualOperator

  T = get_fp_type(get_vector_type(op.trialspace))
  p = T(p)
  weights = Fill(T(1.0),num_free_dofs(op.testspace))
  WeakResidualLoss(op,p,weights;apply_root=apply_root)
end

function (l::WeakResidualLoss{W,T,R})(θ) where {W,T,R}
  r = l.op(θ)
  weighted_norm(r, l.p, l.weights; apply_root=R)
end

"""
"""
struct HybridWeakStrongResidualLoss{
  W<:HybridWeakStrongResidualOperator, T<:Real, R} <: AbstractLoss

  op::W
  β::T # strong residual weighting term
  p::T
  weights::AbstractVector{T}

  function HybridWeakStrongResidualLoss(
    op::W, β::Real, p::Real, weights::AbstractVector{T}; apply_root=true
    ) where {W<:HybridWeakStrongResidualOperator,T}

    β = T(β)
    p = T(p)
    Gridap.Helpers.@check length(weights) == num_free_dofs(op.testspace)
    new{W,T,apply_root}(op,β, p, weights)
  end
end

function HybridWeakStrongResidualLoss(
  op::W, β::AbstractFloat; apply_root::Bool = true
  ) where W <: HybridWeakStrongResidualOperator

  T = get_fp_type(get_vector_type(op.trialspace))
  p = T(2.0)
  β = T(β)
  weights = Fill(T(1.0),num_free_dofs(op.testspace))
  HybridWeakStrongResidualLoss(op,β,p,weights;apply_root=apply_root)
end

function HybridWeakStrongResidualLoss(
  op::W, β::Real, p::Real; apply_root::Bool = true
  ) where W <: HybridWeakStrongResidualOperator

  T = get_fp_type(get_vector_type(op.trialspace))
  β = T(β)
  p = T(p)
  weights = Fill(T(1.0),num_free_dofs(op.testspace))
  HybridWeakStrongResidualLoss(op,β,p,weights;apply_root=apply_root)
end

function (l::HybridWeakStrongResidualLoss{W,T,R})(θ) where {W,T,R}
  r, s = l.op(θ)
  weighted_norm(r, l.weights, l.p; apply_root=R) + l.β * s
end

# TO DO: add a regularization term and parameter in the Loss structs
