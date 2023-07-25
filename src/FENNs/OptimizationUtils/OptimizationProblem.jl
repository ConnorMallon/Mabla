"""
  Defining an Optimization problem, provided to hide GenericLoss construction
  and to provide a translation of the high-level mathematical abstraction
"""
abstract type OptimizationProblem <: MablaType end

struct UnconstrainedOptimizationProblem{
  L<:AbstractLoss} <: OptimizationProblem

  ℓ::L
end

function OptimizationProblem(ℓ::L) where L <: GenericLoss
  UnconstrainedOptimizationProblem(ℓ)
end

function OptimizationProblem(
  f::Function,
  space::S,
  fargs...;
  fkwargs...) where S <: Union{Gridap.FESpace, Mabla.GenericParametricSpace}

  UnconstrainedOptimizationProblem(f,space,fargs...;fkwargs...)
end

function UnconstrainedOptimizationProblem(
  f::Function,
  space::S,
  fargs...;
  fkwargs...) where S <: Union{Gridap.FESpace, Mabla.GenericParametricSpace}

  ℓ = GenericLoss(f,space,fargs...;fkwargs...)
  UnconstrainedOptimizationProblem(ℓ)
end

function rebuild(
  prob::UnconstrainedOptimizationProblem,
  fargs...;
  fkwargs...)

  ℓ = rebuild(prob.ℓ,fargs...;fkwargs...)
  UnconstrainedOptimizationProblem(ℓ)
end

function rebuild(
  prob::UnconstrainedOptimizationProblem,
  space::S,
  fargs...;
  fkwargs...) where S <: Union{Gridap.FESpace, Mabla.GenericParametricSpace}

  ℓ = rebuild(prob.ℓ,space,fargs...;fkwargs...)
  UnconstrainedOptimizationProblem(ℓ)
end

function OptimizationProblem(op::WeakResidualOperator,args...;kwargs...)
  UnconstrainedOptimizationProblem(op,args...;kwargs...)
end

function UnconstrainedOptimizationProblem(
  op::WeakResidualOperator,args...;kwargs...)

  ℓ = WeakResidualLoss(op,args...;kwargs...)
  UnconstrainedOptimizationProblem(ℓ)
end

function OptimizationProblem(
  f::HybridWeakStrongResidualOperator,
  β::AbstractFloat,
  args...;
  kwargs...)

  UnconstrainedOptimizationProblem(f,β,args...;kwargs...)
end

function UnconstrainedOptimizationProblem(
  op::HybridWeakStrongResidualOperator,
  β::AbstractFloat,
  args...;
  kwargs...)

  ℓ = HybridWeakStrongResidualLoss(op,β,args...;kwargs...)
  UnconstrainedOptimizationProblem(ℓ)
end

function GradientFunction(
  prob::OptimizationProblem, sample_x::AbstractArray, δ::ReverseDiffJL{true})
  GradientFunction(prob.ℓ, sample_x, δ)
end

"""
when we have the cache as DiffResults, its means g! is capable of
extracting both gradient and the value at once, if using FiniteDifferences,
we have to make sure g! is written such that it complies similarly or use
a simple gradient cache. Checks not performed currently.
"""
function valgrad!(
  G::DiffResults.MutableDiffResult,
  g!::Function,
  f::GenericLoss,
  θ::AbstractArray)

  g!(G,θ)
  val = DiffResults.value(G)
  grad = DiffResults.gradient(G)
  val, grad
end

function Gridap.Arrays.return_cache(
  G::GradientFunction{D},
  θ::AbstractArray,
  opt::GenericOptimizer{N,M,:Optim}) where {D,N,M}

  nothing
end

function Gridap.Arrays.return_cache(
  G::GradientFunction{D},
  θ::AbstractArray,
  opt::GenericOptimizer{N,M,FluxJL}
  ) where {D<:Union{ReverseDiffJL,ForwardDiffJL},N,M}

  DiffResults.GradientResult(θ)
end

function get_loss_function(prob::OptimizationProblem)
  prob.ℓ
end

function get_gradient_function(∇::GradientFunction{D,G})::G where {D,G}
  ∇.grad!
end
