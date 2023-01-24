using ReverseDiff
using BenchmarkTools

θ = rand(Float64,10)
cfg = ReverseDiff.GradientConfig(θ)
# θ_dual = deepcopy(cfg.input)
θ_dual = similar(cfg.input)
# check types and supertypes

# This is specifically designed for ReverseDiff
# since we are infering the type anyways we can keep it general to
# take in ForwardDiff Dual AbstractVector as well
# and have an update! method for it as well, or we can match the type
# with P or D with the input that is passed. TO DO!
struct PrimalDualPair{P,D}
  u::P
  u_dual::D
  function PrimalDualPair(
    θ::Vector{<:Real},
    θ_dual::AbstractVector{<:ReverseDiff.TrackedReal})

    u = θ
    u_dual = θ_dual
    P = typeof(u)
    D = typeof(u_dual)
    new{P,D}(u,u_dual)
  end
end

pdpair = PrimalDualPair(θ,θ_dual)

function update!(
  pdpair::PrimalDualPair,θ::Vector{<:Real})

  pdpair.u .= θ.^2
  pdpair.u # return a reference (this is not a copy)
end

function update!(
  pdpair::PrimalDualPair,θ_dual::AbstractVector{<:ReverseDiff.TrackedReal})

  pdpair.u_dual .= θ_dual.^2
  pdpair.u_dual # return a reference (this is not a copy)
end

function sum_sq(θ)
  u = update!(pdpair,θ)
  sum(u)
end

x = rand(Float64,10)
sum(x.^2) ≈ sum_sq(x)
@btime ReverseDiff.gradient(sum_sq,$x) # ≈ 2*x
# unfortunately the above doesn't work as TrackedArrays don't seem
# to support setindex!

function normal_sum_sq(θ)
  sum(θ.^2)
end

@btime ReverseDiff.gradient(normal_sum_sq,$x)

using Gridap
model = CartesianDiscreteModel((0.,1.,0.,1.),(3,3))
reffe = ReferenceFE(lagrangian,Float64,2)
V = TestFESpace(model,reffe,conformity=:H1,dirichlet_tags="boundary")
