# module GridapUtils

using Gridap

struct GaussLegendre <: Gridap.ReferenceFEs.QuadratureName end

const gausslegendre = GaussLegendre()

struct CartesianDomain{D}
  domain::NTuple
  function CartesianDomain(domain::NTuple{L,T}) where {L,T<:Real}
    @assert iseven(L)
    new{L ÷ 2}(domain)
  end
end

function (m::CartesianDomain{D})(num_cells_per_axis::Int) where {D}
  partition = ntuple(i -> num_cells_per_axis, D)
  model = CartesianDiscreteModel(m.domain, partition)
  model
end

struct QuadratureComplex{T,O,B,M_Ω,M_Γ,MF_Ω,MF_Γ,MT_Ω,MT_Γ,N}
  Ω::O
  Γ::B
  dΩ::M_Ω
  dΓ::M_Γ
  dΩ_fine::MF_Ω
  dΓ_fine::MF_Γ
  dΩ_test::MT_Ω
  dΓ_test::MT_Γ
  n̂::N
end

function QuadratureComplex(
  ::GaussLegendre,
  Ω::Triangulation,
  Γ::BoundaryTriangulation,
  n̂::Gridap.CellData.CellField,
  N_Ω::Int,
  N_Γ::Int,
  N_Ω_fine::Int, # validation set, a little finer
  N_Γ_fine::Int,
  N_Ω_test::Int, # test set, very fine, used at the end
  N_Γ_test::Int;
  T=Float32)

  dΩ = Measure(Ω, N_Ω, T=T)
  dΓ = Measure(Γ, N_Γ, T=T)

  dΩ_fine = Measure(Ω, N_Ω_fine, T=T)
  dΓ_fine = Measure(Ω, N_Γ_fine, T=T)

  dΩ_test = Measure(Ω, N_Ω_test, T=T)
  dΓ_test = Measure(Ω, N_Γ_test, T=T)

  O = typeof(Ω)
  B = typeof(Γ)
  M_Ω = typeof(dΩ)
  M_Γ = typeof(dΓ)
  MF_Ω = typeof(dΩ_fine)
  MF_Γ = typeof(dΓ_fine)
  MT_Ω = typeof(dΩ_test)
  MT_Γ = typeof(dΓ_test)
  N = typeof(n̂)

  QuadratureComplex{
    T,O,B,M_Ω,M_Γ,MF_Ω,MF_Γ,MT_Ω,MT_Γ,N}(
    Ω, Γ, dΩ, dΓ, dΩ_fine, dΓ_fine, dΩ_test, dΓ_test, n̂)
end

function QuadratureComplex(
  ::Mabla.MonteCarlo,
  Ω::Triangulation,
  Γ::BoundaryTriangulation,
  n̂::Gridap.CellData.CellField,
  N_Ω_mc::Int,
  N_Γ_mc::Int,
  N_Ω_mc_fine::Int, # validation set, a little finer
  N_Γ_mc_fine::Int,
  N_Ω_mc_test::Int, # test set, very fine, used at the end
  N_Γ_mc_test::Int;
  T=Float32)

  quad_Ω_mc = Quadrature(montecarlo, N_Ω_mc, T=T)
  quad_Γ_mc = Quadrature(montecarlo, N_Γ_mc, T=T)
  dΩ_mc = Measure(Ω, quad_Ω_mc)
  dΓ_mc = Measure(Γ, quad_Γ_mc)

  quad_Ω_mc_fine = Quadrature(montecarlo, N_Ω_mc_fine, T=T)
  quad_Γ_mc_fine = Quadrature(montecarlo, N_Γ_mc_fine, T=T)
  dΩ_mc_fine = Measure(Ω, quad_Ω_mc_fine)
  dΓ_mc_fine = Measure(Ω, quad_Γ_mc_fine)

  quad_Ω_mc_test = Quadrature(montecarlo, N_Ω_mc_test, T=T)
  quad_Γ_mc_test = Quadrature(montecarlo, N_Γ_mc_test, T=T)
  dΩ_mc_test = Measure(Ω, quad_Ω_mc_test)
  dΓ_mc_test = Measure(Ω, quad_Γ_mc_test)

  O = typeof(Ω)
  B = typeof(Γ)
  M_Ω = typeof(dΩ_mc)
  M_Γ = typeof(dΓ_mc)
  MF_Ω = typeof(dΩ_mc_fine)
  MF_Γ = typeof(dΓ_mc_fine)
  MT_Ω = typeof(dΩ_mc_test)
  MT_Γ = typeof(dΓ_mc_test)
  N = typeof(n̂)

  QuadratureComplex{
    T,O,B,M_Ω,M_Γ,MF_Ω,MF_Γ,MT_Ω,MT_Γ,N}(
    Ω, Γ, dΩ_mc, dΓ_mc, dΩ_mc_fine, dΓ_mc_fine, dΩ_mc_test, dΓ_mc_test, n̂)
end

# On the Gridap side for the spatial derivatives, we need to provide option
# for the choice of differentiation mechanism for the spatial derivatives
# For example, we would like to use Finite Differences to make the AD wrt
# parameters pass through faster, but we have to remember that there is a
# discretization error and even consistency error for non-smooth cases
# currently ForwardDiff.jl is being used without chunk - better to have an
# option for the chunk size [for now the chunk size can be made to be the
# dim of ambient space.
# other option is use to the TaylorDiff which is efficient for higher-order
# derivatives - but probably it not ready yet
# we have to check if using finite differences can help for Zygote to be
# used through Gridap

# end # module
