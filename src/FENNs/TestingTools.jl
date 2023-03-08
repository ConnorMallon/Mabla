using Gridap.ReferenceFEs

function normdiff(x::Vector{T},y::Vector{T}) where T <: AbstractFloat
  @assert length(x) == length(y)
  tmp = zero(T)
  for i in eachindex(x)
    @inbounds tmp += (x[i] - y[i])^2
  end
  sqrt(tmp)
end

struct AnalyticalExactDiriAuxFuncs{P<:Function,G<:Function}
  ϕ::P # support function
  ḡ::G # lifting of dirichlet data
end

# we want a function in return and not an object
function ScalarValuedNNFunction(nn)
  nnfunc(x) = nn(get_array(x))[1]
  nnfunc
end

struct ComputationalDomain{D}
  domain::NTuple
  function ComputationalDomain(domain::NTuple{L,T}) where {L,T<:Real}
    @assert iseven(L)
    new{L÷2}(domain)
  end
end

function (m::ComputationalDomain{D})(num_cells_per_axis::Int) where D
  partition = ntuple(i->num_cells_per_axis,D)
  model = CartesianDiscreteModel(m.domain,partition)
  model
end

struct QuadratureComplex{T,O,B,M_Ω,M_Γ,MF_Ω,MF_Γ,MT_Ω,MT_Γ,N}
  Ω::O
  Γ::B
  dΩ_mc::M_Ω
  dΓ_mc::M_Γ
  dΩ_mc_fine::MF_Ω
  dΓ_mc_fine::MF_Γ
  dΩ_mc_test::MT_Ω
  dΓ_mc_test::MT_Γ
  n̂::N
end

function QuadratureComplex(
  Ω::Triangulation,
  Γ::BoundaryTriangulation,
  n̂::Gridap.CellData.CellField,
  N_Ω_mc::Int,
  N_Γ_mc::Int,
  N_Ω_mc_fine::Int, # validation set, a little finer
  N_Γ_mc_fine::Int,
  N_Ω_mc_test::Int, # test set, very fine, used at the end
  N_Γ_mc_test::Int;
  T = Float32)

  quad_Ω_mc = Quadrature(montecarlo,N_Ω_mc,T=T)
  quad_Γ_mc = Quadrature(montecarlo,N_Γ_mc,T=T)
  dΩ_mc = Measure(Ω, quad_Ω_mc)
  dΓ_mc = Measure(Γ, quad_Γ_mc)

  quad_Ω_mc_fine = Quadrature(montecarlo,N_Ω_mc_fine,T=T)
  quad_Γ_mc_fine = Quadrature(montecarlo,N_Γ_mc_fine,T=T)
  dΩ_mc_fine = Measure(Ω, quad_Ω_mc_fine)
  dΓ_mc_fine = Measure(Ω, quad_Γ_mc_fine)

  quad_Ω_mc_test = Quadrature(montecarlo,N_Ω_mc_test,T=T)
  quad_Γ_mc_test = Quadrature(montecarlo,N_Γ_mc_test,T=T)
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
      Ω,Γ,dΩ_mc,dΓ_mc,dΩ_mc_fine,dΓ_mc_fine,dΩ_mc_test,dΓ_mc_test,n̂)
end

struct EnergyApproxResultsDiriEnforced{
  F<:AbstractFloat, U<:CellField, T<:Triangulation}

  uh::U
  Ω::T
  θ_init::Vector{F}
  θ::Vector{F}
  loss_optimal::Float64
  history_loss::Vector{Float64}
  history_g_norm::Vector{Float64}
  history_loss_validation::Vector{Float64}
  history_L2error::Vector{Float64}
  history_H1error::Vector{Float64}
  final_loss_test::Float64
  final_L2err_test::Float64
  final_H1err_test::Float64
  history_ADAM_epochs::Vector{NTuple{2,Int}}
  history_LBFGS_epochs::Vector{NTuple{2,Int}}
  total_num_epochs::Int
end

# this is when exact boundary imposition is not considered
struct ApproxResultsWithBCsLosses{
  F<:AbstractFloat, U<:CellField, T<:Triangulation}

  uh::U
  Ω::T
  θ_init::Vector{F}
  θ::Vector{F}
  history_loss::Vector{Float64}
  history_domain_loss::Vector{Float64}
  history_boundary_loss::Vector{Float64}
  history_loss_validation::Vector{Float64}
  history_domain_validation_loss::Vector{Float64}
  history_boundary_validation_loss::Vector{Float64}
  history_L2error::Vector{Float64}
  history_boundary_L2error::Vector{Float64}
  history_H1error::Vector{Float64}
  history_boundary_H1error::Vector{Float64}
end

# for the loss complex we have to divide it into 3 generic parts
# train loss, validation loss, auxillary errors like L2 or H1
# and then test error, auxillary errors come under test but we are
# going to include them into validation case
# all these are functions of flattened parameter vector, θ
struct LossComplex{L<:Function,V<:Function,T<:Function}
  loss::L
  validation_losses::V
  test_losses::T
end
