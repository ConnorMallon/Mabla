abstract type FluxNNField{
  NTS,T,D,V,SG<:DiffTool,NPM,M,P} <: NNField{NTS,T,D,NPM,V} end

"""
  This Trainable model is specific to Flux.jl Dense neural networks (fully
  connected MLPs) and the related functionalities. We leverage destructure
  functionality to have mixed gradients woking with ForwardDiff.jl,
  ReverseDiff.jl and use Flux.jl and Optim.jl for optimization.
"""
struct FluxCTSNNField{
  T,D,V,SG,NPM,M,P
  } <: FluxNNField{ConstantTrainableState,T,D,V,SG,NPM,M,P}

  nn::M
  ps::P # Flux params, not flattened
  nfree::Int
  in_dim::Int
  out_dim::Int
  ∂ₓ::SG

  """
    The Floating point type is inherited from that of the nn_model
    in this constructor. This constructor is usually not used directly
    and the FluxNNField is actually build from the NNParamMap, which reuses
    the reference NN information. The constructor that can be used is the
    FluxNNField(m::NNParamMap). Input being a subtype of Flux.Chain,
    can be changed to union Flux.Parallel or Flux.ParallelLinearCombination
  """
  function FluxCTSNNField(
    nnpsmap::FluxCTSNNParamMap{M,P,T1,N,SG},
    v::AbstractVector{T2}) where {M,P,T1,N,SG,T2}

    @Gridap.Helpers.check length(v) == nnpsmap.nfree

    nn = nnpsmap.model(v)
    ps = Flux.params(nn)

    Mnew = typeof(nn)
    V = typeof(v)
    Pnew = typeof(ps)
    NPM = typeof(nnpsmap)

    new{T2,nnpsmap.out_dim,V,SG,NPM,Mnew,Pnew}(nn,ps,nnpsmap.nfree,nnpsmap.in_dim,nnpsmap.out_dim,nnpsmap.∂ₓ)
  end
end

function FluxCTSNNField(
  nn::N, ∂ₓ::DiffTool) where N <: Flux.Chain

  dsnn = DestructuredFluxNN(nn)
  nnparammap = FluxNNParamMap(dsnn,∂ₓ)
  FluxCTSNNField(nnparammap, get_params(dsnn))
end

function FluxCTSNNField(dsnn::DestructuredFluxNNwithCTS)
  nnparammap = FluxNNParamMap(dsnn)
  FluxCTSNNField(nnparammap,get_params(dsnn))
end

function (a::FluxCTSNNParamMap)(θ::AbstractVector{T}) where {T<:Number}
  nnfield = FluxCTSNNField(a,θ)
  nnfield
end

function (nnfield::FluxCTSNNField)(p::Point)
  x = get_array(p)
  nnfield(x)
end

function (nnfield::FluxCTSNNField{T,1})(x::AbstractVector) where {T}
  nnfield.nn(x)[1]
end

function (nnfield::FluxCTSNNField)(x::AbstractVecOrMat)
  nnfield.nn(x)
end

"""
  Returns the flattened vector of `Flux.params` obtained via `destructure`
"""

function get_flux_params(f::FluxCTSNNField)
  f.ps
end

function get_∂ₓ(f::FluxCTSNNField)
  f.∂ₓ
end

# we no longer store the flattened parameters inside FluxNNField
# to get rid of the unnecessary memory, consumed every epoch
function get_params(f::FluxCTSNNField{T,D,V}) where {T,D,V}
  θ = V(undef,num_params(f))
  get_params!(θ,f)
  θ
end

function get_params!(θ, f::FluxCTSNNField)
  ps = get_flux_params(f)
  Paramstoθcopy!(θ,ps)
end

# probably better to change to number of free params, if we want free params
function num_params(f::FluxCTSNNField)
  f.nfree
end

"""
  When the floating point types of the FluxNNField and ν a new vector
  of flattened parameters, the copy happens. For dual numbers or
  ReverseDiff a new FluxNNField needs to be constructed for things to AD
  to work properly. The below has no allocations.
"""
function update_field!(
  f::FluxCTSNNField{T1}, θ::AbstractVector{T2}
  ) where {T1 <: AbstractFloat, T2 <: AbstractFloat}

  θtoParamscopy!(f.ps,θ)
end
