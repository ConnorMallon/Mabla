"""
  This Trainable model is specific to Flux.jl Dense neural networks (fully
  connected MLPs) and the related functionalities. We leverage destructure
  functionality to have mixed gradients woking with ForwardDiff.jl,
  ReverseDiff.jl and use Flux.jl and Optim.jl for optimization.
"""
struct FluxNNField{NTS,T,D,V,M,N,P} <: NNField{NTS,M,V,T}
  nn::N
  ps::P # Flux params, not flattened
  nfree::Int
  in_dim::Int
  out_dim::Int

  """
    The Floating point type is inherited from that of the nn_model
    in this constructor. This constructor is usually not used directly
    and the FluxNNField is actually build from the NNParamMap, which reuses
    the reference NN information. The constructor that can be used is the
    FluxNNField(m::NNParamMap). Input being a subtype of Flux.Chain,
    can be changed to union Flux.Parallel or Flux.ParallelLinearCombination
  """
  function FluxNNField(
    nnpsmap::FluxNNParamMap{NTS},
    v::AbstractVector{T}) where {NTS,T}

    @Gridap.Helpers.check length(v) == nnpsmap.nfree

    nn = nnpsmap.model(v)
    ps = Flux.params(nn)

    M = typeof(nnpsmap)
    N = typeof(nn)
    V = typeof(v)
    P = typeof(ps)

    new{NTS,T,nnpsmap.out_dim,V,M,N,P}(nn,ps,nnpsmap.nfree,nnpsmap.in_dim,nnpsmap.out_dim)
  end
end

function FluxNNField(nn::NN) where NN <: Flux.Chain
  bblocks = FluxNNBuildingBlocks(nn)
  FluxNNField(bblocks)
end

function FluxNNField(b::FluxNNBuildingBlocks)
  nnparammap = FluxNNParamMap(bblocks)
  FluxNNField(nnparammap,get_params(bblocks))
end

# Flux.jl automatically updates the trainable state of NN, if required

function (nnfield::FluxNNField)(p::Point)
  x = get_array(p)
  nnfield(x)
end

function (nnfield::FluxNNField{NTS,T,1})(x::AbstractVector) where {NTS,T}
  nnfield.nn(x)[1]
end

function (nnfield::FluxNNField)(x::AbstractVecOrMat)
  nnfield.nn(x)
end

"""
  Returns the flattened vector of `Flux.params` obtained via `destructure`
"""

function get_flux_params(f::FluxNNField)
  f.ps
end

# we no longer store the flattened parameters inside FluxNNField
# to get rid of the unnecessary memory, consumed every epoch
function get_params(f::FluxNNField{NTS,T,D,V}) where {NTS,T,D,V}
  θ = V(undef,num_params(f))
  get_params!(θ,f)
  θ
end

function get_params!(θ, f::FluxNNField)
  ps = get_flux_params(f)
  Paramstoθcopy!(θ,ps)
end

# probably better to change to number of free params, if we want free params
function num_params(f::FluxNNField)
  f.nfree
end

"""
  When the floating point types of the FluxNNField and ν a new vector
  of flattened parameters, the copy happens. For dual numbers or
  ReverseDiff a new FluxNNField needs to be constructed for things to AD
  to work properly. The below has no allocations.
"""
function update_field!(
  f::FluxNNField{NTS,T1}, θ::AbstractVector{T2}
  ) where {NTS, T1 <: AbstractFloat, T2 <: AbstractFloat}

  θtoParamscopy!(f.ps,θ)
end
