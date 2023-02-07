abstract type NNParamMap{T} <: Gridap.Arrays.Map end

# this is similar to FEBasis in order to construct a FEFunction
# FEBasis isa CellField
# we can observe that that LinearCombinationField is a Field which is a
# subtype of Map
# NNModel cannot be a Field since given a `Point` we cannot return a value
# NNmodel provides the architecture of the NN and given the parameters
# builds the NN
# it can be a Map, which takes in θ - the flattened vector of parameters
# and returns out a NN. This can help in leveraging lazy_map if required
# this indirectly holds the information of the NN architecture
# similar to FEBasis
# given parameters returns a NN which can be evaluated like a function
struct FluxNNParamMap{T,D,N,P,DS} <: NNParamMap{T}
  dsnn::D # Destructured Flux NN, the model to build NN, given the parameters θ
  in_dim::N
  out_dim::N
  nfree::P
  domain_style::DS

  # nn is the Flux Dense or Fully connected MLP Neural Network
  function FluxNNParamMap(nn::F) where F <: Flux.Chain
    θ_init,dsnn = Optimisers.destructure(nn)
    T = eltype(θ_init) # origin_ftype

    if nn.layers[1] isa PolynomialFeatures
      in_dim = nn.layers[1].n
    else
      in_dim = size(nn.layers[1].weight,2)
    end
    out_dim = size(nn.layers[end].bias,1)
    nfree = dsnn.length # can also use length(θ)

    domain_style = Gridap.CellData.ReferenceDomain()

    D = typeof(dsnn)
    N = typeof(in_dim)
    P = typeof(nfree)
    DS = typeof(domain_style)

    θ_init, new{T,D,N,P,DS}(dsnn,in_dim,out_dim,nfree,domain_style)
  end
end

# ideally we should be able to construct these models based on the
# different types of NN architectures available over all the cells
# for same NN architecture over all the cells we just have a single
# entry for the NNMC

function Gridap.Arrays.return_cache(
  a::FluxNNParamMap, θ::Vector{T}) where T<:Number
  nothing
end

function Gridap.Arrays.evaluate!(
  cache, a::FluxNNParamMap, θ::Vector{T}) where T<:Number
  a(θ)
end

# reconstructing a model more 2x expensive than building a new model
# see why this is the case and if possible PR to Flux
# this has to actually return a TrainableModel and not a NN directly
function (a::FluxNNParamMap)(θ::Vector{T}) where {T<:Number}
  nnfield = FluxNNField(a,θ)
  nnfield
end

# this is an inefficient way, as nn model is constructed every single
# the evaluation is performed, but still making it available
function (a::FluxNNParamMap)(θ::Vector{T},x::Point) where T<:Number
  nn = a.dsnn(θ)
  nn(x)
end

# compare the memory allocated for deepcopy(nn) and destructure based
# construction, this would be inline when using other packages

# we need to have a have a FluxPolyNNParamMap and PolyNNField
# for NNs with polynomial features with features coming from Gridap basis
# a different construct is needed to leaverage the direct eveluation
# with the Point type. If we want tuse the existing methodology, we need
# to convert back to Point type from vector, which was converted from Point
# earlier

# we can also have a Parallel connection between Flux NN and Polynomials
# for this we need both nn models to be evaluated in the same way and both
# have to be neural networks

# so it would be best to have basis which can be evaluated at a vector
