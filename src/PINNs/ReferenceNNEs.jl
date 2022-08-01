# we dont use the ReferenceFE because we don't readily have basis of dual
# we just have the neural network constructor
abstract type ReferenceNNE{D} <: GridapType end

# conformity in reference element would be dependent on the activation
# functions used in the construction of the model
# for now we skip the conformity field in the reference element
struct GenericRefNNE{T,D} <: ReferenceNNE{D}
  ndofs::Int
  polytope::Polytope{D}
  nn_model::NNParamMap{T}
  domain_style::Gridap.CellData.DomainStyle

  function GenericRefNNE(
    pol::Polytope{D}, nn_model::NNParamMap{T},
    ds::Gridap.CellData.DomainStyle = Gridap.CellData.ReferenceDomain()
    ) where {D,T}
    new{T,D}(nn_model.nfree, pol, nn_model, ds)
  end
end

function Gridap.Arrays.return_cache(
  a::GenericRefNNE, θ::Vector{T}) where T<:Number
  nothing
end

function Gridap.Arrays.evaluate!(
  cache, a::GenericRefNNE, θ::Vector{T}) where T<:Number
  a(θ)
end

# can have an evaluate method instead if required
function (refnne::GenericRefNNE)(θ::Vector{T}) where T<:Number
  refnne.nn_model(θ)
end

function Gridap.ReferenceFEs.Conformity(refnne::GenericRefNNE,sym::Symbol)
  if sym == :L2
    Gridap.ReferenceFEs.L2Conformity()
  else
    Gridap.Helpers.@unreachable """\n
    It is not possible to use conformity = $sym on a GenericRefNNE with L2 conformity.

    Only conformity = :L2 allowed for this reference NN element.
    """
  end
end

Gridap.CellData.DomainStyle(refnne::GenericRefNNE) = refnne.domain_style

# similar to ReferenceFE, but the difference is that
# the construction of NN is independent of the kind of Polytope
# Polytope information is required only for the transformations between
# physical and reference cells and also for performing numerical integration
function ReferenceNNE(
  model::DiscreteModel,nn_model::NNParamMap,ds::Gridap.CellData.DomainStyle = Gridap.CellData.ReferenceDomain())
  ctype_to_polytope = Gridap.Geometry.get_polytopes(model)
  cell_to_ctype = Gridap.Geometry.get_cell_type(model)
  ctype_to_refnne = map(p->ReferenceNNE(p,nn_model,ds),ctype_to_polytope)
  cell_to_refnne = Gridap.ReferenceFEs.expand_cell_data(ctype_to_refnne,cell_to_ctype)
  cell_to_refnne
end

# Digging into the FESpace constructor for L2 conformity
# FESpace(model,reffe,conformity=:L2))
# args -> NNModelConstructor that is passed to the reffe or passed directly
# kwargs -> conformity=:L2, give error for other for now
# the below is directly the constructor instead of
#= if we have different NN constructors for cells
  D = num_cell_dims(model)
  pol = Polytope(Fill(Gridap.Geometry.HEX_AXIS,D)...)
  T = Float64
  # cell_wise_order = [rand(3:3) for i in 1:num_cells(model)]
  # cell_wise_order = [rand(2:3) for i in 1:num_cells(model)]
  cell_wise_order = [1,2]
  cell_wise_reffe = map(order->Gridap.ReferenceFEs.LagrangianRefFE(T,pol,order),cell_wise_order)
  ptrs = collect(1:num_cells(model))
  cell_reffe = CompressedArray(cell_wise_reffe,ptrs)

  in our case the vector of NN constructors has to passed to the above
  instead of cell_wise_orders to ReferenceNNE

  analyse ReferenceFE(QUAD, Lagrangian(), Float64, 2)

finally this is what we which to construction for NNs as TMCF

FEFunction(V,rand(num_free_dofs(V)))


=#
# ReferenceNNE(model,nn_model) # done above
function ReferenceNNE(
  pol::Polytope,nn_model::NNParamMap, ds::Gridap.CellData.DomainStyle = Gridap.CellData.ReferenceDomain())
  GenericRefNNE(pol,nn_model,ds)
end
# we need a GenericRefNNE following useful entries of GenericRefFE

function Gridap.ReferenceFEs.num_dofs(ref::ReferenceNNE)
  Gridap.Helpers.@abstractmethod
end

function Gridap.ReferenceFEs.get_polytope(ref::ReferenceNNE)
  Gridap.Helpers.@abstractmethod
end

function Gridap.ReferenceFEs.num_dofs(ref::GenericRefNNE)
  ref.ndofs
end

function Gridap.ReferenceFEs.get_polytope(ref::GenericRefNNE)
  ref.polytope
end

# we can see if haing CellFE for NNs would help in anyway or else just
# create use the required consumables directly

get_fp_type(ref::GenericRefNNE{T}) where T = T

isReferenceDomain(ds::Gridap.CellData.DomainStyle) = (ds == Gridap.CellData.ReferenceDomain())

# wrappers for construction reference NN for constructing reference elements

function buildFluxNN(
  model::Gridap.Geometry.DiscreteModel,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{<:Number},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(σ_per_layer)+1))

  throw("Accepting either Float32 or Float64 floating point types only!")
end

function buildFluxNN(
  model::Gridap.Geometry.DiscreteModel,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{Float64},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(σ_per_layer)+1))

  Flux.f64(buildFluxNN(model,nodes_per_hidden_layer,σ_per_layer,out_dim,Float32,layer_wise_bias))
end

"""
  Builds a Fully connected feed-forward Neural network
  with same activation for whole layer, non-trainable
  activation function - plain vanilla. Can accept even
  Fill vector to save memory. Last later has a identity
  activation function, just resulting linear combination
  along with a bias.

  We use model to extract the input_dim for the NN
"""
function buildFluxNN(
  model::Gridap.Geometry.DiscreteModel,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{Float32},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(σ_per_layer)+1))

  Gridap.Helpers.@check length(nodes_per_hidden_layer) == length(σ_per_layer)
  Gridap.Helpers.@check length(layer_wise_bias) == length(σ_per_layer) + 1
  in_dim = num_dims(model)

  num_hidden_layers = length(nodes_per_hidden_layer)
  nn = Flux.Chain()

  if num_hidden_layers==0
    nn = Flux.Chain(nn...,Flux.Dense(in_dim,out_dim,bias=layer_wise_bias[end]))
    return nn
  end

  nn = Flux.Chain(nn...,Flux.Dense(in_dim,nodes_per_hidden_layer[1],σ_per_layer[1],bias=layer_wise_bias[1]))

  for i in 2:num_hidden_layers
    nn = Flux.Chain(nn...,Flux.Dense(nodes_per_hidden_layer[i],nodes_per_hidden_layer[i+1],σ_per_layer[i+1],bias=layer_wise_bias[i]))
  end

  nn = Flux.Chain(nn...,Flux.Dense(nodes_per_hidden_layer[end],out_dim,bias=layer_wise_bias[end])) # identity activation
  nn
end

# since we need not adapt the polynomial features to the Polytope we
# do not need to use the Gridap basis functions

# idea of using Combinatorics is taken from https://discourse.julialang.org/t/generation-of-multivariate-polynomial-basis-with-given-degree/60757/3

"""
  n ∈ N: length of array, i.e., x ∈ Rⁿ
  d ∈ N: degree
  The monomials have no bias, i.e. no constant part.
  Has been optimized for memory.

  usage example
  p = PolynomialFeatures(Float64,2,1)
  nn1 = Flux.Chain(p, Flux.Dense(2,3,tanh),Flux.Dense(3,1))

  # above is similar to
  k(x) = [x[1],x[2]]
  nn2 = Flux.Chain(k,nn1[2:end]...)

  p can be declared once and reused
"""
struct PolynomialFeatures{E} #,V}
  exponents::E
  n::Int
  d::Int
  l::Int
  # cache::V # can also use SVector here if required

  function PolynomialFeatures(n::Int, d::Int)
    _exponents = collect(multiexponents(n, d))
    for k in d-1:-1:1
      _exponents = [_exponents...,collect(multiexponents(n, k))...]
    end
    l = length(_exponents)
    exponents = Vector{typeof(_exponents[1])}(undef,l)
    exponents .= _exponents
    # cache = Vector{T}(undef,length(exponents))
    # new{typeof(exponents),typeof(cache)}(exponents,n,d,l,cache)
    new{typeof(exponents)}(exponents,n,d,l)
  end
end

# we can use the cache function below but length check happens again 
function (p::PolynomialFeatures)(x::AbstractVector{T}) where T
  Gridap.Helpers.@check length(x) == p.n
  tmp = Vector{T}(undef,p.l)
  count = 1
  @inbounds for expon in p.exponents
    tmp[count] = T(1.0)
    for i in 1:p.n
      @inbounds tmp[count] *= x[i]^expon[i]
    end
    count += 1
  end
  tmp
end

function (p::PolynomialFeatures)(cache::AbstractVector{T},x::AbstractVector{T}) where T
  Gridap.Helpers.@check length(x) == p.n
  tmp = cache
  count = 1
  @inbounds for expon in p.exponents
    tmp[count] = T(1.0)
    for i in 1:p.n
      @inbounds tmp[count] *= x[i]^expon[i]
    end
    count += 1
  end
end

function (p::PolynomialFeatures)(x::AbstractMatrix{T}) where T
  Gridap.Helpers.@check size(x,1) == p.n
  tmp = Matrix{T}(undef,p.l,size(x,2))
  for i in 1:size(x,2)
    p(view(tmp,:,i),view(x,:,i))
  end
  tmp
end

function buildFluxNN(
  poly_features::PolynomialFeatures,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{<:Number},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(σ_per_layer)+1))

  throw("Accepting either Float32 or Float64 floating point types only!")
end

function buildFluxNN(
  poly_features::PolynomialFeatures,
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{Float64},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(σ_per_layer)+1))

  Flux.f64(buildFluxNN(poly_features,nodes_per_hidden_layer,σ_per_layer,out_dim,Float32,layer_wise_bias))
end

"""
  For only polynomial model
  buildFluxNN(p,Int[],Function[],1,Float32)
"""
function buildFluxNN(
  poly_features::PolynomialFeatures, # has input dimension info, from model
  nodes_per_hidden_layer::AbstractVector{Int},
  σ_per_layer::AbstractVector{<:Function},
  out_dim::Int,
  ::Type{Float32},
  layer_wise_bias::AbstractVector{Bool} = Fill(true,length(σ_per_layer)+1))

  Gridap.Helpers.@check length(nodes_per_hidden_layer) == length(σ_per_layer)
  Gridap.Helpers.@check length(layer_wise_bias) == length(σ_per_layer) + 1
  in_dim = poly_features.l

  num_hidden_layers = length(nodes_per_hidden_layer)
  nn = Flux.Chain(poly_features)

  if num_hidden_layers==0
    nn = Flux.Chain(nn...,Flux.Dense(in_dim,out_dim,bias=layer_wise_bias[end]))
    return nn
  end

  nn = Flux.Chain(nn...,Flux.Dense(in_dim,nodes_per_hidden_layer[1],σ_per_layer[1],bias=layer_wise_bias[1]))

  for i in 2:num_hidden_layers
    nn = Flux.Chain(nn...,Flux.Dense(nodes_per_hidden_layer[i],nodes_per_hidden_layer[i+1],σ_per_layer[i+1],bias=layer_wise_bias[i]))
  end

  nn = Flux.Chain(nn...,Flux.Dense(nodes_per_hidden_layer[end],out_dim,bias=layer_wise_bias[end])) # identity activation
  nn
end
