"""
  An abstract type for any approximation model that is trainable!
  Although FE model is also trainable, here are we are specific to
  models that can be written as a Neural Network or the approximation
  is predominantly via Training i.e. Optimization with problem
  dependent loss function. The implementation can be tested by having
  a polynomial linear combination written as a TrainableModelField.
"""
abstract type TrainableModelField{T} <: Gridap.Fields.Field end

"""
  Given a TrainableModelField, return the number of parameters that
  have to be trained during with the optimization loop.
"""
function num_params(::TrainableModelField)
  Gridap.Helpers.@abstractmethod
end

"""
  Given a TrainableModelField, returns an array with the internal params.
"""
function get_params(::TrainableModelField{T})::AbstractVector{T} where T
  Gridap.Helpers.@abstractmethod
end

"""
  Given a TrainableModelField, and an array of parameter values,
  updates the model with these parameters.
"""
function update_field!(::TrainableModelField,::AbstractVector)
  Gridap.Helpers.@abstractmethod
end

"""
  This is specific to TrainableModelFields which are Neural Networks.
  They are Feed Forward NNs, usually the Fully-connected ones (also
  called as Densely connected), but it can also be linear combinations
  of NNs or even sparsely connected. The activation function can be
  fixed or trainable as well.
"""
abstract type NNField{T} <: TrainableModelField{T} end

"""
  This Trainable model is specific to Flux.jl Dense Neural Networks
  (fully connected MLPs) and the related functionalities. We leverage
  destructure functionality to have mixed gradients woking with
  ForwardDiff.jl, ReverseDiff.jl and use Flux.jl and Optim.jl for optimization.
  Can also use the GalacticOptim.jl package along with ParametersScheduler.jl
"""
struct FluxNNField{T,F,NF,P} <: NNField{T}
  nn :: F # of type Flux.Chain
  nnfield :: NF # this can evaluate the nn at a Gridap Point type
  params :: P # Flux.params of Flux nn_model
  # params are useful for updating the model using a new θ
  θ :: Vector{T}
  nfree :: Int  # number of free parameters
  in_dim :: Int
  out_dim :: Int

  """
    The Floating point type is inherited from that of the nn_model
    in this constructor. This constructor is usually not used directly
    and the FluxNNField is actually build from the NNParamMap, which reuses
    the reference NN information. The constructor that can be used is the
    FluxNNField(m::NNParamMap). Input being a subtype of Flux.Chain,
    can be changed to union Flux.Parallel or Flux.ParallelLinearCombination
  """
  function FluxNNField(nnref::NN) where NN <: Flux.Chain
    # using nn directly is unsafe as mentioned below but as this constructor
    # is intended to be used with destructure as it creates a new neural network
    # nn = nnref
    nn = deepcopy(nnref) # we do a deepcopy here to eliminate the risk
    # multiple FluxNNFields created using a single nnref, this is risky
    # as when we update the model it can update some other FluxNNField
    # which wasn't intended
    ps = Flux.params(nn)
    nfree = sum(length(p) for p in ps)
    T = eltype(nn.layers[end].bias)
    θ = Vector{T}(undef,nfree)
    Paramstoθcopy!(θ, ps)

    in_dim = size(nn.layers[1].weight,2)
    out_dim = size(nn.layers[end].bias,1)
    nnfield(x) = sum(nn(get_array(x))) # this captures nn
    # so when nn is updated this adapts automatically, a closure
    # currently this works only with the

    F = typeof(nn)
    NF = typeof(nnfield)
    P = typeof(ps)

    new{T,F,NF,P}(nn, nnfield, ps, θ, nfree, in_dim, out_dim)
  end

  function FluxNNField(nnpsmap::FluxNNParamMap, v::AbstractVector{T}) where T
    @Gridap.Helpers.check length(v) == nnpsmap.nfree

    nn = nnpsmap.dsnn(v) # works also with Dual Number and ReverseDiff types
    # FluxNNField(nn) # directly doing this doesn't reuse many things
    # from NNParamsMap
    ps = Flux.params(nn)
    nnfield(x) = sum(nn(get_array(x)))

    θ = deepcopy(v) # to avoid dangers in changes in θ due to modifications
    # in v, due to some external effects, but having v directly reduces the
    # memory, this can be a view from the global param vector and changes
    # there reflect immediately here and then have to be synced with params
    # To Think! Is θ even required in FluxNNField? 

    F = typeof(nn)
    NF = typeof(nnfield)
    P = typeof(ps)

    new{T,F,NF,P}(nn,nnfield,ps,θ,nnpsmap.nfree,nnpsmap.in_dim,nnpsmap.out_dim)
  end
end

"""
  Returns the flattened vector of `Flux.params` obtained via `destructure`
"""
function get_params(f::FluxNNField)
  f.θ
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
function update_field!(f::FluxNNField{T}, v::AbstractVector{T}) where T
  f.θ .= v # automatically throws DimensionMismatch error if lengths are unequal
  θtoParamscopy!(f.params,f.θ) # can be replaced by a syncing params method
end

function Gridap.Arrays.return_cache(f::FluxNNField,x::Point)
   return nothing
end

"""
This is currently only aimed at a scalar valued functions.
The dispatch can be based on the the output dimensions of
the nn_model
"""
function Gridap.Arrays.evaluate!(c,f::FluxNNField,x::Point)
  f.nnfield(x)
end

function Gridap.Arrays.return_cache(f::FluxNNField,x::AbstractVector{<:Point})
  T = Gridap.Arrays.return_type(f,x[1]) # is this to support Dual numbers?
  cf = Gridap.Arrays.CachedArray(T,1) # 1. Where we are going to store the result
  cx = Gridap.Arrays.array_cache(x) # 2. The cache to go over the entries of x efficiently
  cc = Gridap.Arrays.CachedArray(eltype(x[1]),2) # 3. Where we are going to
  # store the result of transforming x into flux-friendly format
  cf,cx,cc
end

# this is useful to evaluate at the quadrature points
# additionally for fixed quadrature we have the cc.array saved
# so that we don't have to repeat this conversion every single time
# so under GenericQuadrature we need two partitions
# 1. FixedQuadrature 2. AdaptiveQuadrature
# For AdaptiveQuadrature it would be required to convert every single time
# or have Quadrature in Gridap able to work with vector of SVectors
function Gridap.Arrays.evaluate!(c,f::FluxNNField,x::AbstractVector{<:Point{D}}) where D
   cf,cx,cc = c
   Gridap.Arrays.setsize!(cf,size(x)) # can reuse the return value size, type
   Gridap.Arrays.setsize!(cc,(D,length(x)))

   # Transform Gridap storage of points to Flux storage format
   for i in 1:length(x)
     xi = Gridap.Arrays.getindex!(cx,x,i)
     cc.array[:,i] .= xi.data
   end

   cf.array .= f.nn(cc.array)'
   # best to directly use nn_model rather than use ds_nn_model or nn_func
   # it is efficient and much faster, but this efficiency and speed
   # are not inherited by the temporal or spatial derivative of nn_model
   # *the above performs element-wise copy - have to check if FDAD works fine*

   # the Gradient and Laplacian have their own function so the above
   # problem would be possible only when taking derivative wrt to θ
   # for the loss function
   # As Gridap ws already using this when we tested, may be it's ok
   cf.array
end
# The above even though not useful to evaluate pde loss function
# will be useful for plotting purpose and also for learning the
# existing FE solution, where the loss function doesn't involve derivatives

# cell_array_of_flux_models=lazy_map(MetaFluxModel(), array_of_array_of_params)
# cf=CellField(cell_array_of_flux_models,Triangulation,ReferenceDomain())
# ∫(cf)dΩ

# TO DO: We would also need to cell-wise boolean function, which if true, asks
# to perform NN training for PDE solution on this cell. Otherwise NN on this
# cell need not be trained after training with the existing FE solution. This
# can be decided based on the aposteriori error estimates of the coarse FE
# solution. Based on the error estimates, we could also h-refine cell before
# having a NN on this cell

# only for Real valued functions for now for testing
# we have to overload cfg version functions in src/Fields/AutoDiff.jl
# TO DO: discuss about it!
function gradientₓ(f::Function,x::Point,fx::Number,cfg::ForwardDiff.GradientConfig)
  VectorValue(ForwardDiff.gradient(f, get_array(x), cfg))
end

# # TO DO: have DiffResults API here to use the local order derivatives and primal
# # TO DO: Use the Gridap machinery of FieldGradient API to go the below
# which can reuse the caches and cfg map etc
# # For this we can have the phys_grad_nn_func return both gradient and primal
# # similarly laplacian can return gradient and primal along with laplacian
# # we might have to return a Struct -- TO DO: have to discuss about this
struct GradientFluxNNField{S} <: Gridap.Fields.Field
  phys_grad_nn_func::S
  function GradientFluxNNField(f::FluxNNField{T}) where T
    x_repr = zeros(T, f.in_dim) # a representative for the input vector
    r = sum(zeros(T,f.out_dim)) # scalarized representative of output
    nnfunc(x) = sum(f.nn(get_array(x)))
    cfg = ForwardDiff.GradientConfig(nnfunc, x_repr, ForwardDiff.Chunk{f.in_dim}())
    # test the difference in time and memory between Chunks 1 and input_dim
    # for the whole PINN run and decide whether it would useful!
    phys_grad_nn_func(x) = gradientₓ(nnfunc, x, r, cfg)
    # return value for a particular nn_func remains same over the whole run
    # it might be be unneccessary to go through that path every single time
    S = typeof(phys_grad_nn_func)
    new{S}(phys_grad_nn_func)
  end
end

function Gridap.gradient(f::FluxNNField)
  GradientFluxNNField(f)
end

function Gridap.Arrays.return_cache(f::GradientFluxNNField,x::Point)
  return nothing
end

function Gridap.Arrays.evaluate!(c,f::GradientFluxNNField,x::Point)
  f.phys_grad_nn_func(x)
end
# have just nn_func and not ds_nn_func because
# we are going to construct the model once for each change in θ
# to be done inside the pde_loss and bcs_loss
# next have to write laplacian of flux model
# but what if there is Diffusion matrix coefficient?
# like -∇⋅(A∇u), I think it should work nn_func here is treated as simple
# function
# Remember that field gradient can also be used

function Gridap.Arrays.return_cache(f::GradientFluxNNField,x::AbstractVector{<:Point})
 T = Gridap.Arrays.return_type(f,x[1])
 cf = Gridap.Arrays.CachedArray(T,1) # 1. Where we are going to store the result
 cx = Gridap.Arrays.array_cache(x) # 2. The cache to go over the entries of x efficiently
 cf,cx
end

function Gridap.Arrays.evaluate!(c,f::GradientFluxNNField,x::AbstractVector{<:Point{D}}) where D
  cf, cx = c # cc not being used
  # Gridap.Arrays.setsize!(cf,(D,length(x)))
  Gridap.Arrays.setsize!(cf,size(x)) # works only if FluxModel returns scalar?
  # is the above correct? This should be based on the return type of FluxModel

  # For fixed set of points this is unneccessary repeat
  # for instance fixed quadrature and test set or the plotting set
  # Transform Gridap storage of points to Flux storage format
  for i in 1:length(x)
    xi = Gridap.Arrays.getindex!(cx,x,i)
    cf.array[i] = f.phys_grad_nn_func(xi)
    # evaluation of FluxGradient on a matrix is doesn't inherit the
    # efficiency properties from that of the FluxModel
  end
  cf.array
end

## have to start doing LaplacianFluxModel for PINN of heat equation

# to use HessianConfig, it is better to directly use hessian here
# rather than the approach followed in Gridap
function hessianₓ(f::Function,x::Point,fx::Number,cfg::ForwardDiff.HessianConfig)
  TensorValue(ForwardDiff.hessian(f, get_array(x), cfg))
end

# TO DO: In also GradientFluxModel and HessianFluxModel
# share ForwardDiff config for Gradient and Hessian etc for all FluxModel
# try to have something similar to the autodiff_array_ family to share
# various aspects of ForwardDiff API storage
struct HessianFluxNNField{S} <: Gridap.Fields.Field
  phys_hessian_nn_func::S
  function HessianFluxNNField(f::FluxNNField{T}) where T
    # r = sum(f.nn(zeros(T, f.in_dim))) # this passed through for vector-values too, better to use the out_dim here
    r = sum(zeros(T,f.out_dim)) # only works for scalar valued NNs
    x_repr = zeros(T, f.in_dim) # a representative for the input
    nnfunc(x) = sum(f.nn(get_array(x)))
    cfg = ForwardDiff.HessianConfig(nnfunc, x_repr, ForwardDiff.Chunk{f.in_dim}())
    # test the difference in time and memory between Chunks 1 and input_dim
    # for the whole PINN run and decide whether it would useful!

    phys_hessian_nn_func(x) = hessianₓ(nnfunc, x, r, cfg)
    # return value for a particualr nn_func remains same over the whole run
    # it might be be unneccessary to go through that path every single time
    S = typeof(phys_hessian_nn_func)
    new{S}(phys_hessian_nn_func)
  end
end

function Gridap.laplacian(m::FluxNNField)
  Gridap.tr(Gridap.∇∇(m))
end

function Gridap.∇∇(m::FluxNNField)
  HessianFluxNNField(m)
end

function Gridap.Arrays.return_cache(f::HessianFluxNNField,x::Point)
  return nothing
end

function Gridap.Arrays.evaluate!(c,f::HessianFluxNNField,x::Point)
  f.phys_hessian_nn_func(x)
end

function Gridap.Arrays.return_cache(f::HessianFluxNNField,x::AbstractVector{<:Point})
 T=Gridap.Arrays.return_type(f,x[1])
 cf=Gridap.Arrays.CachedArray(T,1)  # 1. Where we are going to store the result
 cx=Gridap.Arrays.array_cache(x)
 # 2. The cache to go over the entries of x efficiently
 cf,cx
end

function Gridap.Arrays.evaluate!(c,f::HessianFluxNNField,x::AbstractVector{<:Point{D}}) where D
  cf, cx = c # cc not being used
  Gridap.Arrays.setsize!(cf,size(x)) # works only if FluxModel returns scalar?

  for i in 1:length(x)
    xi = Gridap.Arrays.getindex!(cx,x,i)
    cf.array[i] = f.phys_hessian_nn_func(xi) # works only if FluxModel is
    # a scalar valued function
  end
  cf.array
end

# The below are for no allocation in-place copy of
# flattened params (obtained from Optimisers.jl destructure) to Flux params
# The existing copy! from Zygote although is in-place but allocates memory
# due to reshaping probably

# these are useful in updating the FluxModel params when not having AD
# calls over the top, i.e. when we jsut udpate the model after getting back
# the udpated flattened params from Optim or Flux. This doesn't create a new
# model but just updates the params. Ofcourse doesn't work with AD as the
# copy is in-place. For parts where AD would enter we will have to recreate
# the model using the destructured model
@inline function _memseqwisecopy!(
  num_elems::Integer, p::AbstractArray, p_offset::Integer, x::AbstractArray, x_offset::Integer)

  for j in 1:num_elems
    @inbounds p[p_offset + j] = x[x_offset + j]
  end
end

@inline function _memseqwisecopy!(
  num_elems::Integer, p::AbstractArray, x::AbstractArray)

  for j in 1:num_elems
    @inbounds p[j] = x[j]
  end
end

@inline function _memseqwisecopy!(
  num_elems::Integer, p::AbstractArray, p_offset::Integer, x::AbstractArray)

  for j in 1:num_elems
    @inbounds p[p_offset + j] = x[j]
  end
end

@inline function _memseqwisecopy!(
  num_elems::Integer, p::AbstractArray, x::AbstractArray, x_offset::Integer)

  for j in 1:num_elems
    @inbounds p[j] = x[x_offset + j]
  end
end

# has no allocations is about 8-10x faster compared to that of Zygote
# copy flattened params (obtained from destructure) to Flux.params
function θtoParamscopy!(ps::Flux.Params, θ::AbstractVector)
  @assert length(θ) == sum(length(p) for p in ps)
  i = 0
  for p in ps
    l = length(p)
    _memseqwisecopy!(l,p,θ,i)
    i += l
  end
  # ps
end

function Paramstoθcopy!(θ::AbstractVector, ps::Flux.Params)
  @assert length(θ) == sum(length(p) for p in ps)
  i = 0
  for p in ps
    l = length(p)
    _memseqwisecopy!(l,θ,i,p)
    i += l
  end
  # x
end

#= Fixed this! Have a HessianFluxModel to return the hessian

Some notes on why laplacian is not working for the TrainableModelCellField

The problem is when the Gridap.laplacian is called it is asking to perform
∇∇ operator for each Field of the CellField, we haven't defined the ∇∇
operation which is equivalent to Hessian

In case of gradient is just evaluating gradient of Trainable model for which
we already have written the method that it dispatches to.

So instead of laplacian we need to have a method overloading ∇∇
=#

#= due to in-place copy doesn't work directly with AutoDiff packages

function testfunction_usual(θ)
  Mabla.update_models!(uh,θ)
  testfunc(uh)
end


julia> ForwardDiff.gradient(testfunction_usual, θ)
ERROR: MethodError: no method matching update_models!(::TrainableModelCellField{Float32, ReferenceDomain, FluxModel{Float32, Chain{Tuple{Dense{typeof(tanh), Matrix{Float32}, Vector{Float32}}, Dense{typeof(tanh), Matrix{Float32}, Vector{Float32}}, Dense{typeof(identity), Matrix{Float32}, Vector{Float32}}}}, Flux.var"#66#68"{Chain{Tuple{Dense{typeof(tanh), Matrix{Float32}, Vector{Float32}}, Dense{typeof(tanh), Matrix{Float32}, Vector{Float32}}, Dense{typeof(identity), Matrix{Float32}, Vector{Float32}}}}}, Int64}}, ::Vector{ForwardDiff.Dual{ForwardDiff.Tag{typeof(testfunction_usual), Float32}, Float32, 12}})
Closest candidates are:
  update_models!(::TrainableModelCellField{T}, ::AbstractVector{T}) where T at ~/Documents/Special/PhD-learning-work-notes/Work/BadiaLab/Mabla.jl/src/PINNs/TrainableModelCellFields.jl:63
Stacktrace:
 [1] testfunction_usual(θ::Vector{ForwardDiff.Dual{ForwardDiff.Tag{typeof(testfunction_usual), Float32}, Float32, 12}})
   @ Main ./REPL[27]:2
 [2] chunk_mode_gradient(f::typeof(testfunction_usual), x::Vector{Float32}, cfg::ForwardDiff.GradientConfig{ForwardDiff.Tag{typeof(testfunction_usual), Float32}, Float32, 12, Vector{ForwardDiff.Dual{ForwardDiff.Tag{typeof(testfunction_usual), Float32}, Float32, 12}}})
   @ ForwardDiff ~/.julia/packages/ForwardDiff/jJIvy/src/gradient.jl:150
 [3] gradient(f::Function, x::Vector{Float32}, cfg::ForwardDiff.GradientConfig{ForwardDiff.Tag{typeof(testfunction_usual), Float32}, Float32, 12, Vector{ForwardDiff.Dual{ForwardDiff.Tag{typeof(testfunction_usual), Float32}, Float32, 12}}}, ::Val{true})
   @ ForwardDiff ~/.julia/packages/ForwardDiff/jJIvy/src/gradient.jl:21
 [4] gradient(f::Function, x::Vector{Float32}, cfg::ForwardDiff.GradientConfig{ForwardDiff.Tag{typeof(testfunction_usual), Float32}, Float32, 12, Vector{ForwardDiff.Dual{ForwardDiff.Tag{typeof(testfunction_usual), Float32}, Float32, 12}}}) (repeats 2 times)
   @ ForwardDiff ~/.julia/packages/ForwardDiff/jJIvy/src/gradient.jl:17
 [5] top-level scope
   @ REPL[29]:1
 [6] top-level scope
   @ ~/.julia/packages/CUDA/Uurn4/src/initialization.jl:52

julia> using ReverseDiff

julia> ReverseDiff.gradient(testfunction_usual,θ)
ERROR: MethodError: no method matching update_models!(::TrainableModelCellField{Float32, ReferenceDomain, FluxModel{Float32, Chain{Tuple{Dense{typeof(tanh), Matrix{Float32}, Vector{Float32}}, Dense{typeof(tanh), Matrix{Float32}, Vector{Float32}}, Dense{typeof(identity), Matrix{Float32}, Vector{Float32}}}}, Flux.var"#66#68"{Chain{Tuple{Dense{typeof(tanh), Matrix{Float32}, Vector{Float32}}, Dense{typeof(tanh), Matrix{Float32}, Vector{Float32}}, Dense{typeof(identity), Matrix{Float32}, Vector{Float32}}}}}, Int64}}, ::ReverseDiff.TrackedArray{Float32, Float32, 1, Vector{Float32}, Vector{Float32}})
Closest candidates are:
  update_models!(::TrainableModelCellField{T}, ::AbstractVector{T}) where T at ~/Documents/Special/PhD-learning-work-notes/Work/BadiaLab/Mabla.jl/src/PINNs/TrainableModelCellFields.jl:63
Stacktrace:
 [1] testfunction_usual(θ::ReverseDiff.TrackedArray{Float32, Float32, 1, Vector{Float32}, Vector{Float32}})
   @ Main ./REPL[27]:2
 [2] ReverseDiff.GradientTape(f::typeof(testfunction_usual), input::Vector{Float32}, cfg::ReverseDiff.GradientConfig{ReverseDiff.TrackedArray{Float32, Float32, 1, Vector{Float32}, Vector{Float32}}})
   @ ReverseDiff ~/.julia/packages/ReverseDiff/Z4pL0/src/api/tape.jl:199
 [3] gradient(f::Function, input::Vector{Float32}, cfg::ReverseDiff.GradientConfig{ReverseDiff.TrackedArray{Float32, Float32, 1, Vector{Float32}, Vector{Float32}}}) (repeats 2 times)
   @ ReverseDiff ~/.julia/packages/ReverseDiff/Z4pL0/src/api/gradients.jl:22
 [4] top-level scope
   @ REPL[31]:1
 [5] top-level scope
   @ ~/.julia/packages/CUDA/Uurn4/src/initialization.jl:52



=#
