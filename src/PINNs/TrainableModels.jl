"""
  An abstract type for any approximation model that is trainable!
  Although FE model is also trainable, here are we are specific to
  models that can be written as a Neural Network and the approximation
  is via Training i.e. Optimization with problem dependent loss function
"""
abstract type TrainableModel{T} <: Gridap.Fields.Field end

"""
  Given a TrainableModel, return the number of parameters that
  have to be trained along with the optimization loop.
"""
function num_params(::TrainableModel)
  Gridap.Helpers.@abstractmethod
end

"""
  Given a TrainableModel, returns an array with the internal params.
"""
function get_params(::TrainableModel{T})::AbstractVector{T} where T
  Gridap.Helpers.@abstractmethod
end

"""
  Given a TrainableModel, and an array of parameter values,
  updates the model with these parameters.
"""
function update_model!(::TrainableModel,::AbstractVector)
  Gridap.Helpers.@abstractmethod
end

"""
  This Trainable model is specific to Flux.jl Dense Neural Networks
  (fully connected MLPs) and the related functionalities. We leverage
  destructure functionality to have mixed gradients woking with
  ForwardDiff.jl, ReverseDiff.jl and use Optim.jl for optimization

  This is mutable since the nn_model needs to be updated whenever the
  parameters are updated as we are using destructured model and parameters.
  We still have the nn_model for faster direct evaluations
"""
mutable struct FluxModel{T,DM,N} <: TrainableModel{T}
  nn_model # of type Flux.Chain
  ds_nn_model :: DM # useful for reconstructing the model when θ changes
  nfree :: N # number of free parameters

  # the type of nn_model is not inferred as this creates problems with
  # ForwardDiff, in particular
  # f.nn_model = f.ds_nn_model(ν) results in as error as the type of
  # new nn is not the same as f.nn_model to the core as ν is dualized
  # good to have input_dim and output_dim in the NN cell field so that
  # return_type and a representative input are not computed every single
  # time we run gradient/hessian or assemble ForwardDiff Config

  """
    The Floating point type is inherited from that of the nn_model
    in this constructor
  """
  function FluxModel(nn_model::M) where M <: Flux.Chain # TO-THINK: type annotate?
    θ, ds_nn_model = Flux.destructure(nn_model)
    nfree = length(θ)
    T = eltype(θ)

    DM = typeof(ds_nn_model)
    N = typeof(nfree)
    new{T,DM,N}(nn_model, ds_nn_model, nfree)
  end
end

"""
  Returns the flattened vector of `Flux.params` obtained via `destructure`
"""
function get_params(f::FluxModel)
  θ,_ = Flux.destructure(f.nn_model)
  θ
end

function num_params(f::FluxModel)
  f.nfree
end
"""
  This function should be made such that it allows views of vectors
  view results in a type whose supertype is AbstractArray. The type
  parameter T enforces having same Floating point types throughout.

  In case where the length of the parameters is same for NNs, we can
  have a cache vector to copy the parameters of a specific NN for
  updating the model
"""
function update_model!(f::FluxModel, ν::AbstractVector)
  f.nn_model = f.ds_nn_model(ν)
end

function Gridap.Arrays.return_cache(f::FluxModel,x::Point)
   return nothing
end

"""
This is currently only aimed at a scalar valued functions.
The dispatch can be based on the the output dimensions of
the nn_model
"""
function Gridap.Arrays.evaluate!(c,f::FluxModel,x::Point)
  sum(f.nn_model(get_array(x)))
end

function Gridap.Arrays.return_cache(f::FluxModel,x::AbstractVector{<:Point})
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
function Gridap.Arrays.evaluate!(c,f::FluxModel,x::AbstractVector{<:Point{D}}) where D
   cf,cx,cc = c
   Gridap.Arrays.setsize!(cf,size(x)) # can reuse the return value size, type
   Gridap.Arrays.setsize!(cc,(D,length(x)))

   # Transform Gridap storage of points to Flux storage format
   for i in 1:length(x)
     xi = Gridap.Arrays.getindex!(cx,x,i)
     cc.array[:,i] .= xi.data
   end

   cf.array .= f.nn_model(cc.array)'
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
function _gradient(f::Function,x::Point,fx::Number,cfg::GradientConfig)
  VectorValue(ForwardDiff.gradient(f, get_array(x), cfg))
end

# # TO DO: have DiffReults API here to use the local order derivatives and primal
# # TO DO: Use the Gridap machinery of FieldGradient API to go the below
# which can reuse the caches and cfg map etc
# # For this we can have the phys_grad_nn_func return both gradient and primal
# # similarly laplacian can return gradient and primal along with laplacian
# # we might have to return a Struct -- TO DO: have to discuss about this
struct GradientFluxModel{S} <: Gridap.Fields.Field
  phys_grad_nn_func::S
  function GradientFluxModel(fm::FluxModel{T}) where T
    input_dim = size(fm.nn_model[1].weight, 2)
    # should be same as the ambient dimension (counting in time, if needed)
    # r = return_value(fm.nn_model, zero(Point{input_dim,F})) # not exported
    r = sum(fm.nn_model(zeros(T,input_dim)))

    x_repr = zeros(T, input_dim) # a representative for the input
    cfg = GradientConfig(x->sum(fm.nn_model(get_array(x))), x_repr, Chunk{input_dim}())
    # test the difference in time and memory between Chunks 1 and input_dim
    # for the whole PINN run and decide whether it would useful!
    fmfunc(y) = sum(fm.nn_model(get_array(y)))
    # phys_grad_nn_func(x) = _gradient(fm, x, r, cfg)
    phys_grad_nn_func(x) = _gradient(fmfunc, x, r, cfg)
    # return value for a particular nn_func remains same over the whole run
    # it might be be unneccessary to go through that path every single time
    S = typeof(phys_grad_nn_func)
    new{S}(phys_grad_nn_func)
  end
end

function Gridap.gradient(m::FluxModel)
  GradientFluxModel(m)
end

function Gridap.Arrays.return_cache(f::GradientFluxModel,x::Point)
  return nothing
end

function Gridap.Arrays.evaluate!(c,f::GradientFluxModel,x::Point)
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

function Gridap.Arrays.return_cache(f::GradientFluxModel,x::AbstractVector{<:Point})
 T = Gridap.Arrays.return_type(f,x[1])
 cf = Gridap.Arrays.CachedArray(T,1) # 1. Where we are going to store the result
 cx = Gridap.Arrays.array_cache(x) # 2. The cache to go over the entries of x efficiently
 cf,cx
end

function Gridap.Arrays.evaluate!(c,f::GradientFluxModel,x::AbstractVector{<:Point{D}}) where D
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
function _hessian(f::Function,x::Point,fx::Number,cfg::HessianConfig)
  TensorValue(ForwardDiff.hessian(f, get_array(x), cfg))
end

# TO DO: In also GradientFluxModel and HessianFluxModel
# share ForwardDiff config for Gradient and Hessian etc for all FluxModel
# try to have something similar to the autodiff_array_ family to share
# various aspects of ForwardDiff API storage
struct HessianFluxModel{S} <: Gridap.Fields.Field
  phys_hessian_nn_func::S
  function HessianFluxModel(fm::FluxModel{T}) where T
    input_dim = size(fm.nn_model[1].weight, 2)
    # should be same as the ambient dimension (counting in time, if needed)
    r = sum(fm.nn_model(zeros(T,input_dim)))
    x_repr = zeros(T, input_dim) # a representative for the input
    cfg = HessianConfig(x->sum(fm.nn_model(get_array(x))), x_repr, Chunk{input_dim}())
    # test the difference in time and memory between Chunks 1 and input_dim
    # for the whole PINN run and decide whether it would useful!

    phys_hessian_nn_func(x) = _hessian(y->sum(fm.nn_model(get_array(y))), x, r, cfg)
    # return value for a particualr nn_func remains same over the whole run
    # it might be be unneccessary to go through that path every single time
    S = typeof(phys_hessian_nn_func)
    new{S}(phys_hessian_nn_func)
  end
end

function Gridap.laplacian(m::FluxModel)
  Gridap.tr(Gridap.∇∇(m))
end

function Gridap.∇∇(m::FluxModel)
  HessianFluxModel(m)
end

function Gridap.Arrays.return_cache(f::HessianFluxModel,x::Point)
  return nothing
end

function Gridap.Arrays.evaluate!(c,f::HessianFluxModel,x::Point)
  f.phys_hessian_nn_func(x)
end

function Gridap.Arrays.return_cache(f::HessianFluxModel,x::AbstractVector{<:Point})
 T=Gridap.Arrays.return_type(f,x[1])
 cf=Gridap.Arrays.CachedArray(T,1)  # 1. Where we are going to store the result
 cx=Gridap.Arrays.array_cache(x)
 # 2. The cache to go over the entries of x efficiently
 cf,cx
end

function Gridap.Arrays.evaluate!(c,f::HessianFluxModel,x::AbstractVector{<:Point{D}}) where D
  cf, cx = c # cc not being used
  Gridap.Arrays.setsize!(cf,size(x)) # works only if FluxModel returns scalar?

  for i in 1:length(x)
    xi = Gridap.Arrays.getindex!(cx,x,i)
    cf.array[i] = f.phys_hessian_nn_func(xi) # works only if FluxModel is
    # a scalar valued function
  end
  cf.array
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
