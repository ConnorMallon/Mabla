"""
  This is specific to TrainableModelFields which are Neural Networks. They are
  feed forward NNs, usually the fully-connected ones (also called as densely
  connected), but it can also be linear combinations of NNs or even sparsely
  connected. The activation function can be fixed or trainable as well.
"""
abstract type NNField{NTS,T,D,M,V} <: TrainableModelField{NTS,T,D,M,V} end

get_params_eltype(::NNField{NTS,T}) where {NTS,T} = T

function Gridap.Arrays.return_cache(f::NNField,x::Point)
   return nothing
end

function Gridap.Arrays.evaluate!(c,f::NNField,x::Point)
  f(x)
end

function Gridap.Arrays.return_cache(f::NNField,x::AbstractVector{<:Point})
  # if length(x) == 0
  #   sample_x = zero(eltype(x))
  # else
  #   sample_x = first(x)
  # end
  sample_x = Gridap.Arrays.testitem(x) # does the above
  T = Gridap.Arrays.return_type(f,sample_x) # is this to support Dual numbers?
  cf = Gridap.Arrays.CachedArray(T,1) # 1. Where we are going to store the result
  cx = Gridap.Arrays.array_cache(x) # 2. The cache to go over the entries of x efficiently
  cc = Gridap.Arrays.CachedArray(eltype(sample_x),2) # 3. Where we are going to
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
function Gridap.Arrays.evaluate!(c,f::NNField,x::AbstractVector{<:Point{D}}) where D
   cf,cx,cc = c
   Gridap.Arrays.setsize!(cf,size(x)) # can reuse the return value size, type
   Gridap.Arrays.setsize!(cc,(D,length(x)))

   # Transform Gridap storage of points to Flux storage format
   for i in 1:length(x)
     xi = Gridap.Arrays.getindex!(cx,x,i)
     cc.array[:,i] .= xi.data
   end

   cf.array .= f(cc.array)'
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
function gradientₓ(f,x::Point,fx::Number,cfg::ForwardDiff.GradientConfig)
  VectorValue(ForwardDiff.gradient(f, get_array(x), cfg))
end

# # TO DO: have DiffResults API here to use the local order derivatives and primal
# # TO DO: Use the Gridap machinery of FieldGradient API to go the below
# which can reuse the caches and cfg map etc
# # For this we can have the phys_grad_nn_func return both gradient and primal
# # similarly laplacian can return gradient and primal along with laplacian
# # we might have to return a Struct -- TO DO: have to discuss about this
struct GradientNNField{F,SG<:DiffTool,G} <: Gridap.Fields.Field
  phys_grad_nn_func::G
end

function GradientNNField(f::NNField{MutatingTrainableState})
  Gridap.Helpers.@notimplemented
end

# fall back with ForwardDiff
function GradientNNField(f::NNField{ConstantTrainableState,T}) where {T}
  x_repr = zeros(T, f.in_dim) # a representative for the input vector
  r = sum(zeros(T,f.out_dim)) # scalarized representative of output
  cfg = ForwardDiff.GradientConfig(f, x_repr, ForwardDiff.Chunk{f.in_dim}())
  # test the difference in time and memory between Chunks 1 and input_dim
  # for the whole PINN run and decide whether it would useful!
  phys_grad_nn_func(x) = gradientₓ(f, x, r, cfg)
  # return value for a particular nn_func remains same over the whole run
  # it might be be unneccessary to go through that path every single time
  G = typeof(phys_grad_nn_func)
  F = typeof(f)
  SG = typeof(get_∂ₓ(f))
  GradientNNField{F,SG,G}(phys_grad_nn_func)
end

function Gridap.gradient(f::NNField)
  GradientNNField(f)
end

function Gridap.Arrays.return_cache(f::GradientNNField,x::Point)
  return nothing
end

function Gridap.Arrays.evaluate!(c,f::GradientNNField,x::Point)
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

function Gridap.Arrays.return_cache(f::GradientNNField,x::AbstractVector{<:Point})
 T = Gridap.Arrays.return_type(f,x[1])
 cf = Gridap.Arrays.CachedArray(T,1) # 1. Where we are going to store the result
 cx = Gridap.Arrays.array_cache(x) # 2. The cache to go over the entries of x efficiently
 cf,cx
end

function Gridap.Arrays.evaluate!(c,f::GradientNNField,x::AbstractVector{<:Point{D}}) where D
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

# Should the trainable state be mutating when taking spatial derivatives?
struct HessianNNField{F,H} <: Gridap.Fields.Field
  phys_hessian_nn_func::H
  function HessianNNField(f::NNField{NTS,T}) where {NTS,T}
    # r = sum(f.nn(zeros(T, f.in_dim))) # this passed through for vector-values too, better to use the out_dim here
    r = sum(zeros(T, f.out_dim)) # only works for scalar valued NNs
    x_repr = zeros(T, f.in_dim) # a representative for the input

    cfg = ForwardDiff.HessianConfig(f, x_repr, ForwardDiff.Chunk{f.in_dim}())
    # test the difference in time and memory between Chunks 1 and input_dim
    # for the whole PINN run and decide whether it would useful!

    phys_hessian_nn_func(x) = hessianₓ(f, x, r, cfg)
    # return value for a particualr nn_func remains same over the whole run
    # it might be be unneccessary to go through that path every single time
    H = typeof(phys_hessian_nn_func)
    F = typeof(f)
    new{F,H}(phys_hessian_nn_func)
  end
end

function Gridap.laplacian(m::NNField)
  Gridap.tr(Gridap.∇∇(m))
end

function Gridap.∇∇(m::NNField)
  HessianNNField(m)
end

function Gridap.Arrays.return_cache(f::HessianNNField,x::Point)
  return nothing
end

function Gridap.Arrays.evaluate!(c,f::HessianNNField,x::Point)
  f.phys_hessian_nn_func(x)
end

function Gridap.Arrays.return_cache(f::HessianNNField,x::AbstractVector{<:Point})
  T = Gridap.Arrays.return_type(f,x[1])
  cf = Gridap.Arrays.CachedArray(T,1)
  # 1. Where we are going to store the result
  cx = Gridap.Arrays.array_cache(x)
  # 2. The cache to go over the entries of x efficiently
  cf,cx
end

function Gridap.Arrays.evaluate!(c,f::HessianNNField,x::AbstractVector{<:Point{D}}) where D
  cf, cx = c # cc not being used
  Gridap.Arrays.setsize!(cf,size(x)) # works only if FluxModel returns scalar?

  for i in 1:length(x)
    xi = Gridap.Arrays.getindex!(cx,x,i)
    cf.array[i] = f.phys_hessian_nn_func(xi) # works only if FluxModel is
    # a scalar valued function
  end
  cf.array
end
