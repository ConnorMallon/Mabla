# LinearSolver hierarchy
# Optimizer ....
abstract type TrainableModel <: Gridap.Fields.Field end

# loss function is going to be a closure that is going
# to encapsulate as captured variables the pde problem
# function create_pde_residual_loss_function(args...)
#   Create mesh, FE spaces, specify BCs, etc.
#    function pde_residual(trainable_model)
#      ∫(.....)
#    end
#    return pde_residual
#

# loss = create_pde_residual_loss_function(args)
# train_model!(m,opt,loss,opt_args,opt_kwargs)

# Output: piece-wise cell function that approximates the PDE
# function train_model!(m::CellField{<:TrainableModel},
#                       opt::Optimizer,
#                       loss::Function,
#                       opt_args...;
#                       opt_kwargs...)

# end

mutable struct FluxModel{M,P,DM,NF,T} <: TrainableModel
  nn_model    ::  M # of type Flux.Chain
  θ           ::  P # a flat vector of nn_model params (Flux.params(nn_model))
  ds_nn_model :: DM # useful for reconstructing the model when θ changes
  nn_func  :: NF # a function cache redefined every time nn_model changes
  fp :: T # floating-point precision
  # can also have length_θ
  # we also need the floating-point precision of the model
  # but do not make the cache and evaluate! functions very specific to type
  # as for ForwardDiff Dual numbers must be accepted
  # it is better we make all floating point types same
  # currently, quadrature seems to be the place where only Float64 is used
  # MonteCarlo Quadratures don't do this
  function FluxModel(nn_model) # TO-THINK: type annotate?
    θ, ds_nn_model = Flux.destructure(nn_model)
    nn_func(x) = sum(nn_model(get_array(x))) # x isa Point
    fp = eltype(θ)
    # would it be better to pass nn_model to nn_func? or captured is fine?
    # collect(x.data) allocates
    # can we have tmpVector here to copy x? can ForwardDiff handle? not req.
    # check how Gridap handles such copying - as Caches are being used!
    # anyways get_array doesn't allocate any memory but we have to work with
    # But we have to note that for Flux, vector of SVectors is slower
    # that Matrix of inputs, is also faster than SMatrix
    # not using nn_model(x)[1] as get_index might
    # have problems with AD sometimes
    M  = typeof(nn_model)
    P  = typeof(θ)
    DM = typeof(ds_nn_model)
    NF = typeof(nn_func)
    T = typeof(fp)
    new{M,P,DM,NF,T}(nn_model, θ, ds_nn_model, nn_func, fp)
  end
end
#=
- At present, restructuring the nn_model using ds_nn_model and updated θ
  creates an entire new nn_model  unfortunately rather than updating the
  parameters
- copy! is slighly more efficient in copying θ (which is just a single flat
  vector) into the Flux.params but since this element-wise copy (still some
  allocations due to the reshape and not using view) ForwardDiff fails with
  this as a Dual number is copied into Float type location of params and gives
  a conversion error. One possible solution is create a FluxModel with type
  Union{Float32/Float64, Dual}, can also have types for the dual and use it,
  this might have type stability issues if the type is not inferred
- For now, everytime θ is updated, we create a new nn_model using
  `nn_model = ds_nn_model(θ)if required`, we note that the new model is referenced to
  nn_model and then we redefine the nn_func or just use nn_model as well
- Hence, so as to not create a nn_model every single time we evaluate at a
  new point, we don't use ds_nn_func(θ,x) = ds_nn_model(θ)(x) anymore
- Flux is most efficient when vector of eval inputs are passed as a single
  Matrix where each column in an eval input
- An other important thing to note is that Flux doesn't reuse any Caches
  for evaluations, so everytime we evaluate a Flux model memory is allocated
  NeuralPDE.jl and DiffEqFlux.jl have a fix for it by have a new NN model
  using `FastDense` and `FastChain` which has the capability to pass Caches
  which can be reused, but they do not have the same interface like destructure
  and optimization as Flux and baked into DiffEqFlux and NeuralPDE. They also use faster approximate versions of tanh and sigmoid, useful for both
  evaluations and faster derivatives.
=#
"""
  Returns the flattened vector of `Flux.params` obtained via `destructure`
"""
function get_params(f::FluxModel)
  f.θ
end

function Gridap.Arrays.return_cache(f::FluxModel,x::Point)
   return nothing
end

function Gridap.Arrays.evaluate!(c,f::FluxModel,x::Point)
  f.nn_func(x)
end

function Gridap.Arrays.return_cache(f::FluxModel,x::AbstractVector{<:Point})
  T=Gridap.Arrays.return_type(f,x[1]) # is this to support Dual numbers?
  cf=Gridap.Arrays.CachedArray(T,1) # 1. Where we are going to store the result
  cx=Gridap.Arrays.array_cache(x) # 2. The cache to go over the entries of x efficiently
  cc=Gridap.Arrays.CachedArray(eltype(x[1]),2) # 3. Where we are going to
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
     xi=Gridap.Arrays.getindex!(cx,x,i)
     cc.array[:,i] .= xi.data
   end
   # TO-DO: can we avoid that f.ds_nn_model allocated
   #        memory internally on each call? Yes! directly using nn_model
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
# existing FE solution, whre the loss function doesn't involve derivatives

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
# we have overload cfg version functions in src/Fields/AutoDiff.jl
# TO DO: discuss about it!
function gradient_new(f::Function,x::Point,fx::Number,cfg::GradientConfig)
  VectorValue(ForwardDiff.gradient(f, get_array(x), cfg))
end

# TO DO: have DiffReults API here to use the local order derivatives and primal
# For this we can have the phys_grad_nn_func return both gradient and primal
# similarly laplacian can return gradient and primal along with laplacian
# we might have to return a Struct -- TO DO: have to discuss about this
struct GradientFluxModel{T<:FluxModel, S} <: Gridap.Fields.Field
  fm::T
  phys_grad_nn_func::S
  function GradientFluxModel(fm::FluxModel)
    F = fm.fp
    input_dim = size(fm.nn_model[1].weight, 2)
    # should be same as the ambient dimension (counting in time, if needed)
    # r = return_value(fm.nn_func, zero(Point{input_dim,F})) # not exported
    r = fm.nn_func(zeros(F,input_dim))

    x_repr = zeros(F, input_dim) # a representative for the input
    cfg = GradientConfig(fm.nn_func, x_repr, Chunk{input_dim}())
    # test the difference in time and memory between Chunks 1 and input_dim
    # for the whole PINN run and decide whether it would useful!

    phys_grad_nn_func(x) = gradient_new(fm.nn_func, x, r, cfg)
    # return value for a particualr nn_func remains same over the whole run
    # it might be be unneccessary to go through that path every single time
    T = typeof(fm)
    S = typeof(phys_grad_nn_func)
    new{T,S}(fm,phys_grad_nn_func)
  end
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
 T=Gridap.Arrays.return_type(f,x[1])
 cf=Gridap.Arrays.CachedArray(T,1)              # 1. Where we are going to store the result
 # cx=Gridap.Arrays.array_cache(x)                # 2. The cache to go over the entries of x efficiently
 cc=Gridap.Arrays.CachedArray(eltype(x[1]),2)   # 3. Where we are going to store the result of
                                  #    transforming x into flux-friendly format
 cf,cx,cc # is cc required here?
end

function Gridap.Arrays.evaluate!(c,f::GradientFluxModel,x::AbstractVector{<:Point{D}}) where D
  cf, cx, cc = c # cc not being used
  # Gridap.Arrays.setsize!(cf,(D,length(x)))
  Gridap.Arrays.setsize!(cf,size(x)) # works only if FluxModel returns scalar?
  # is the above correct? This should be based on the return type of FluxModel
  Gridap.Arrays.setsize!(cc,(D,length(x)))

  # For fixed set of points this is unneccessary repeat
  # for instance fixed quadrature and test set or the plotting set
  # Transform Gridap storage of points to Flux storage format
  for i in 1:length(x)
    xi = Gridap.Arrays.getindex!(cx,x,i)
    cf.array[:,i] .= f.phys_grad_nn_func(xi)
    # evaluation of FluxGradient on a matrix is doesn't inherit the
    # efficiency properties from that of the FluxModel
  end
  cf.array
end

## have to start doing LaplacianFluxModel for PINN of heat equation

# to use HessianConfig, it is better to directly use hessian here
# rather than the approach followed in Gridap
function laplacian_new(f::Function,x::Point,fx::Number,cfg::HessianConfig)
  tr(ForwardDiff.hessian(f, get_array(x), cfg))
end

# TO DO: In also GradientFluxModel and LaplacianFluxModel
# share ForwardDiff config for Gradient and Laplacian etc for all FluxModel
# try to have something similar to the autodiff_array_ family to share
# various aspects of ForwardDiff API storage
struct LaplacianFluxModel{T<:FluxModel, S} <: Gridap.Fields.Field
  fm::T
  phys_laplacian_nn_func::S
  function LaplacianFluxModel(fm::FluxModel)
    F = fm.fp
    input_dim = size(fm.nn_model[1].weight, 2)
    # should be same as the ambient dimension (counting in time, if needed)
    r = fm.nn_func(zeros(F,input_dim))
    x_repr = zeros(F, input_dim) # a representative for the input
    cfg = HessianConfig(fm.nn_func, x_repr, Chunk{input_dim}())
    # test the difference in time and memory between Chunks 1 and input_dim
    # for the whole PINN run and decide whether it would useful!

    phys_laplacian_nn_func(x) = laplacian_new(fm.nn_func, x, r, cfg)
    # return value for a particualr nn_func remains same over the whole run
    # it might be be unneccessary to go through that path every single time
    T = typeof(fm)
    S = typeof(phys_laplacian_nn_func)
    new{T,S}(fm,phys_laplacian_nn_func)
  end
end

function Gridap.Arrays.return_cache(f::LaplacianFluxModel,x::Point)
  return nothing
end

function Gridap.Arrays.evaluate!(c,f::LaplacianFluxModel,x::Point)
  f.phys_laplacian_nn_func(x)
end

function Gridap.Arrays.return_cache(f::LaplacianFluxModel,x::AbstractVector{<:Point})
 T=Gridap.Arrays.return_type(f,x[1])
 cf=Gridap.Arrays.CachedArray(T,1)              # 1. Where we are going to store the result
 # cx=Gridap.Arrays.array_cache(x)                # 2. The cache to go over the entries of x efficiently
 cc=Gridap.Arrays.CachedArray(eltype(x[1]),2)   # 3. Where we are going to store the result of
                                  #    transforming x into flux-friendly format
 cf,cx,cc # is cc required here?
end

function Gridap.Arrays.evaluate!(c,f::LaplacianFluxModel,x::AbstractVector{<:Point{D}}) where D
  cf, cx, cc = c # cc not being used
  Gridap.Arrays.setsize!(cf,size(x)) # works only if FluxModel returns scalar?
  Gridap.Arrays.setsize!(cc,(D,length(x)))

  # For fixed set of points this is unneccessary repeat
  # for instance fixed quadrature and test set or the plotting set
  # Transform Gridap storage of points to Flux storage format
  for i in 1:length(x)
    xi = Gridap.Arrays.getindex!(cx,x,i)
    cf.array[i] = f.phys_laplacian_nn_func(xi) # works only if FluxModel is
    # a scalar valued function
    # evaluation of FluxGradient on a matrix is doesn't inherit the
    # efficiency properties from that of the FluxModel
  end
  cf.array
end
