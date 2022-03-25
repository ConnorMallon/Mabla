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

mutable struct FluxModel{M,P,DF} <: TrainableModel
  nn_model    ::  M
  θ           ::  P
  ds_nn_func  :: DF
  function FluxModel(nn_model) # TO-THINK: type annotate?
    θ, ds_nn_model = Flux.destructure(nn_model)
    ds_nn_func(x,θ) = ds_nn_model(θ)(x)
    M  = typeof(nn_model)
    P  = typeof(θ)
    DF = typeof(ds_nn_func)
    new{M,P,DF}(nn_model,θ,ds_nn_func)
  end
end

function get_params(f::FluxModel)
  f.θ
end

function Gridap.Arrays.return_cache(f::FluxModel,x::Point)
   return nothing
end

function Gridap.Arrays.evaluate!(c,f::FluxModel,x::Point)
  f.ds_nn_func(get_array(x), f.θ)[1]
end

function Gridap.Arrays.return_cache(f::FluxModel,x::AbstractVector{<:Point})
  T=Gridap.Arrays.return_type(f,x[1])
  cf=Gridap.Arrays.CachedArray(T,1)              # 1. Where we are going to store the result
  cx=Gridap.Arrays.array_cache(x)                # 2. The cache to go over the entries of x efficiently
  cc=Gridap.Arrays.CachedArray(eltype(x[1]),2)   # 3. Where we are going to store the result of
                                   #    transforming x into flux-friendly format
  cf,cx,cc
end

function Gridap.Arrays.evaluate!(c,f::FluxModel,x::AbstractVector{<:Point{D}}) where D
   cf,cx,cc = c
   Gridap.Arrays.setsize!(cf,size(x))
   Gridap.Arrays.setsize!(cc,(D,length(x)))

   # Transform Gridap storage of points to Flux storage format
   for i=1:length(x)
     xi=Gridap.Arrays.getindex!(cx,x,i)
     cc.array[:,i] .= xi.data
   end
   # TO-DO: can we avoid that f.ds_nn_model allocated
   #        memory internally on each call?
   cf.array .= f.ds_nn_func(cc.array, f.θ)'
   cf.array
end

# cell_array_of_flux_models=lazy_map(MetaFluxModel(), array_of_array_of_params)
# cf=CellField(cell_array_of_flux_models,Triangulation,ReferenceDomain())
# ∫(cf)dΩ

# TO DO: We would also need to cell-wise boolean function, which if true, asks
# to perform NN training for PDE solution on this cell. Otherwise NN on this
# cell need not be trained after training with the existing FE solution. This
# can be decided based on the aposteriori error estimates of the coarse FE
# solution. Based on the error estimates, we could also h-refine cell before
# having a NN on this cell

struct GradientFluxModel{T<:FluxModel, S} <: Gridap.Fields.Field
  fm::T
  phys_grad_ds_nn_func::S
  function GradientFluxModel(fm::FluxModel)
    phys_grad_ds_nn_func=gradient(x->fm.ds_nn_func(x,fm.θ))
    T=typeof(fm)
    S=typeof(phys_grad_ds_nn_func)
    new{T,S}(fm,phys_grad_ds_nn_func)
  end
end

function Gridap.Arrays.return_cache(f::GradientFluxModel,x::Point)
  return nothing
end

function Gridap.Arrays.evaluate!(c,f::GradientFluxModel,x::Point)
 gradient()
end

function Gridap.Arrays.return_cache(f::GradientFluxModel,x::AbstractVector{<:Point})
 T=Gridap.Arrays.return_type(f,x[1])
 cf=Gridap.Arrays.CachedArray(T,1)              # 1. Where we are going to store the result
 cx=Gridap.Arrays.array_cache(x)                # 2. The cache to go over the entries of x efficiently
 cc=Gridap.Arrays.CachedArray(eltype(x[1]),2)   # 3. Where we are going to store the result of
                                  #    transforming x into flux-friendly format
 cf,cx,cc
end

function Gridap.Arrays.evaluate!(c,f::GradientFluxModel,x::AbstractVector{<:Point{D}}) where D
  cf,cx,cc = c
  Gridap.Arrays.setsize!(cf,size(x))
  Gridap.Arrays.setsize!(cc,(D,length(x)))

  # Transform Gridap storage of points to Flux storage format
  for i=1:length(x)
    xi=Gridap.Arrays.getindex!(cx,x,i)
    cc.array[:,i] .= xi.data
  end
  # TO-DO: can we avoid that f.ds_nn_model allocated
  #        memory internally on each call?
  cf.array .= f.ds_nn_model(f.θ)(cc.array)'
  cf.array
end
