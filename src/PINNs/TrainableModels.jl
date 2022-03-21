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
function train_model!(m::CellField{<:TrainableModel},
                      opt::Optimizer,
                      loss::Function,
                      opt_args...;
                      opt_kwargs...)

end

mutable struct FluxModel{M,P,DM} <: TrainableModel
  nn_model    ::  M
  θ           ::  P
  ds_nn_model :: DM
  function FluxModel(nn_model) # TO-THINK: type annotate?
    θ, ds_flux_model = Flux.destructure(nn_model)
    M  = typeof(nn_model)
    P  = typeof(θ)
    DM = typeof(ds_flux_model)
    new{M,P,DM}(nn_model,θ,ds_flux_model)
  end
end

function get_params(f::FluxModel)
  f.θ
end

function return_cache(f::FluxModel,x::Point)
   return collect(x.data)
end

function evaluate!(c,f::FluxModel,x::Point)
  # TO-DO: to see whether it is possible to avoid
  #        performing this copy, e.g., can we use SVectors?
  c = x.data
  f.ds_nn_model(f.θ)(c)[1]
end

function return_cache(f::FluxModel,x::AbstractVector{<:Point})
  @assert length(size(x)) == 1
  T=return_type(f,x[1])
  cf=CachedArray(T,N)              # 1. Where we are going to store the result
  cx=array_cache(x)                # 2. The cache to go over the entries of x efficiently
  cc=CachedArray(eltype(x[1]),2)   # 3. Where we are going to store the result of
                                   #    transforming x into flux-friendly format
  cf,cx,cc
end

function evaluate!(c,f::FluxModel,x::AbstractVector{<:Point{D}}) where D
   cf,cx,cc = c
   Gridap.Arrays.setsize!(cf,size(x))
   set_size!(cc,(D,length(x)))

   # Transform Gridap storage of points to Flux storage format
   for i=1:length(x)
     xi=getindex!(cx,x,i)
     cc.array[:,i]=xi.data
   end
   cf.array .= f.ds_nn_model(f.θ)(cc.array)
   cf.array
end

cell_array_of_flux_models=lazy_map(MetaFluxModel(), array_of_array_of_params)
cf=CellField(cell_array_of_flux_models,Triangulation,ReferenceDomain())
∫(cf)dΩ

# TO DO: We would also need to cell-wise boolean function, which if true, asks
# to perform NN training for PDE solution on this cell. Otherwise NN on this
# cell need not be trained after training with the existing FE solution. This
# can be decided based on the aposteriori error estimates of the coarse FE
# solution. Based on the error estimates, we could also h-refine cell before
# having a NN on this cell
