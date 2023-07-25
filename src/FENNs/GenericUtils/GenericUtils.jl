# module GenericUtils

using LinearAlgebra
using StaticArrays
using Optim
using ParameterSchedulers
using Flux
# using Mabla.OptimizationUtils

function normdiff(x::Vector{T},y::Vector{T}) where T <: AbstractFloat
  @assert length(x) == length(y)
  tmp = zero(T)
  for i in eachindex(x)
    @inbounds tmp += (x[i] - y[i])^2
  end
  sqrt(tmp)
end

struct LossComplex{L<:Function,V<:Function,T<:Function}
  loss::L
  validation_losses::V
  test_losses::T
end

# we have to be careful with parentmodule as it gives even the submodule names
# and not the pkg name
# for example for CartesianDiscreteModel it returns Gridap.Geometry
function get_opt_pkg_identifier(opt)
  parent_module_name = String(Symbol(Base.parentmodule(typeof(opt))))
  pkg = first(split(parent_module_name,"."))
  pkgname = pkg*"JL"
  eval(Symbol(pkgname))
end

function get_opt_pkg_identifier(opt::ParameterSchedulers.Scheduler)
  opt = opt.optim
  get_opt_pkg_identifier(opt)
end

# can replace both the below by String(Base.nameof(typeof(obj)))
"""
Extracting the name of struct from its instance
"""
function optname(opt)
  return String(typeof(opt).name.name)
end

function optname(opt::ParameterSchedulers.Scheduler)
  return String(typeof(opt.optim).name.name)
end

function get_opt_type(opt)
  typeof(opt)
end

function get_opt_type(opt::ParameterSchedulers.Scheduler)
  typeof(opt.optim)
end

"""
Extracting the order of the optimizer. We follow that optimizer order is
the order of derivatives require in the update step.
"""
function get_opt_order(opt::O) where O <: Optim.AbstractOptimizer
  if O <: Optim.FirstOrderOptimizer
    return 1
  elseif O <: Optim.SecondOrderOptimizer
    return 2
  elseif O <: Optim.ZerothOrderOptimizer
    return 0
  else
    println("Currently the provided optimizer is not supported here")
  end
end

"""
Assuming that all of Flux.jl or Optimisers.jl optimizers are gradient-based.
Also the ParameterSchedulers based on them.
"""
function get_opt_order(opt::O) where O <: Flux.Optimise.AbstractOptimiser
  return 1
end


"""
Precomputing the number of callbacks based on the callback frequency (`cb_freq`).
The start of the optimization is the initialization, which we always include in
the callback.
"""
function num_callbacks(total_epochs::Int, cb_freq::Int)
  if total_epochs == 0 || cb_freq == 0
    return 0
  else
    return div(total_epochs-1,cb_freq) + 2 # adding start and end
  end
end

function evaluate!(
  cache::MVector{D,T}, fs::SVector{D,<:Function}, x::Vector{T}) where {D,T}

  @simd for i in 1:D
    @inbounds cache[i] = fs[i](x)
  end
  cache
end

function printoptstatus(
  iter::Int, val::AbstractFloat, g_norm::AbstractFloat)

  println("value and g_norm at epoch (", iter, "): ", val, ", ", g_norm)
end

function printoptstatus(iter::Int, val::AbstractFloat)
  println("value at epoch (", iter, "): ", val)
end

function norminf(x)
  LinearAlgebra.norm(x,Inf)
end

get_fp_type(x::Type{<:AbstractArray{T}}) where T = T
get_fp_type(x::AbstractArray{T}) where T = T

function weighted_norm(
  r::AbstractVector{T}, p::Real, w::AbstractVector; apply_root::Bool=true
  ) where T

  length(r) == length(w)
  val = zero(T)
  for i in eachindex(r)
    @inbounds val += w[i]*abs(r[i])^p
  end

  if apply_root
    return val^inv(p)
  else
    return val
  end
end

export normdiff, LossComplex, optname, num_callbacks, get_opt_type, get_opt_order, get_opt_pkg_identifier, get_opt_type, printoptstatus, norminf,weighted_norm, get_fp_type
# end # module
