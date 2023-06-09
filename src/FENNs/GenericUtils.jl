module GenericUtils

using LinearAlgebra, DataFrames, BSON, Plots, StatsPlots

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
function get_pkg_identifier(obj)
  parent_module_name = String(Symbol(Base.parentmodule(typeof(obj))))
  pkg = first(split(parent_module_name,"."))
  Symbol(pkg)
end


# can replace both the below by String(Base.nameof(typeof(obj)))
"""
Extracting the name of struct from its instance
"""
function structname(opt::Optim.AbstractOptimizer)
  return String(typeof(opt).name.name)
end

function structname(opt::ParameterSchedulers.Scheduler)
  return String(typeof(opt.optim).name.name)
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
"""
function get_opt_order(opt::ParameterSchedulers.Scheduler)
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

for i in 1:length(v)
  println(v[i])
end

export normdiff, LossComplex, structname, num_callbacks

end # module
