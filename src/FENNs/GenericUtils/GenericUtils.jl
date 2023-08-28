module GenericUtils

using LinearAlgebra
using StaticArrays
using Optim
using ParameterSchedulers
using Flux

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

end # module
