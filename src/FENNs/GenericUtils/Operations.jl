###############################################################
# Unary operators
###############################################################

# the operations here do not take care of overflow and underflow

# These functions should actually exist in Gridap, but for time being
# available here directly to postpone generalization to Gridap.TensorValues
# the usage is with the function composition operator ∘ (\circ)

function sum_abs²(x::VectorValue{D,T}) where {D,T}
  sum = zero(T)
  @inbounds for a in x
      sum = sum + a*a
  end
  sum
end

function sum_abs(x::VectorValue{D,T}) where {D,T}
  sum = zero(T)
  @inbounds for a in x
      sum = sum + abs(a)
  end
  sum
end

function sum_absᵖ(x::VectorValue{D,T},p::Real) where {D,T}
  sum = zero(T)
  @inbounds for a in x
      sum = sum + abs(a)^p
  end
  sum
end
