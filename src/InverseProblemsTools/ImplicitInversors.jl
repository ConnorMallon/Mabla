"""
An operator that computes inv(A)*x efficiently by implicitly inverting A.

# Fields
- A: the positive definite matrix to be inverted.
- numsetup: numerical setup for matrix A.
- y: preallocated vector to store the result of inv(A)*x
- x̄: preallocated vector to store the gradient ∂/∂x
"""

struct ImplicitInversor{T<:Real}
  A::AbstractMatrix{T}
  numsetup::NumericalSetup
  y::Vector{T}
  x̄::Vector{T}
end

function ImplicitInversor(A, solver=LUSolver())
  @assert isposdef(A) """Matrix A must be positive definite!"""

  numsetup = numerical_setup(symbolic_setup(solver, A), A)
  n, T = size(A, 1), eltype(A)
  y, x̄ = Vector{T}(undef, n), Vector{T}(undef, n)
  ImplicitInversor{T}(A, numsetup, y, x̄)
end

function (iinv::ImplicitInversor)(x)
  solve!(iinv.y, iinv.numsetup, x)
  iinv.y
end

function ChainRulesCore.rrule(iinv::ImplicitInversor, x)
  y = iinv(x)

  function x_to_y_pullback(ȳ)
    solve!(iinv.x̄, iinv.numsetup, ȳ)
    Tangent{ImplicitInversor}(; A=NoTangent(), numsetup=NoTangent()), iinv.x̄
  end

  y, x_to_y_pullback
end
