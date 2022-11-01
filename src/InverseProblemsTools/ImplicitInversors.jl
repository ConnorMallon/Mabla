"""
An operator that computes inv(A)*x efficiently by implicitly inverting A.

# Fields
- A: the positive definite matrix to be inverted.
- numsetup: numerical setup for matrix A.
"""

struct ImplicitInversor{T<:Real}
  A::AbstractMatrix{T}
  numsetup::NumericalSetup
end

function ImplicitInversor(A, solver=LUSolver())
  @assert isposdef(A) """Matrix A must be positive definite!"""
  numsetup = numerical_setup(symbolic_setup(solver, A), A)
  ImplicitInversor{eltype(A)}(A, numsetup)
end

function (iinv::ImplicitInversor)(x)
  y = similar(x)
  solve!(y, iinv.numsetup, x)
  y
end

function ChainRulesCore.rrule(iinv::ImplicitInversor, x)
  y = iinv(x)

  function x_to_y_pullback(ȳ)
    x̄ = similar(x)
    solve!(x̄, iinv.numsetup, ȳ)
    Tangent{ImplicitInversor}(; A=NoTangent(), numsetup=NoTangent()), x̄
  end

  y, x_to_y_pullback
end
