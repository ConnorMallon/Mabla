"""
An operator that computes inv(A)*x efficiently by implicitly inverting A.

# Fields
- A: the nonsingular matrix to be inverted.
- numsetup: numerical setup for matrix A.
- transposed_numsetup: numerical setup for matrix transpose(A).
- y: preallocated vector to store the result of inv(A)*x
- x̄: preallocated vector to store the gradient ∂/∂x
"""

struct ImplicitInversor{T<:Real}
  A::AbstractMatrix{T}
  numsetup::NumericalSetup
  transposed_numsetup::NumericalSetup
  y::Vector{T}
  x̄::Vector{T}
end

function ImplicitInversor(A, solver=LUSolver())
  numsetup = numerical_setup(symbolic_setup(solver, A), A)
  AT = _transpose(A)
  transposed_numsetup = numsetup
  if A !== AT
    transposed_numsetup = numerical_setup(symbolic_setup(solver, AT), AT)
  end
  n, T = size(A, 1), eltype(A)
  y, x̄ = Vector{T}(undef, n), Vector{T}(undef, n)
  ImplicitInversor{T}(A, numsetup, transposed_numsetup, y, x̄)
end

function (iinv::ImplicitInversor)(x)
  solve!(iinv.y, iinv.numsetup, x)
  iinv.y
end

function ChainRulesCore.rrule(iinv::ImplicitInversor, x)
  y = iinv(x)

  function x_to_y_pullback(ȳ)
    solve!(iinv.x̄, iinv.transposed_numsetup, ȳ)
    t = Tangent{ImplicitInversor}(; A=NoTangent(), numsetup=NoTangent(),
                                    y=NoTangent(), x̄=NoTangent(),
                                    transposed_numsetup=NoTangent())
    t, iinv.x̄
  end

  y, x_to_y_pullback
end

function _transpose(A)
  if issymmetric(A)
    return A
  end
  if isa(A, SparseMatrixCSC)
    Is, Js, _ = findnz(A)
    return sparse(Js, Is, A.nzval)
  end
  return A'
end
