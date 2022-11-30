"""
An operator that given b, returns x such that Ax=b, with A a non-singular matrix

# Fields
- numsetup: numerical setup for Ax=b solver
- transposed_numsetup: numerical setup for transpose(A)x=b solver
- y: preallocated vector to store the result of Ax=b
- x̄: preallocated vector to store the gradient ∂/∂x
"""

struct ImplicitInversor{VectorType}
  numsetup            :: NumericalSetup
  transposed_numsetup :: NumericalSetup
  y                   :: VectorType
  x̄                   :: VectorType
end

function ImplicitInversor(A::AbstractMatrix, solver=LUSolver())
  numsetup = numerical_setup(symbolic_setup(solver, A), A)
  if is_symmetric(A)
    transposed_numsetup=numsetup
  else
    AT=A'
    transposed_numsetup = numerical_setup(symbolic_setup(solver, AT), AT)
  end
end

function ImplicitInversor(A::AbstractSparseMatrix, solver=LUSolver())
  numsetup = numerical_setup(symbolic_setup(solver, A), A)
  if is_symmetric(A)
    transposed_numsetup=numsetup
  else
    if isa(A, SparseMatrixCSC)
      Is, Js, _ = findnz(A)
      AT=sparse(Js, Is, A.nzval)
    else
      AT=A'
    end
    transposed_numsetup = numerical_setup(symbolic_setup(solver, AT), AT)
  end
end

function ImplicitInversor(numsetup, transposed_numsetup)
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

function (iinv::ImplicitInversor{VectorType})(x::VectorType) where VectorType
  solve!(iinv.y, iinv.numsetup, x)
  iinv.y
end

function ChainRulesCore.rrule(iinv::ImplicitInversor{VectorType}, x::VectorType) where VectorType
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
