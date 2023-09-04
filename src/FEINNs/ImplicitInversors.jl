"""
An operator that given b, returns x such that Ax=b, with A a non-singular matrix

# Fields
- numsetup: numerical setup for Ax=b solver
- transposed_numsetup: numerical setup for transpose(A)x=b solver
- y: preallocated vector to store the result of Ax=b
- x̄: preallocated vector to store the gradient ∂/∂x
"""

struct ImplicitInversor{VectorType} <: FEINNType
  numsetup            :: NumericalSetup
  transposed_numsetup :: NumericalSetup
  y                   :: VectorType
  x̄                   :: VectorType
end

function ImplicitInversor(A::AbstractMatrix; solver=LUSolver(), sym_matrix=false)
  numsetup = numerical_setup(symbolic_setup(solver, A), A)
  transposed_numsetup = numsetup
  if !sym_matrix
    AT = A'
    transposed_numsetup = numerical_setup(symbolic_setup(solver, AT), AT)
  end
  n, T = size(A, 1), eltype(A)
  y, x̄ = Vector{T}(undef, n), Vector{T}(undef, n)
  ImplicitInversor(numsetup, transposed_numsetup, y, x̄)
end

function ImplicitInversor(A::AbstractSparseMatrix; solver=LUSolver(), sym_matrix=false)
  numsetup = numerical_setup(symbolic_setup(solver, A), A)
  transposed_numsetup = numsetup
  if !sym_matrix
    AT = SparseMatrixCSC(A')
    transposed_numsetup = numerical_setup(symbolic_setup(solver, AT), AT)
  end
  n, T = size(A, 1), eltype(A)
  y, x̄ = Vector{T}(undef, n), Vector{T}(undef, n)
  ImplicitInversor(numsetup, transposed_numsetup, y, x̄)
end

function (iinv::ImplicitInversor{VectorType})(x::VectorType) where VectorType
  solve!(iinv.y, iinv.numsetup, x)
  iinv.y
end

function ChainRulesCore.rrule(iinv::ImplicitInversor{VectorType}, x::VectorType) where VectorType
  y = iinv(x)
  function implicit_inversor_pullback(ȳ)
    solve!(iinv.x̄, iinv.transposed_numsetup, ȳ)
    NoTangent(), iinv.x̄
  end

  y, implicit_inversor_pullback
end
