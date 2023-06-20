abstract type AdjointOperator end

"""
An operator that computes the gradient of the loss function with respect to unknown
model parameters for linear PDEs. The bilinear form should be in the form of
`a(ps, u, v)`, and the linear form should be in the form of `l(ps, v)`,
where ps is a tuple of all the unknown model parameters, u is the trial function,
and v is the test function.

# Fields
- test_space: test FE space.
- trial_space: trial FE space.
- interpolation_spaces: FE spaces on which to interpolate the unknown model parameters.
- jac_forms: jacobian forms for the unknown model parameters.
- solver: linear solver for the forward/adjoint problems.
- loss: loss function that takes in the DoFs of the trial FE space and return the data misfit.
- bilinear_form: bilinear form of the PDE.
- linear_form: linear form of the PDE.
- cache: cache for evaluating the loss and computing the jacobians.
"""
struct AffineAdjointOperator{T<:Real} <: AdjointOperator
  test_space::FESpace
  trial_space::FESpace
  interpolation_spaces::Tuple
  jac_forms::Tuple
  solver::LinearSolver
  loss
  bilinear_form
  linear_form
  cache
end

function AffineAdjointOperator(test_space::FESpace, trial_space::FESpace,
                               interpolation_spaces::Tuple, jac_forms::Tuple,
                               loss, bilinear_form, linear_form,
                               solver=LUSolver())
  T = eltype(get_vector_type(test_space))
  phs = Tuple([FEFunction(space, rand(T, num_free_dofs(space))) for space in interpolation_spaces])
  p̄s = Tuple([rand(T, num_free_dofs(space)) for space in interpolation_spaces])
  uh = FEFunction(trial_space, rand(T, num_free_dofs(trial_space)))
  λh = FEFunction(test_space, rand(T, num_free_dofs(test_space)))
  A = assemble_matrix((u, v) -> bilinear_form(phs, u, v), trial_space, test_space)
  numsetup = numerical_setup(symbolic_setup(solver, A), A)
  transposed_numsetup, symm_mat = numsetup, true
  if !_isapproxsymmetric(A)
    symm_mat = false
    AT = SparseMatrixCSC(A')
    transposed_numsetup = numerical_setup(symbolic_setup(solver, AT), AT)
  end
  a(u, v) = bilinear_form(phs, u, v)
  l(v) = linear_form(phs, v)
  cache = (phs, uh, a, l, numsetup, transposed_numsetup, λh, p̄s, symm_mat)
  AffineAdjointOperator{T}(test_space, trial_space, interpolation_spaces,
                           jac_forms, solver, loss, bilinear_form, linear_form,
                           cache)
end

"""
Compute the data misfit.

# Arguments
- ps: vectors of DoF values of the discretised functions.
"""
function (op::AffineAdjointOperator)(ps...)
  phs, uh, a, l, numsetup, _ = op.cache
  for (i, p) in enumerate(ps)
    phs[i].free_values .= p
  end
  A, b = assemble_matrix_and_vector(a, l, op.trial_space, op.test_space)
  numerical_setup!(numsetup, A)
  solve!(uh.free_values, numsetup, b)
  op.loss(uh.free_values)
end

function ChainRulesCore.rrule(op::AffineAdjointOperator, ps...)
  phs, uh, a, l, numsetup, transposed_numsetup, λh, p̄s, symm_mat = op.cache
  for (i, p) in enumerate(ps)
    phs[i].free_values .= p
  end
  A, b = assemble_matrix_and_vector(a, l, op.trial_space, op.test_space)
  numerical_setup!(numsetup, A)
  solve!(uh.free_values, numsetup, b)
  j, ∂j_∂u = Zygote.withgradient(op.loss, uh.free_values)

  function ps_to_loss_pullback(j̄)
    if symm_mat
      solve!(λh.free_values, numsetup, -∂j_∂u[1])
    else
      numerical_setup!(transposed_numsetup, sparse(A'))
      solve!(λh.free_values, transposed_numsetup, -∂j_∂u[1])
    end
    for (i, p̄) in enumerate(p̄s)
      dc = op.jac_forms[i](phs, get_fe_basis(op.interpolation_spaces[i]), uh, λh)
      assemble_vector!(dc, p̄, op.interpolation_spaces[i])
      p̄ .= j̄ .* p̄
    end
    return _adjoint_tangent(), p̄s...
  end

  return j, ps_to_loss_pullback
end

function _adjoint_tangent()
  Tangent{AffineAdjointOperator}(;
    test_space=NoTangent(),
    trial_space=NoTangent(),
    interpolation_spaces=NoTangent(),
    jac_forms=NoTangent(),
    solver=NoTangent(),
    loss=NoTangent(),
    bilinear_form=NoTangent(),
    linear_form=NoTangent(),
    cache=NoTangent())
end
