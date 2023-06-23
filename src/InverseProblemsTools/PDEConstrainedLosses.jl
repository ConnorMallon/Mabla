abstract type PDEConstrainedLoss end

"""
An operator that computes the gradient of the loss function with respect to unknown
model parameters for linear PDEs. The bilinear form should be in the form of
`a(ps, u, v)`, and the linear form should be in the form of `l(ps, v)`,
where ps is a tuple of all the unknown model parameters, u is the trial function,
and v is the test function.

# Fields
- bilinear_form: bilinear form of the PDE.
- linear_form: linear form of the PDE.
- trial_space: trial FE space.
- test_space: test FE space.
- loss: loss function that takes in the DoFs of the trial FE space and return the data misfit.
- sym_bilinear: whether the bilinear form is symmetric.
- interpolation_spaces: FE spaces on which to interpolate the unknown model parameters.
- grad_forms: functions for computing the gradient of the loss w.r.t. unknown parameters.
- solver: linear solver for the forward/adjoint problems.
- cache: cache for evaluating the loss and computing the gradients.
"""
struct LinearPDEConstrainedLoss{T<:Real} <: PDEConstrainedLoss
  bilinear_form
  linear_form
  trial_space::FESpace
  test_space::FESpace
  loss
  sym_bilinear::Bool
  interpolation_spaces::Tuple
  grad_forms::Tuple
  solver::LinearSolver
  cache
end

function LinearPDEConstrainedLoss(bilinear_form, linear_form,
                                  trial_space::FESpace, test_space::FESpace,
                                  loss,
                                  interpolation_spaces::Tuple;
                                  grad_forms=nothing,
                                  solver=LUSolver(), sym_bilinear=false)
  T = eltype(get_vector_type(test_space))
  phs = Tuple([FEFunction(space, ones(T, num_free_dofs(space))) for space in interpolation_spaces])
  p̄s = Tuple([zeros(T, num_free_dofs(space)) for space in interpolation_spaces])
  uh = FEFunction(trial_space, zeros(T, num_free_dofs(trial_space)))
  λh = FEFunction(test_space, zeros(T, num_free_dofs(test_space)))
  A = assemble_matrix((u, v) -> bilinear_form(phs, u, v), trial_space, test_space)
  rand!(A.nzval)  # Avoid singular matrix
  numsetup = numerical_setup(symbolic_setup(solver, A), A)
  transposed_numsetup = numsetup
  if !sym_bilinear
    AT = SparseMatrixCSC(A')
    transposed_numsetup = numerical_setup(symbolic_setup(solver, AT), AT)
  end
  a(u, v) = bilinear_form(phs, u, v)
  l(v) = linear_form(phs, v)
  cache = (phs, uh, a, l, numsetup, transposed_numsetup, λh, p̄s)
  if grad_forms === nothing
    res_form(ps, u, v) = bilinear_form(ps, u, v) - linear_form(ps, v)
    grad_forms = Tuple([
      (phs, _, u, v) -> Gridap.gradient(ph -> res_form((phs[1:i-1]..., ph, phs[i+1:end]...), u, v), phs[i])
                       for i in eachindex(phs)])
  end
  LinearPDEConstrainedLoss{T}(bilinear_form, linear_form, trial_space, test_space,
                              loss, sym_bilinear, interpolation_spaces, grad_forms,
                              solver, cache)
end

"""
Compute the data misfit.

# Arguments
- ps: vectors of DoF values of the discretised functions.
"""
function (ll::LinearPDEConstrainedLoss)(ps...)
  phs, uh, a, l, numsetup, _ = ll.cache
  for (i, p) in enumerate(ps)
    phs[i].free_values .= p
  end
  A, b = _assemble_matrix_and_vector(a, l, ll.trial_space, ll.test_space)
  numerical_setup!(numsetup, A)
  solve!(uh.free_values, numsetup, b)
  ll.loss([ph.free_values for ph in phs], uh.free_values)
end

function ChainRulesCore.rrule(ll::LinearPDEConstrainedLoss, ps...)
  phs, uh, a, l, numsetup, transposed_numsetup, λh, p̄s = ll.cache
  for (i, p) in enumerate(ps)
    phs[i].free_values .= p
  end
  A, b = _assemble_matrix_and_vector(a, l, ll.trial_space, ll.test_space)
  numerical_setup!(numsetup, A)
  solve!(uh.free_values, numsetup, b)
  pvs = [ph.free_values for ph in phs]
  j, (∂j_∂ps, ∂j_∂u) = Zygote.withgradient(ll.loss, pvs, uh.free_values)

  function ps_to_j_pullback(j̄)
    if ll.sym_bilinear
      solve!(λh.free_values, numsetup, -∂j_∂u)
    else
      numerical_setup!(transposed_numsetup, sparse(A'))
      solve!(λh.free_values, transposed_numsetup, -∂j_∂u)
    end
    for (i, p̄) in enumerate(p̄s)
      dc = ll.grad_forms[i](phs, get_fe_basis(ll.interpolation_spaces[i]), uh, λh)
      assemble_vector!(dc, p̄, ll.interpolation_spaces[i])
      if ∂j_∂ps !== nothing && ∂j_∂ps[i] !== nothing
        p̄ .= p̄ .+ ∂j_∂ps[i]
      end
      if j̄ != one(j̄)
        p̄ .= j̄ .* p̄
      end
    end
    return _adjoint_tangent(), [copy(p̄) for p̄ in p̄s]...
  end

  return j, ps_to_j_pullback
end

function get_state_function(ll::LinearPDEConstrainedLoss)
  ll.cache[2]
end

function _adjoint_tangent()
  Tangent{LinearPDEConstrainedLoss}(;
    bilinear_form=NoTangent(),
    linear_form=NoTangent(),
    trial_space=NoTangent(),
    test_space=NoTangent(),
    loss=NoTangent(),
    sym_bilinear=NoTangent(),
    interpolation_spaces=NoTangent(),
    grad_forms=NoTangent(),
    solver=NoTangent(),
    cache=NoTangent())
end
