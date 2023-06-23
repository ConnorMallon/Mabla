abstract type ResidualCalculatorType end
struct ForwardAffineResidualCalculator <: ResidualCalculatorType end
struct GenericResidualCalculator <: ResidualCalculatorType end

"""
An operator that given a sequence of arrays of free DoF values, with each array
potentially corresponding to different FE spaces, returns the global
residual vector corresponding to a given residual_form.

Store ingredients for computing PDE residual vector.

# Fields
- assembly_space: A FE space on which to assemble the residual vector.
- interpolation_spaces: The FE spaces to which the interpolated FE functions belong.
- residual_form: A callable object (e.g., a Function) corresponding to the residual form.
  The signature of residual_form is assumed to be residual_form(phs,vh), where phs is a
  tuple of FE functions, and vh is a FE test basis.
- grad_forms: A tuple of callable objects (e.g. Functions) of length(phs) objects,
  that holds the gradient forms corresponding to the derivatives of residual_form w.r.t. to
  each of the functions in phs. The signature of grad_forms[i] is assumed to be (phs,dp,vh),
  where dp is the basis of the FE space where phs[i] belongs, vh is the test FE Function.
"""
struct ResidualCalculator{
  RCT<:ResidualCalculatorType,
  A<:FESpace,
  B<:Tuple{Vararg{FESpace}},
  C,
  D<:Tuple}

  assembly_space::A
  interpolation_spaces::B
  residual_form::C
  grad_forms::D
  cache

  function ResidualCalculator(type::Type{T},
    assembly_space::FESpace,
    interpolation_spaces::Tuple{Vararg{FESpace}},
    residual_form,
    grad_forms::Tuple,
    cache) where {T<:ResidualCalculatorType}
    A = typeof(assembly_space)
    B = typeof(interpolation_spaces)
    C = typeof(residual_form)
    D = typeof(grad_forms)
    new{T,A,B,C,D}(assembly_space,
      interpolation_spaces,
      residual_form,
      grad_forms,
      cache)
  end
end

function ResidualCalculator(
  assembly_space::FESpace,
  interpolation_spaces::Tuple{Vararg{FESpace}},
  residual_form)

  grad_forms = Tuple(
    [(phs, p, v) -> Gridap.gradient(ph -> residual_form((phs[1:i-1]..., ph, phs[i+1:end]...), v), phs[i])
                    for i in eachindex(interpolation_spaces)])

  ResidualCalculator(
    GenericResidualCalculator,
    assembly_space,
    interpolation_spaces,
    residual_form,
    grad_forms,
    _build_cache(assembly_space, interpolation_spaces))
end

function ResidualCalculator(
  assembly_space::FESpace,
  interpolation_spaces::Tuple{Vararg{FESpace}},
  residual_form,
  grad_forms)

  ResidualCalculator(
    GenericResidualCalculator,
    assembly_space,
    interpolation_spaces,
    residual_form,
    grad_forms,
    _build_cache(assembly_space, interpolation_spaces))
end

function ForwardAffineResidualCalculator(
  assembly_space::FESpace,
  interpolation_space::FESpace,
  a,
  l)

  residual_form(u, v) = a(u, v) - l(v)
  grad_form(u, _, v) = a(u, v)
  A, b = _assemble_matrix_and_vector(a, l, interpolation_space, assembly_space)
  r, ū = similar(b), similar(b)
  ResidualCalculator(
    ForwardAffineResidualCalculator,
    assembly_space,
    (interpolation_space,),
    residual_form,
    (grad_form,),
    (A, b, r, ū))
end


"""
Compute the PDE residual vector.

# Arguments
- ps: Vectors of the dof values of the discretised functions.
"""
function (cal::ResidualCalculator)(ps...)
  phs, _ = cal.cache
  for i in eachindex(phs)
    phs[i].free_values .= ps[i]
  end
  rh = cal.residual_form(phs, get_fe_basis(cal.assembly_space))
  assemble_vector(rh, cal.assembly_space)
end

function ChainRulesCore.rrule(cal::ResidualCalculator, ps...)
  fe_spaces, (phs, r̄h) = cal.interpolation_spaces, cal.cache
  r = cal(ps...)  # phs are updated here

  function ps_to_r_pullback(r̄)
    r̄h.free_values .= r̄
    p̄s = [assemble_vector(
      cal.grad_forms[i](phs, get_fe_basis(fe_spaces[i]), r̄h), fe_spaces[i])
      for i in eachindex(phs)]
    return _calculator_tangent(), p̄s...
  end

  return r, ps_to_r_pullback
end

function (cal::ResidualCalculator{ForwardAffineResidualCalculator})(u...)
  @assert length(u) == 1
  A, b, r, _ = cal.cache
  mul!(r, A, first(u))
  r .= r .- b
end

function ChainRulesCore.rrule(cal::ResidualCalculator{ForwardAffineResidualCalculator}, u...)
  @assert length(u) == 1
  (A, b, r, ū) = cal.cache
  mul!(r, A, first(u))
  r .= r .- b

  function u_to_r_pullback(r̄)
    mul!(ū, A', r̄)
    _calculator_tangent(), copy(ū)
  end

  return copy(r), u_to_r_pullback
end


function _build_cache(assem_space, interpol_spaces)
  T = eltype(get_vector_type(assem_space))
  phs = Tuple([FEFunction(space, zeros(T, num_free_dofs(space))) for space in interpol_spaces])
  r̄h = FEFunction(assem_space, zeros(T, num_free_dofs(assem_space)))
  (phs, r̄h)
end

function _calculator_tangent()
  Tangent{ResidualCalculator}(;
    assembly_space=NoTangent(),
    interpolation_spaces=NoTangent(),
    residual_form=NoTangent(),
    grad_forms=NoTangent(),
    cache=NoTangent())
end

function _assemble_matrix_and_vector(a, l, Ug, V0)
  du, dv = get_trial_fe_basis(Ug), get_fe_basis(V0)
  assem = SparseMatrixAssembler(Ug, V0)
  data = collect_cell_matrix_and_vector(Ug, V0, a(du, dv), l(dv), zero(Ug))
  assemble_matrix_and_vector(assem, data)
end
