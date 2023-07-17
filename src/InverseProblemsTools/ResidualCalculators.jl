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
    A, B = typeof(assembly_space), typeof(interpolation_spaces)
    C, D = typeof(residual_form), typeof(grad_forms)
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
  residual_form,
  grad_forms::Tuple=())

  if length(grad_forms) != length(interpolation_spaces)
    grad_forms = Tuple(
    [(phs, p, v) -> Gridap.gradient(ph -> residual_form((phs[1:i-1]..., ph, phs[i+1:end]...), v), phs[i])
                    for i in eachindex(interpolation_spaces)])
  end

  ResidualCalculator(
    GenericResidualCalculator,
    assembly_space,
    interpolation_spaces,
    residual_form,
    grad_forms,
    _build_cache(residual_form, assembly_space, interpolation_spaces))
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
  phs, r, _ = cal.cache
  for i in eachindex(phs)
    update_free_dof_values!(phs[i], ps[i])
  end
  rh = cal.residual_form(phs, get_fe_basis(cal.assembly_space))
  assemble_vector!(rh, r, cal.assembly_space)
end

function ChainRulesCore.rrule(cal::ResidualCalculator, ps...)
  spaces, (phs, r, r̄h, p̄s) = cal.interpolation_spaces, cal.cache
  cal(ps...)  # phs and r are updated here

  function ps_to_r_pullback(r̄)
    update_free_dof_values!(r̄h, r̄, phs[end])  # uh must be the last element of phs
    for (i, space) in enumerate(spaces)
      p̄hi = cal.grad_forms[i](phs, get_fe_basis(space), r̄h)
      if isdefined(p̄s, i)
        assemble_vector!(p̄hi, p̄s[i], space)
      else
        p̄s[i] = assemble_vector(p̄hi, space)
      end
    end
    _calculator_tangent(), p̄s...
  end

  r, ps_to_r_pullback
end

function (cal::ResidualCalculator{ForwardAffineResidualCalculator})(u...)
  @assert length(u) == 1
  A, b, r, _ = cal.cache
  mul!(r, A, first(u))
  r .= r .- b
end

function ChainRulesCore.rrule(cal::ResidualCalculator{ForwardAffineResidualCalculator}, u...)
  @assert length(u) == 1
  A, b, r, ū = cal.cache
  mul!(r, A, first(u))
  r .= r .- b

  function u_to_r_pullback(r̄)
    mul!(ū, A', r̄)
    _calculator_tangent(), ū
  end

  r, u_to_r_pullback
end

function update_free_dof_values!(v̄h::FEFunction, v̄::AbstractVector, vh=nothing)
  copy!(get_free_dof_values(v̄h), v̄)
end

function _build_cache(res_form, assem_space, interpol_spaces)
  phs = Tuple(zero(space) for space in interpol_spaces)
  rh = res_form(phs, get_fe_basis(assem_space))
  r = assemble_vector(rh, assem_space)
  r̄h = FEFunction(assem_space, similar(r))
  p̄s = Vector{AbstractVector{eltype(r)}}(undef, length(phs))
  (phs, r, r̄h, p̄s)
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
