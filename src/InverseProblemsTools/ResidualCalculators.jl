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
"""
struct ResidualCalculator{A<:FESpace,B<:Tuple{Vararg{FESpace}},C}
  assembly_space::A
  interpolation_spaces::B
  residual_form::C
end

"""
Compute the PDE residual vector.

# Arguments
- pfrees: Vectors of free dof values of the discretized functions.
"""
function (cal::ResidualCalculator)(pfrees...)
  phs = map(FEFunction, cal.interpolation_spaces, pfrees)
  rh = cal.residual_form(phs, get_fe_basis(cal.assembly_space))
  assemble_vector(rh, cal.assembly_space)
end

function ChainRulesCore.rrule(cal::ResidualCalculator, pfrees...)
  fe_spaces = cal.interpolation_spaces
  phs = map(FEFunction, fe_spaces, pfrees)
  dv = get_fe_basis(cal.assembly_space)
  rh = cal.residual_form(phs, dv)
  phs_to_rh(phs...) = cal.residual_form(phs, dv)
  triangulations = get_domains(rh)
  residual = assemble_vector(rh, cal.assembly_space)

  function pfrees_to_residual_pullback(r̄)
    r̄h = _restrict_cell_wise_residual(r̄, cal.assembly_space, triangulations)
    cal_jac(i) = jacobian(p -> phs_to_rh(phs[1:i-1]..., p, phs[i+1:end]...), phs[i])
    pjacs = [cal_jac(i) for i in eachindex(phs)]
    p̄hs = [DomainContribution() for _ in eachindex(phs)]
    for i in eachindex(pjacs)
      _eval_then_add_pullback_contribution!(p̄hs[i], pjacs[i], r̄h, triangulations, fe_spaces[i])
    end
    p̄s = [assemble_vector(p̄hs[i], fe_spaces[i]) for i in eachindex(p̄hs)]
    cal_tangent = Tangent{ResidualCalculator}(; interpolation_spaces=NoTangent(),
      assembly_space=NoTangent(), residual_form=NoTangent())
    return cal_tangent, p̄s...
  end

  return residual, pfrees_to_residual_pullback
end


struct TransformSubArrayToArray <: Gridap.Fields.Map end

function Gridap.Arrays.return_cache(m::TransformSubArrayToArray,
  subarrays::Gridap.Fields.ArrayBlock{T,N}) where {T<:SubArray,N}
  i = findfirst(subarrays.touched)
  ai = collect(subarrays.array[i])
  array = Array{typeof(ai),N}(undef, size(subarrays.array))
  for j in eachindex(subarrays.touched)
    if i == j
      array[j] = ai
    elseif subarrays.touched[j]
      array[j] = collect(subarrays.array[j])
    end
  end
  Gridap.Fields.ArrayBlock(array, subarrays.touched)
end

function Gridap.Arrays.evaluate!(cache, m::TransformSubArrayToArray,
  subarrays::Gridap.Fields.ArrayBlock{T,N}) where {T<:SubArray,N}
  # Gridap.Helpers.@check all(cache.touched == subarrays.touched)
  ip = findfirst(subarrays.touched)
  if ip === nothing
    return cache
  end

  parent = subarrays.array[ip].parent'
  for j in eachindex(subarrays.touched)
    if subarrays.touched[j]
      cache.array[j] .= view(parent, subarrays.array[j].indices...)
    end
  end
  cache
end

function _eval_then_add_pullback_contribution!(p̄h, jac, r̄h, trians, fe_space)
  for trian in trians
    if isa(fe_space, MultiFieldFESpace)
      sub2array = TransformSubArrayToArray()
      cache = Gridap.Arrays.return_cache(sub2array, first(jac[trian]))
      function transform_then_evaluate(sub_mat_block, vec_block)
        mat_block = Gridap.Arrays.evaluate!(cache, sub2array, sub_mat_block)
        mat_block * vec_block
      end
      contri = lazy_map(transform_then_evaluate, jac[trian], r̄h[trian])
    else
      contri = lazy_map(*, lazy_map(transpose, jac[trian]), r̄h[trian])
    end
    add_contribution!(p̄h, trian, contri)
  end
end

function _restrict_cell_wise_residual(r̄, fe_space, triangulations)
  r̄h_func = FEFunction(fe_space, r̄)
  cell_dof_vals = get_cell_dof_values(r̄h_func)
  r̄h = DomainContribution()
  for trian in triangulations
    cell_ids = _compute_cell_ids(r̄h_func, trian)
    add_contribution!(r̄h, trian, cell_dof_vals[cell_ids])
  end
  return r̄h
end
