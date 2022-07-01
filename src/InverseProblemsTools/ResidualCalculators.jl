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
    p̄hs = [DomainContribution() for _ in eachindex(phs)]
    if isa(cal.assembly_space, MultiFieldFESpace)
      _multi_field_cellwise_pullbacks!(p̄hs, r̄h, phs, fe_spaces, phs_to_rh, triangulations)
    else
      _single_field_cellwise_pullbacks!(p̄hs, r̄h, phs, phs_to_rh, triangulations)
    end
    p̄s = [assemble_vector(p̄hs[i], fe_spaces[i]) for i in eachindex(p̄hs)]
    return _calculator_tangent(), p̄s...
  end

  return residual, pfrees_to_residual_pullback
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

function _single_field_cellwise_pullbacks!(p̄hs, r̄h, phs, phs_to_rh, trians)
  cal_jac(i) = jacobian(p -> phs_to_rh(phs[1:i-1]..., p, phs[i+1:end]...), phs[i])
  pjacs = [cal_jac(i) for i in eachindex(phs)]
  for i in eachindex(p̄hs), trian in trians
    contri = lazy_map(*, lazy_map(transpose, pjacs[i][trian]), r̄h[trian])
    add_contribution!(p̄hs[i], trian, contri)
  end
end

function _multi_field_cellwise_pullbacks!(p̄hs, r̄h, phs, fe_spaces, phs_to_rh, trians)
  densifier, merger = DensifyInnerMostBlockLevelMap(), VectorBlockMerger()
  for i in eachindex(phs)
    nfields, fieldoffsets = length(fe_spaces[i].spaces), _get_cell_dofs_field_offsets(phs[i])
    touched = [true for _ in 1:nfields]  # assume ALL touched!
    f(p) = phs_to_rh(phs[1:i-1]..., p, phs[i+1:end]...)
    for trian in trians
      ∇f = _change_argument(jacobian, f, trian, phs[i])
      cell_vals = lazy_map(densifier, get_cell_dof_values(phs[i]))
      cell_ids = _compute_cell_ids(phs[i], trian)
      cell_jac = autodiff_array_jacobian(∇f, cell_vals, cell_ids)
      cache = Gridap.Arrays.return_cache(merger, first(r̄h[trian]))

      function transpose_then_multiply(mat, vec_blk)
        raw_vec = mat' * evaluate!(cache, merger, vec_blk)
        views = Vector{SubArray{eltype(raw_vec)}}(undef, nfields)
        for i in 1:nfields
          views[i] = view(raw_vec, fieldoffsets[i]:fieldoffsets[i+1]-1)
        end
        Gridap.Fields.ArrayBlock(views, touched)
      end

      contri = lazy_map(transpose_then_multiply, cell_jac, r̄h[trian])
      add_contribution!(p̄hs[i], trian, contri)
    end
  end
end

function _calculator_tangent()
  Tangent{ResidualCalculator}(;
    interpolation_spaces=NoTangent(),
    assembly_space=NoTangent(),
    residual_form=NoTangent()
  )
end


struct VectorBlockMerger <: Gridap.Fields.Map end

function Gridap.Arrays.return_cache(m::VectorBlockMerger,
  vec_blocks::Gridap.Fields.VectorBlock{<:Vector{T}}) where {T}
  sumlen = 0
  idx_ranges = Vector{UnitRange{Int32}}(undef, length(vec_blocks.array))
  for i in eachindex(vec_blocks)
    idx_ranges[i] = Int32(sumlen + 1):Int32(sumlen + length(vec_blocks.array[i]))
    sumlen += length(vec_blocks.array[i])
  end
  Gridap.Arrays.CachedArray(Vector{T}(undef, sumlen)), idx_ranges
end

function Gridap.Arrays.evaluate!(cache, m::VectorBlockMerger,
  vec_blocks::Gridap.Fields.VectorBlock{<:Vector{T}}) where {T}
  # Gridap.Helpers.@check all(vec_blocks.touched)
  merged, idx_ranges = cache
  for i in 1:length(vec_blocks.array)
    merged[idx_ranges[i]] .= vec_blocks.array[i]
  end
  merged
end

function Gridap.FESpaces._change_argument(op::typeof(Gridap.Algebra.jacobian),
  f, trian, uh::MultiFieldFEFunction)
  U = get_fe_space(uh)
  function ∇f(cell_u)
    single_fields = GenericCellField[]
    nfields = length(U.spaces)
    cell_dofs_field_offsets = _get_cell_dofs_field_offsets(uh)
    for i in 1:nfields
      view_range = cell_dofs_field_offsets[i]:cell_dofs_field_offsets[i+1]-1
      cell_values_field = lazy_map(a -> view(a, view_range), cell_u)
      cf = CellField(U.spaces[i], cell_values_field)
      push!(single_fields, cf)
    end
    cell_grad = f(MultiFieldCellField(single_fields))
    cell_grad_cont_block = get_contribution(cell_grad, trian)
    bs = map(length, first(cell_grad_cont_block).array)
    lazy_map(DensifyInnerMostBlockLevelMap(),
      Fill(bs, length(cell_grad_cont_block)),
      cell_grad_cont_block)
  end
  ∇f
end
