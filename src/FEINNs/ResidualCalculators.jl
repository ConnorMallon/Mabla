abstract type ResidualType <: FEINNType end
abstract type GenericResidual <: ResidualType end
abstract type ForwardAffineResidual <: ResidualType end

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
- weights: For multi-field problems, we can apply different weight to the partition of
  the residual vector corresponding to different single field.
"""
struct ResidualCalculator{T<:ResidualType} <: FEINNType
  assembly_space::FESpace
  interpolation_spaces::Tuple{Vararg{FESpace}}
  residual_form
  grad_forms::Tuple
  weights::Union{Vector{<:Real},Nothing}
  cache
end

function ResidualCalculator(
  assembly_space::FESpace,
  interpolation_spaces::Tuple{Vararg{FESpace}},
  residual_form,
  grad_forms::Tuple=(),
  weights::Union{Vector{<:Real},Nothing}=nothing)

  if length(grad_forms) != length(interpolation_spaces)
    grad_forms = Tuple([
      (phs, p, v) -> Gridap.gradient(ph ->
          residual_form((phs[1:i-1]..., ph, phs[i+1:end]...), v), phs[i])
      for i in eachindex(interpolation_spaces)])
  end

  assembly_space = _convert_zero_mean_assembly_space(assembly_space)
  weights = _validate_res_cal_weights(assembly_space, weights)

  ResidualCalculator{GenericResidual}(
    assembly_space,
    interpolation_spaces,
    residual_form,
    grad_forms,
    weights,
    _init_res_cal_cache(assembly_space, interpolation_spaces, residual_form, grad_forms))
end

function ResidualCalculator(
  assembly_space::FESpace,
  interpolation_space::FESpace,
  a,
  l)

  residual_form(u, v) = a(u, v) - l(v)
  grad_form(_, du, v) = a(du, v)
  A, b = _assemble_matrix_and_vector(a, l, interpolation_space, assembly_space)
  r, ū = similar(b), similar(b)
  ResidualCalculator{ForwardAffineResidual}(
    assembly_space,
    (interpolation_space,),
    residual_form,
    (grad_form,),
    nothing,
    (A, b, r, ū))
end


"""
Compute the PDE residual vector.

# Arguments
- ps: Vectors of the dof values of the discretised functions.
"""
function (cal::ResidualCalculator)(ps...)
  phs, r, _ = cal.cache
  for (i, space) in enumerate(cal.interpolation_spaces)
    phs[i] = FEFunction(space, ps[i])
  end
  rh = cal.residual_form(phs, get_fe_basis(cal.assembly_space))
  assemble_vector!(rh, r, cal.assembly_space)
  _apply_weights_to_vector!(r, cal.weights, cal.assembly_space, cal.cache[end])
end

function ChainRulesCore.rrule(cal::ResidualCalculator, ps...)
  phs, r, p̄s, _ = cal.cache
  cal(ps...)  # phs and r are updated here

  function res_calculator_pullback(r̄)
    _apply_weights_to_vector!(r̄, cal.weights, cal.assembly_space, cal.cache[end])
    r̄h = FEFunction(cal.assembly_space, r̄)
    map(cal.interpolation_spaces, cal.grad_forms, p̄s) do space, grad_form, p̄
      p̄h = grad_form(phs, get_fe_basis(space), r̄h)
      assemble_vector!(p̄h, p̄, space)
    end
    NoTangent(), p̄s...
  end

  r, res_calculator_pullback
end

function (cal::ResidualCalculator{ForwardAffineResidual})(u...)
  @assert length(u) == 1
  A, b, r, _ = cal.cache
  mul!(r, A, first(u))
  r .= r .- b
end

function ChainRulesCore.rrule(cal::ResidualCalculator{ForwardAffineResidual}, u...)
  @assert length(u) == 1
  A, b, r, ū = cal.cache
  mul!(r, A, first(u))
  r .-= b

  function forward_affine_res_calculator_pullback(r̄)
    mul!(ū, A', r̄)
    NoTangent(), ū
  end

  r, forward_affine_res_calculator_pullback
end

function _validate_res_cal_weights(fe_space::FESpace, weights)
  nothing
end

function _validate_res_cal_weights(fe_space::Union{MultiFieldFESpace,DistributedMultiFieldFESpace}, weights)
  T, nf = eltype(get_vector_type(fe_space)), num_fields(fe_space)
  if weights === nothing
    return ones(T, nf)
  end

  @assert length(weights) == nf """length of weights must match number of
    single filed spaces in the assembly space"""
  weights
end

function _convert_zero_mean_assembly_space(fe_space::FT) where {FT<:ZeroMeanFESpace}
  HomogeneousTrialFESpace(fe_space)
end

function _convert_zero_mean_assembly_space(fe_space::FT) where {FT<:SingleFieldFESpace}
  fe_space
end

function _convert_zero_mean_assembly_space(fe_space::FT) where {FT<:MultiFieldFESpace}
  new_spaces = map(_convert_zero_mean_assembly_space, fe_space.spaces)
  MultiFieldFESpace(new_spaces)
end

function _convert_zero_mean_assembly_space(
  fe_space::DistributedSingleFieldFESpace{<:AbstractArray{<:ZeroMeanFESpace}})

  HomogeneousTrialFESpace(fe_space)
end

function _convert_zero_mean_assembly_space(
  fe_space::DistributedSingleFieldFESpace{<:AbstractArray{<:SingleFieldFESpace}})
  fe_space
end

function _convert_zero_mean_assembly_space(fe_space::FT) where {FT<:DistributedMultiFieldFESpace}
  new_spaces = map(_convert_zero_mean_assembly_space, fe_space.field_fe_space)
  MultiFieldFESpace(new_spaces)
end

function _init_res_cal_cache(assem_space, interpol_spaces, res_form, grad_forms)
  phs = [zero(space) for space in interpol_spaces]
  rh = res_form(phs, get_fe_basis(assem_space))
  r = assemble_vector(rh, assem_space)
  p̄s = map(interpol_spaces, grad_forms) do space, grad_form
    assemble_vector(grad_form(phs, get_fe_basis(space), zero(assem_space)), space)
  end
  sf_indices = _compute_single_field_dof_indices(assem_space)
  (phs, r, p̄s, sf_indices)
end

function _compute_single_field_dof_indices(assem_space::MultiFieldFESpace)
  indices = Vector{UnitRange{Int32}}(undef, length(assem_space.spaces))
  for (i, space) in enumerate(assem_space.spaces)
    ndof = num_free_dofs(space)
    indices[i] = Int32(1):Int32(ndof)
    i > 1 && (indices[i] = indices[i] .+ indices[i-1].stop)
  end
  indices
end

function _compute_single_field_dof_indices(assem_space::DistributedMultiFieldFESpace)
  sf_indices = map(assem_space.part_fe_space) do pspace
    Vector{Union{UnitRange{Int32},Vector{Int32}}}(undef, length(pspace.spaces))
  end
  sf_indices
end

function _compute_single_field_dof_indices(assem_space)
  nothing
end

function _assemble_matrix_and_vector(a, l, Ug, V0)
  du, dv = get_trial_fe_basis(Ug), get_fe_basis(V0)
  assem = SparseMatrixAssembler(Ug, V0)
  data = collect_cell_matrix_and_vector(Ug, V0, a(du, dv), l(dv), zero(Ug))
  assemble_matrix_and_vector(assem, data)
end

function _apply_weights_to_vector!(r, weights, fe_space::MultiFieldFESpace, sf_indices)
  if _no_need_to_apply_weights(weights)
    return r
  end
  wone = one(eltype(weights))
  for (i, idx) in enumerate(sf_indices)
    weights[i] != wone && (view(r, idx) .*= weights[i])
  end
  r
end

function _apply_weights_to_vector!(r, weights, fe_space::DistributedMultiFieldFESpace, sf_indices)
  if _no_need_to_apply_weights(weights)
    return r
  end
  _fill_single_field_dof_indices!(sf_indices, fe_space, r)
  wone = one(eltype(weights))
  map(partition(r), sf_indices) do rpart, sf_idx
    for (i, idx) in enumerate(sf_idx)
      weights[i] != wone && (view(rpart, idx) .*= weights[i])
    end
  end
  r
end

function _apply_weights_to_vector!(r, weights, fe_space::FESpace, sf_indices)
  r
end

function _get_each_single_field_global_indices(fe_space::MultiFieldFESpace, global_idx)
  sf_global_idx, curidx = Set{Int64}[], 1
  for space in fe_space.spaces
    ndof = num_free_dofs(space)
    push!(sf_global_idx, Set(Int64.(global_idx[curidx:curidx+ndof-1])))
    curidx += ndof
  end
  sf_global_idx
end

function _fill_single_field_dof_indices!(sf_indices, fe_space::DistributedMultiFieldFESpace, r::PVector)
  filled = [false]
  map(sf_indices) do sf_idx
    filled[1] = all([isassigned(sf_idx, i) for i in eachindex(sf_idx)])
  end
  if filled[1]
    return
  end

  global_indices = map(fe_space.part_fe_space, local_to_global(fe_space.gids)) do space, global_idx
    _get_each_single_field_global_indices(space, global_idx)
  end
  if fe_space.gids.partition === r.index_partition
    map(sf_indices, global_indices) do sf_idx, gindices
      for (i, gidx) in enumerate(gindices)
        sf_idx[i] = Int32(1):Int32(length(gidx))
        i > 1 && (sf_idx[i] = sf_idx[i] .+ sf_idx[i-1].stop)
      end
    end
    return
  end
  map(sf_indices, global_indices, r.index_partition) do sf_idx, gindices, ridx
    for i in eachindex(sf_idx)
      sf_idx[i] = Int32[]
    end
    for (il, lidx) in enumerate(own_to_global(ridx))
      for (ir, gidx) in enumerate(gindices)
        if lidx in gidx
          push!(sf_idx[ir], il)
          break
        end
      end
    end
    nown = length(own_to_global(ridx))
    for (il, lidx) in enumerate(ghost_to_global(ridx))
      for (ir, gidx) in enumerate(gindices)
        if lidx in gidx
          push!(sf_idx[ir], il + nown)
          break
        end
      end
    end
    sf_idx
  end
end

function _no_need_to_apply_weights(weights)
  wone = one(eltype(weights))
  all([w == wone for w in weights])
end
