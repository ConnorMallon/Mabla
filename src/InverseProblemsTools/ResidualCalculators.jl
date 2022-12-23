abstract type ResidualCalculatorType end;
struct ForwardAffineResidualCalculator <: ResidualCalculatorType end;
struct AffineResidualCalculator        <: ResidualCalculatorType end;
struct NonlinearResidualCalculator     <: ResidualCalculatorType end;   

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
- jacobian_forms: A tuple of callable objects (e.g. Functions) of length(phs) objects, 
  that holds the jacobian forms corresponding to the derivatives of residual_form w.r.t. to 
  each of the functions in phs. The signature of jacobian_forms[i] is assumed to be (phs,dphs[i],vh), 
  where dphs[i] is the basis of the trial FE space where phs[i] belongs.
"""
struct ResidualCalculator{RCT<:ResidualCalculatorType,
                          A<:FESpace,
                          B<:Tuple{Vararg{FESpace}},
                          C,
                          D<:Tuple}
  assembly_space::A
  interpolation_spaces::B
  residual_form::C
  jacobian_forms::D
  cache
  function ResidualCalculator(type::Type{T},
                              assembly_space::FESpace, 
                              interpolation_spaces::Tuple{Vararg{FESpace}}, 
                              residual_form,
                              jacobian_forms::Tuple,
                              cache) where T<: ResidualCalculatorType
    A=typeof(assembly_space)
    B=typeof(interpolation_spaces)
    C=typeof(residual_form)
    D=typeof(jacobian_forms)   
    new{T,A,B,C,D}(assembly_space,
                   interpolation_spaces,
                   residual_form,
                   jacobian_forms,
                   cache)
  end
end

function ResidualCalculator(assembly_space::FESpace, 
                            interpolation_spaces::Tuple{Vararg{FESpace}}, 
                            residual_form)
  jacobian_forms = Tuple([(phs,dui,dv)->jacobian(phsi->residual_form((phs[1:i-1]...,phsi,phs[i+1:end]...),dv),phs[i]) 
                         for i=1:length(interpolation_spaces)]) 
  ResidualCalculator(NonlinearResidualCalculator,
                     assembly_space,
                     interpolation_spaces,
                     residual_form,
                     jacobian_forms,
                     nothing)
end

function ResidualCalculator(assembly_space::FESpace, 
                            interpolation_spaces::Tuple{Vararg{FESpace}}, 
                            residual_form,
                            jacobian_forms)
  ResidualCalculator(NonlinearResidualCalculator,
                     assembly_space,
                     interpolation_spaces,
                     residual_form,
                     jacobian_forms,
                     nothing)
end

function AffineResidualCalculator(assembly_space::FESpace, 
                                  interpolation_spaces::Tuple{Vararg{FESpace}}, 
                                  residual_form,
                                  jacobian_forms::Tuple;
                                  collect_jacobians=false)
  dv = get_fe_basis(assembly_space)
  # Here we are assuming that the residual_form is linear w.r.t. to all 
  # unknowns. Thus, jacobian_forms should be independent on the particular 
  # values of the unknowns. In other words, the corresponding Julia functions
  # must NOT touch their first argument. This is why we can afford passing 
  # nothing to the first argument of jacobian_forms
  jacobian_forms_dcs=[jacobian_forms[i](nothing, get_trial_fe_basis(interpolation_spaces[i]),dv) 
                           for i=1:length(interpolation_spaces) ]

  if (collect_jacobians)
    jacobian_forms_dcs = _collect_dcs(jacobian_forms_dcs)
  end                            

  ResidualCalculator(AffineResidualCalculator,
                     assembly_space,
                     interpolation_spaces,
                     residual_form,
                     jacobian_forms,
                     jacobian_forms_dcs)
end

function ForwardAffineResidualCalculator(assembly_space::FESpace, 
                                         interpolation_space::FESpace, 
                                         a,
                                         l;
                                         collect_jacobians=false)

  residual_form(u,v)=a(u,v)-l(v)
  jacobian_form(u,du,v)=a(u,v)
  dv = get_fe_basis(assembly_space)
  du = get_trial_fe_basis(interpolation_space)
  jacobian_forms_dcs=[a(du,dv)]
  if (collect_jacobians)
    jacobian_forms_dcs = _collect_dcs(jacobian_forms_dcs)
  end
  ass = SparseMatrixAssembler(interpolation_space,assembly_space)
  data = collect_cell_matrix_and_vector(interpolation_space,
                                        assembly_space,
                                        a(du,dv),
                                        l(dv),
                                        zero(interpolation_space))
  A,b = assemble_matrix_and_vector(ass,data)
  r=similar(b)
  p̄s=similar(b)
  ResidualCalculator(ForwardAffineResidualCalculator,
                     assembly_space,
                     (interpolation_space,),
                     residual_form,
                     (jacobian_form,),
                     (jacobian_forms_dcs,A,b,r,p̄s))
end 

function _collect_dcs(dcs::Vector{DomainContribution})
  dc_array=DomainContribution[]
  for dc in dcs 
    push!(dc_array,_collect_dc(dc))
  end 
  dc_array
end

function _collect_dc(dc::DomainContribution)
  collected_dc=DomainContribution()
  for trian in get_domains(dc)
    add_contribution!(collected_dc,trian,collect(dc[trian]))
  end 
  collected_dc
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

function (cal::ResidualCalculator{ForwardAffineResidualCalculator})(pfrees...)
  @assert length(pfrees)==1
  (_,A,b,r,_)=cal.cache
  mul!(r,A,first(pfrees))
  r .= r .- b  
end

function ChainRulesCore.rrule(cal::ResidualCalculator{ForwardAffineResidualCalculator}, pfrees...)
  @assert length(pfrees)==1
  (_,A,b,r,p̄s)=cal.cache
  mul!(r,A,first(pfrees))
  r .= r .- b
  function pfrees_to_residual_pullback(r̄)
    p̄s .= A'*r̄
    _calculator_tangent(), p̄s
  end
  return r, pfrees_to_residual_pullback
end

function ChainRulesCore.rrule(cal::ResidualCalculator, pfrees...)
  fe_spaces, assem_space = cal.interpolation_spaces, cal.assembly_space
  phs = map(FEFunction, fe_spaces, pfrees)
  dv = get_fe_basis(assem_space)
  rh = cal.residual_form(phs, dv)
  phs_to_rh(phs...) = cal.residual_form(phs, dv)
  trians = get_domains(rh)
  residual = assemble_vector(rh, assem_space)

  function pfrees_to_residual_pullback(r̄)
    r̄h = _restrict_cell_wise_residual(r̄, assem_space, trians)
    p̄hs = [DomainContribution() for _ in eachindex(phs)]
    if isa(assem_space, MultiFieldFESpace)
      _multi_field_cellwise_pullbacks!(p̄hs, cal, r̄h, phs, phs_to_rh, trians)
    else
      _single_field_cellwise_pullbacks!(p̄hs, cal, r̄h, phs, phs_to_rh)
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
    add_contribution!(r̄h, trian, lazy_map(Reindex(cell_dof_vals), cell_ids))
  end
  return r̄h
end

function _single_field_cellwise_pullbacks!(p̄hs, cal::ResidualCalculator{NonlinearResidualCalculator}, r̄h, phs, phs_to_rh)
  cal_jac(i) = cal.jacobian_forms[i](phs,get_trial_fe_basis(cal.interpolation_spaces[i]),get_fe_basis(cal.assembly_space))
  pjacs = [cal_jac(i) for i in eachindex(phs)]
  _single_field_cellwise_pullbacks_body!(p̄hs,pjacs,r̄h)
end

function _single_field_cellwise_pullbacks!(p̄hs, cal::ResidualCalculator{AffineResidualCalculator}, r̄h, phs, phs_to_rh)
  _single_field_cellwise_pullbacks_body!(p̄hs,cal.cache,r̄h)
end

function _single_field_cellwise_pullbacks_body!(p̄hs,pjacs,r̄h)
  for i in eachindex(p̄hs), trian in get_domains(pjacs[i])
    contri = lazy_map(*, lazy_map(transpose, pjacs[i][trian]), r̄h[trian])
    add_contribution!(p̄hs[i], trian, contri)
  end
end 

function _multi_field_cellwise_pullbacks!(p̄hs, cal::ResidualCalculator{NonlinearResidualCalculator}, r̄h, phs, phs_to_rh, trians)
  # TO-DO: This function should leverage cal.jacobian_forms and it does NOT at present
  densifier, merger = DensifyInnerMostBlockLevelMap(), VectorBlockMerger()
  fe_spaces = cal.interpolation_spaces
  for i in eachindex(phs)
    nfields, fieldoffsets = length(fe_spaces[i].spaces), _get_dofs_field_offsets(fe_spaces[i])
    touched = [true for _ in 1:nfields]  # assume ALL touched!
    f(p) = phs_to_rh(phs[1:i-1]..., p, phs[i+1:end]...)
    for trian in trians
      ∇f = _get_grad_f(f, trian, phs[i], cal.assembly_space)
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

function _multi_field_cellwise_pullbacks!(p̄hs, cal::ResidualCalculator{AffineResidualCalculator}, r̄h, phs, phs_to_rh, trians)
  Gridap.Helpers.@notimplemented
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

function _get_grad_f(f, trian, xh::MultiFieldFEFunction, Y::MultiFieldFESpace)
  X, densifier = get_fe_space(xh), DensifyInnerMostBlockLevelMap()
  function ∇f(cell_vals)
    single_fields = GenericCellField[]
    nfields = length(X.spaces)
    in_dofs_field_offsets = _get_dofs_field_offsets(X)
    for i in 1:nfields
      view_range = in_dofs_field_offsets[i]:in_dofs_field_offsets[i+1]-1
      cell_values_field = lazy_map(a -> view(a, view_range), cell_vals)
      cf = CellField(X.spaces[i], cell_values_field)
      push!(single_fields, cf)
    end
    out_dofs_field_offsets = _get_dofs_field_offsets(Y)
    trian_cell_jac = get_contribution(f(MultiFieldCellField(single_fields)), trian)
    bs = [out_dofs_field_offsets[i+1] - out_dofs_field_offsets[i] for i in 1:nfields]
    lazy_map(densifier, Fill(bs, length(trian_cell_jac)), trian_cell_jac)
  end
  ∇f
end

function _get_dofs_field_offsets(M::MultiFieldFESpace)
  dof_ids = first(get_cell_dof_ids(M))
  nfields = length(M.spaces)
  offsets = Vector{Int}(undef, nfields + 1)
  offsets[1] = 1
  for i in 1:nfields
    offsets[i+1] = offsets[i] + length(dof_ids.array[i])
  end
  offsets
end
