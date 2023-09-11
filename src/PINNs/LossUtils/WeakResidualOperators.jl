#= Why do we need this chain rule?

In the case of weak residual based loss function for CellNNField
(ofcourse this can be the case for FEFunction, when optimization
based solution is to be obtained, in weak residual way), the loss
function loss looks like

# let tb be the test basis, which is dv in the context of FE basis
# the analogue of dv in the context of NNs is different and more general

weakres_uh_tb = weakres(uh,tb)
weakres_vec = assemble_vector(weakres_uh_tb,V_tb)
loss = weakres_vec ⋅ weakres_vec # or sum(abs2, weakres_vec)

function weakres(uh)
  weakres(uh,tb) # DomainContribution
end

jac = Gridap.jacobian(weakres,uh)
jac_matrix = assemble_matrix(jac,U,V_tb)

the problem is that, in order to differentiate through the loss
# we would need to use 2*jac_matrix'*weakres_vec
# this would work perfectly well but is inefficient as the global
# jac_matrix is being assembled

# so we do not want to assemble the global jacobian matrix
# we wish to directly work with weakres_uh_tb, weakres_vec and jac

# for that we need we need to disassemble the assembled weakres_vec
# and this can done lazy sense

=#

# we would like also include a weighting vector for the residuals

abstract type ResidualOperator <: MablaType end

"""
The `WeakResidualOperator` is provided to store the `residual_form` which is
supposed to accept the trial function and a basis function from the test space.
For now this supports only linear spaces (FE/DG) as test spaces. Other linear
spaces like trignometric can be supported if setup using `FESpace` and
`FEBasis` functionality.
"""
# IMPORTANT NOTE: there are high parallelisms among this type
#                 and ResidualCalculator in Wei's branch.
#                 I have the impression that both types should
#                 converge into a unified type.
struct WeakResidualOperator{
  L<:Function,U<:Union{FESpace,GlobalNNSpace},V<:FESpace,dV} <: ResidualOperator

  residual_form::L
  trialspace::U
  testspace::V
  testbasis::dV # assumes testspace is a linear space

  function WeakResidualOperator(
    residual_form,
    trialspace::Union{FESpace, GlobalNNSpace},
    testspace::FESpace)

    L = typeof(residual_form)
    U = typeof(trialspace)
    V = typeof(testspace)
    testbasis = get_fe_basis(testspace)
    dV = typeof(testbasis)
    new{L,U,V,dV}(residual_form, trialspace, testspace, testbasis)
  end
end

"""
"""
function (operator::WeakResidualOperator)(θ::AbstractArray)
  # diri = Vector{eltype(θ)}(undef,0) # when Dirichlet are enforced weakly
  uh = FEFunction(operator.trialspace, θ)
  dv = operator.testbasis
  res_vec = Vector{eltype(θ)}(undef,num_free_dofs(operator.testspace))
  Gridap.FESpaces.assemble_vector!(operator.residual_form(uh,dv),res_vec,operator.testspace)
  res_vec
end

function (operator::WeakResidualOperator)(uh::Union{FEFunction,NNFunction})
  T = get_params_eltype(uh)
  dv = operator.testbasis
  res_vec = Vector{T}(undef,num_free_dofs(operator.testspace))
  Gridap.FESpaces.assemble_vector!(operator.residual_form(uh,dv),res_vec,operator.testspace)
  res_vec
end

"""
This exists because we do not want to recompute uh from parameters (θ)
when we have simple boundary loss like in the original VPINNs and PINNs
and also have a residual term. This to return an additional strong residual
term.
"""
struct HybridWeakStrongResidualOperator{
  W<:Function,
  S<:Function,
  U<:Union{FESpace,GlobalNNSpace},
  V<:FESpace} <: ResidualOperator

  weak_residual_form::W
  strong_residual_form::S # function of uh
  trialspace::U
  testspace::V
end

function (operator::HybridWeakStrongResidualOperator)(θ)
  uh = FEFunction(operator.trialspace, θ)
  dv = get_fe_basis(operator.testspace)
  res_vec = Vector{eltype(θ)}(undef,num_free_dofs(operator.testspace))
  Gridap.FESpaces.assemble_vector!(operator.weak_residual_form(uh,dv),res_vec,operator.testspace)
  res_vec, operator.strong_residual_form(uh)
end

function ChainRulesCore.rrule(operator::WeakResidualOperator, θ)
  uh = FEFunction(operator.trialspace, θ)
  dv = get_fe_basis(operator.testspace)
  dc = operator.residual_form(uh,dv)
  residual = assemble_vector(dc,operator.testspace)
  trians = Gridap.CellData.get_domains(dc)

  function operator_pullback(adjoint_parent)
    dc_adjoint_parent =
      _vector_to_domain_contribution(adjoint_parent, operator.testspace, trians)
    residual_form(xh) = operator.residual_form(xh,dv)
    dc_jacobian = Gridap.jacobian(residual_form,uh)
    dc_adjoint = setup_dc_adjoint(dc_jacobian,dc_adjoint_parent)
    adjoint = assemble_vector(dc_adjoint,operator.trialspace)
    operator_tangent = Tangent{WeakResidualOperator}(;
          residual_form=NoTangent(),
          trialspace=NoTangent(),
          testspace=NoTangent())
    return operator_tangent, adjoint
  end

  return residual, operator_pullback
end

function setup_dc_adjoint(
  dc_jacobian, dc_adjoint_parent)

  trians1 = Gridap.CellData.get_domains(dc_adjoint_parent)
  trians2 = Gridap.CellData.get_domains(dc_jacobian)
  Gridap.Helpers.@check length(trians1) == length(trians2)
  Gridap.Helpers.@check objectid.(trians1) == objectid.(trians2)
  dc = Gridap.CellData.DomainContribution()
  for trian in trians1
    contrib = _setup_transpose_matvec(dc_jacobian[trian],dc_adjoint_parent[trian])
    Gridap.CellData.add_contribution!(dc, trian, contrib)
  end
  dc
end

function _setup_transpose_matvec(J,x)
  Jt = lazy_map(transpose,J)
  cell_array = lazy_map(*, Jt, x)
end

function _setup_transpose_matvec(
              J::Gridap.Arrays.LazyArray{<:FillArrays.Fill{<:Gridap.Fields.BlockMap}},
              x::Gridap.Arrays.LazyArray{<:FillArrays.Fill{<:Gridap.Fields.BlockMap}})
    J11 = J.args[1]
    J21 = J.args[2]
    J12 = J.args[3]
    J22 = J.args[4]
    x1  = x.args[1]
    x2  = x.args[2]
    y1 = lazy_map(+,_setup_transpose_matvec(J11,x1),_setup_transpose_matvec(J21,x2))
    y2 = lazy_map(+,_setup_transpose_matvec(J12,x1),_setup_transpose_matvec(J22,x2))
    lazy_map(Gridap.Fields.BlockMap(2,[1,2]),y1,y2)
end

# This function is almost replicated from Wei's work on inverse problems.
# The name of the function there is _restrict_cell_wise_residual
# I think the name can be improved. Not yet sure the current one
# is the best possible. I have also improved its performance using
# lazy maps with _restrict, and added support for SkeletonTriangulations.
function _vector_to_domain_contribution(vector, fe_space, trians)
  vh = FEFunction(fe_space, vector)
  cell_dof_vals = get_cell_dof_values(vh)
  dc = Gridap.CellData.DomainContribution()
  for trian in trians
    cell_ids = Gridap.FESpaces._compute_cell_ids(vh, trian)
    Gridap.CellData.add_contribution!(dc, trian, _restrict(cell_dof_vals,cell_ids))
  end
  return dc
end

function _restrict(cell_dof_ids,cell_ids)
  lazy_map(Reindex(cell_dof_ids),cell_ids)
end

function _restrict(cell_dof_ids,cell_ids::Gridap.CellData.SkeletonPair)
  plus  = _restrict(cell_dof_ids,cell_ids.plus)
  minus = _restrict(cell_dof_ids,cell_ids.minus)
  lazy_map(Gridap.Fields.BlockMap(2,[1,2]),plus,minus)
end

# ideally we would have liked to checked the underlying floating point type but
# there is no Type annotation that works for all - gradient, jacobian, hessian
# if done recursively it makes the gradients slow due to the inference and
# and checks
function Gridap.FESpaces.scatter_free_and_dirichlet_values(
  f::Gridap.FESpaces.UnconstrainedFESpace,
  free_values::Union{<:Vector{<:ForwardDiff.Dual}, <:ReverseDiff.TrackedArray},
  dirichlet_values)

  cell_dof_ids = get_cell_dof_ids(f)
  lazy_map(Gridap.Arrays.Broadcasting(Gridap.Arrays.PosNegReindex(free_values,dirichlet_values)),cell_dof_ids)
end

function Gridap.Arrays.testargs(k::Gridap.Arrays.PosNegReindex{<:Union{<:Vector{<:ForwardDiff.Dual},<:ReverseDiff.TrackedArray}}, i::Integer)

  Gridap.Helpers.@check length(k.values_pos) !=0 || length(k.values_neg) != 0 "This map has empty domain"

  length(k.values_pos) !=0 ? (one(i),) : (-one(i))
end
