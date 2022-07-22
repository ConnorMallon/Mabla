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

# this is aimed at the spaces where Dirichlet values are enforced weakly
# the scattering is done lazily
function scatter_free_values(f::SingleFieldPiecewiseNNSpace,free_values)
  Gridap.Helpers.@check f.ndirichlet == 0
  Gridap.FESpaces.scatter_free_and_dirichlet_values(f,free_values,zeros(eltype(free_values), f.ndirichlet))
end

"""
An operator that given the DoF values of a FE function returns
a global vector resulting from evaluating the function at a set
of arbitrary observation points within the computational domain.
# Fields
- obs_points: A vector of observation points.
- fe_space: An FE space where points belong to.
- cell_to_points: The mapping from triangulation cells to the points within it.
- cell_w_points: The list of triangulation cells where there is at least one point within it.
- cell_to_weights: FE space shape functions evaluated at observation points, stored cell-wise.
"""
struct WeakResidualOperator{A<:Function,B<:FESpace}
  weak_residual::A
  NNSpace::B
end

"""
Given the free DoF values, evaluate the corresponding
FE function at the observation points.
# Arguments
- θ: A global vector with the cell-wise NN parameters struck together
"""
function (operator::WeakResidualOperator)(θ)
  uh = FEFunction(operator.NNSpace, θ)
  assemble_vector(operator.weak_residual(uh),operator.NNSpace)
end

function ChainRulesCore.rrule(operator::WeakResidualOperator, θ)
  residual = operator(θ)
  function weak_residual_operator_pullback(adjoint_parent)
    weak_residual_operator_adjoint  = Vector{eltype(θ)}(undef, num_free_dofs(operator.NNSpace))
    weak_residual_operator_jacobian =
         assemble_vector(Gridap.gradient(operator.weak_residual,uh),operator.NNSpace)
    cell_dof_ids = get_cell_dof_ids(operator.NNSpace)
    compute_adjoints!(weak_residual_operator_adjoint,
                      weak_residual_operator_jacobian,
                      cell_dof_ids,
                      adjoint_parent)
    operator_tangent = Tangent{WeakResidualOperator}(;
        weak_residual=NoTangent(), NNSpace=NoTangent())
    return operator_tangent, weak_residual_operator_adjoint
  end
  return residual, weak_residual_operator_pullback
end

function compute_adjoints!(weak_residual_operator_adjoint,
                           weak_residual_operator_jacobian,
                           cell_dof_ids,
                           adjoint_parent)

  cell_vals=lazy_map(transpose,lazy_map(Broadcasting(Reindex(adjoint_parent)),cell_dof_ids))
  cell_vals_mul_jacobian=lazy_map(*,cell_vals, weak_residual_operator_jacobian)
  assemble_vector()
end

Base.:*(a::VectorValue, b::VectorValue) = Gridap.dot(a, b)
