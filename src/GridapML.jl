module GridapML

using Gridap
using Gridap.FESpaces
using Gridap.Geometry
using Gridap.Fields
using Gridap.CellData
using Optim

export Integration, ExperimentData
export compute_measures_misfit_error, compute_pde_residual_norm, minimize_cost

"""
  compute_measures_misfit_error(uf, measurepoints, measurevalues)

Compute the error caused by measures misfit.
  `uf` is a solution function in FE space,
  `measurepoints` are the coordinates where the measurements were performed,
  `measurevalues` the corresponding measurements.
The error vector is the difference between the values evaluated at measuring
 points and `measurevalues`. The `norm` of the vector is the misfit error.
"""
function compute_measures_misfit_error(
  uf::FEFunction,
  measurepoints::VectorValue{D,T},
  measurevalues::Vector{Float64})::Float64 where {D,T}

	err_measure = uf(measurepoints) - measurevalues
	return norm(err_measure .⋅ err_measure)
end

"""
compute_pde_residual_norm(resfunc, V0)

Compute the Euclidean norm of the PDE residual vector.
`resfunc` is the residual function and `V0` is the test FE space.
"""
function compute_pde_residual_norm(resfunc::Function, V0::FESpace)::Float64
  residual = assemble_vector(resfunc, V0)
	return norm(residual .⋅ residual)
end

"""
  minimize_cost(f, x0, lower, upper, n_iterations)

Compute the `minimizer` for the cost function `f` with initial value(s) `x0`,
and lower bound `lower`, upper bound `upper`, and max interations `n_iterations`.
"""
function minimize_cost(f, x0, lower, upper, n_iterations)
	options = Optim.Options(show_trace = true, iterations = n_iterations)
	result = optimize(f, lower, upper, x0, Fminbox(NelderMead()),options)
	return result.minimizer
end

end  # module
