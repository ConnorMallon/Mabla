module GridapML

using Gridap
using Gridap.FESpaces
using Gridap.Geometry
using Gridap.Fields
using Gridap.CellData
using Optim

export Integration, ExperimentData
export compute_measures_misfit_error, compute_pde_residual, minimize_cost

"""
Store the integration.  

`f` is the integrand, and `domain` is the integration domain.
"""
struct Integration
	f
	domain::Measure
end

"""
Store data from experiment/measurement.  

`point` is a coordinate, and `value` is the measurement at `point`.
"""
struct ExperimentData
	point::VectorValue
	value::Float64
end

"""
  compute_measures_misfit_error(uf, measures)

Compute the error caused by measures misfit.  
The FEFunction `uf` is a solution in FE space, `measures` is the experimental data.
The error vector is the difference between the values evaluated at measuring points
and the actual measured data. The L2 norm of the vector is returned as misfit error.
"""
function compute_measures_misfit_error(uf::FEFunction, measures::Vector{ExperimentData})::Float64
	points = zeros(Point,length(measures))
	u_measure = zeros(length(measures))
	for i in eachindex(measures)
	  points[i] = measures[i].point
	  u_measure[i] = measures[i].value
	end

	err_measure = uf(points) - u_measure
	return sqrt(sum(err_measure.*err_measure))
end

"""
  compute_pde_residual(u_guess, Ug, V0, bilterm, srcterm, neuterms)  

Compute the PDE residual.  
The global matrix `A` and vector `b` are determined by `Ug`, `V0`, `bilterm`,
`srcterm` and `neuterms`, where `Ug` is the trial FE space, `V0` is the test FE space,
`bilterm`, `srcterm`, `neuterms` are integrations for bilinear term, source term
and Neumann boundary condition terms, respectively.  

Once `A` and `b` are determined, the residual is computed as the L2 Norm of `A*u_guess - b`.
"""
function compute_pde_residual(u_guess::Vector{Float64}, Ug::TrialFESpace, V0::FESpace,
	bilterm::Integration, srcterm::Integration, neuterms::Vector{Integration})::Float64

	matcontri = integrate(bilterm.f, bilterm.domain)
	neucontri = DomainContribution()
	for nf in neuterms
		neucontri += integrate(nf.f, nf.domain)
	end
	srccontri = integrate(srcterm.f, srcterm.domain)
	assem = SparseMatrixAssembler(Ug,V0)
	data = collect_cell_matrix_and_vector(Ug,V0,matcontri,srccontri+neucontri,zero(Ug))

	A, b = assemble_matrix_and_vector(assem,data)
	residual = A*u_guess - b
	return sqrt(sum(residual .* residual))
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
