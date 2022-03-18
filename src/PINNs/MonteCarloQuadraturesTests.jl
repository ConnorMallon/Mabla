# function slope(hs, errors)
#   x = log10.(hs)
#   y = log10.(errors)
#   linreg = hcat(fill!(similar(x), 1), x) \ y
#   linreg[2]
# end

"""
Generates the values of n used for the convergence study within range
[1:min(10^k,n_max)] using a logarithmic distribution of the sample points.
"""
# function generate_n_values(k)
#   n_values = Int[]
#   current = 1
#   for power = 1:k
#     for coefficient = 2:10
#       n = coefficient * current
#       append!(n_values, n)
#     end
#     current = current * 10
#   end
#   return [1, n_values[1:end]...]
# end

"""
   Performs a convergence study.
   Returns a tuple with three entries.
     [1] Values of h.
     [2] Relative errors.
     [3] Slope of the log(h)-log(err) relative error convergence curve.
"""
# function convergence_study(f, num_points_in_any_dir, exact_integral, args...)
#   errors = Float64[]
#   model = CartesianDiscreteModel(args...)
#   for num_points in num_points_in_any_dir
#     err = f(model, num_points, exact_integral)
#     append!(errors, err)
#   end
#   return num_points_in_any_dir, errors, slope(num_points_in_any_dir, errors)
# end

# function integrand(x)
#   sin(x[1]) * cos(x[2])
# end

# function compute_error(model, n, exact_integral)
#   # TO-DO: generate array of MonteCarlo quadratures and call the
#   # appropriate constructor of CellQuadrature
#   q = Gridap.ReferenceFEs.Quadrature(QUAD, montecarlo, n, dist = Uniform)
#   Ω = get_triangulation(model)
#   cq1 = CellQuadrature(Ω, q)
#   dΩg = Measure(cq1)
#   #cq2=CellQuadrature(Ω,Gridap.ReferenceFEs.Quadrature(montecarlo,(2,2)))
#   cf = CellField(integrand, Ω)
#   abs(sum(∫(integrand)dΩg) - exact_integral) / abs(exact_integral)
# end

# ns = generate_n_values(4)
# exact_integral = 4 * (sin(1.0)^3) * (cos(1))
# ns, errors, slope_fit = convergence_study(compute_error, ns, exact_integral, (0, 2, 0, 2), (2, 2))
# display(plot(ns, errors, xaxis = :log, yaxis = :log, markershape = :auto, label = false))

# @test slope ≈ -.5 # TO-DO
# cf = CellField(integrand, Ω)
# sum(∫(cf)dΩ)
