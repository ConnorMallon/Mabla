module MonteCarloQuadraturesTests

using Test
using Mabla
using Gridap
using Gridap.ReferenceFEs
using FillArrays

# Tests for the working of MonteCarlo quadrature

model = CartesianDiscreteModel((-1.,1.,-1.,1.),(3,3))
model_simplex = simplexify(model)
Ω = Triangulation(model)
Ωs = Triangulation(model_simplex)

N = 50
D = num_dims(model)
quad = Quadrature(montecarlo,N)
quad_f32 = Quadrature(montecarlo,N,T=Float32)

dΩ = Measure(Ω,quad)
dΩ_f32 = Measure(Ω,quad_f32)

dΩs = Measure(Ωs,quad)
dΩs_f32 = Measure(Ωs,quad_f32)

# Float64 tests
@test length(dΩ.quad.cell_point) == num_cells(Ω)
@test length(dΩ.quad.cell_point.value) == N
@test dΩ.quad.cell_point.value isa Vector{Point{D,Float64}}
@test length(dΩ.quad.cell_weight) == num_cells(Ω)
@test length(dΩ.quad.cell_weight.value) == N
@test dΩ.quad.cell_weight.value isa Fill{Float64}
@test dΩ.quad.cell_weight.value.value == 1/N

@test length(dΩs.quad.cell_point) == num_cells(Ωs)
@test length(dΩs.quad.cell_point[1]) == N
@test dΩs.quad.cell_point[1] isa Vector{Point{D,Float64}}
@test length(dΩs.quad.cell_weight) == num_cells(Ωs)
@test length(dΩs.quad.cell_weight[1]) == N
@test dΩs.quad.cell_weight[1] isa Fill{Float64}
@test dΩs.quad.cell_weight[1].value == 1/(2*N)

# Float32 tests
@test length(dΩ_f32.quad.cell_point) == num_cells(Ω)
@test length(dΩ_f32.quad.cell_point.value) == N
@test dΩ_f32.quad.cell_point.value isa Vector{Point{D,Float32}}
@test length(dΩ_f32.quad.cell_weight) == num_cells(Ω)
@test length(dΩ_f32.quad.cell_weight.value) == N
@test dΩ_f32.quad.cell_weight.value isa Fill{Float32}
@test dΩ_f32.quad.cell_weight.value.value == Float32(1/N)

@test length(dΩs_f32.quad.cell_point) == num_cells(Ωs)
@test length(dΩs_f32.quad.cell_point[1]) == N
@test dΩs_f32.quad.cell_point[1] isa Vector{Point{D,Float32}}
@test length(dΩs_f32.quad.cell_weight) == num_cells(Ωs)
@test length(dΩs_f32.quad.cell_weight[1]) == N
@test dΩs_f32.quad.cell_weight[1] isa Fill{Float32}
@test dΩs_f32.quad.cell_weight[1].value == Float32(1/(2*N))

# Tests for the convergence study of MonteCarlo quadrature (1/√N)

function slope(hs, errors)
  x = log10.(hs)
  y = log10.(errors)
  linreg = hcat(fill!(similar(x), 1), x) \ y
  linreg[2]
end

"""
Generates the values of n used for the convergence study within range
[1:min(10^k,n_max)] using a logarithmic distribution of the sample points.
"""
function generate_n_values(k)
  n_values = Int[]
  current = 100
  for power = 1:k
    for coefficient = 2:10
      n = coefficient * current
      append!(n_values, n)
    end
    current = current * 10
  end
  return [1, n_values[1:end]...]
end

"""
  Performs a convergence study.
  Returns a tuple with three entries.
    [1] Values of h.
    [2] Relative errors.
    [3] Slope of the log(h)-log(err) relative error convergence curve.
"""
function convergence_study(f, num_points_in_any_dir, exact_integral, args...)
  errors = Float64[]
  model = CartesianDiscreteModel(args...)
  for num_points in num_points_in_any_dir
    err = f(model, num_points, exact_integral)
    append!(errors, err)
  end
  return num_points_in_any_dir, errors, slope(num_points_in_any_dir, errors)
end

function integrand(x)
  sin(x[1]) * cos(x[2])
end

function compute_error(model, n, exact_integral)
  # TO-DO: generate array of MonteCarlo quadratures and call the
  # appropriate constructor of CellQuadrature
  q = Gridap.ReferenceFEs.Quadrature(QUAD, montecarlo, n) # TRI,SEGMENT,VERTEX
  Ω = get_triangulation(model)
  cq = CellQuadrature(Ω, q)
  dΩg = Measure(cq)
  cf = CellField(integrand, Ω)
  abs(sum(∫(integrand)dΩg) - exact_integral) / abs(exact_integral)
end

ns = generate_n_values(5)
exact_integral = 4 * (sin(1.0)^3) * (cos(1))
ns, errors, slope_fit = convergence_study(compute_error, ns, exact_integral, (0, 2, 0, 2), (2, 2))

@test -0.6 <= slope_fit <= -0.4

end
