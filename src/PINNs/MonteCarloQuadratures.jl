using Gridap
using Distributions
using Plots

struct MonteCarlo <: Gridap.ReferenceFEs.QuadratureName end
# check subtypes of QuadratureName, our method should be updated there
const montecarlo = MonteCarlo()

# function build_distribution(p::Polytope,::DistributionType,args...)
# end

# TO-DO: what kind of extra keyword args may we need
#        to fully customize the png process
function Gridap.ReferenceFEs.Quadrature(
  p::Polytope{D},
  ::MonteCarlo,
  num_points_x_dir::NTuple{D,<:Integer};
  dist::Type{<:Distribution{Univariate}} = Uniform,
  T=Float64) where D

  msg = """\n
  `MonteCarlo` quadrature rule only available for n-cubes.
  """
  @assert is_n_cube(p) msg
  if is_n_cube(p)
    random_dist=dist(0,1)
    _generate_montecarlo_quadrature(T, p, num_points_x_dir, random_dist)
  else
    @assert false
  end
end

function _generate_montecarlo_quadrature(
  T::Type{<:AbstractFloat},
  p::Polytope{D},
  num_points_x_dir::NTuple{D,<:Integer},
  random_dist) where D

  # TO-DO: to see how we can extract the range from p
  points_x_dir = [_generate_random_values(T,n,random_dist)
                      for (i,n) in enumerate(num_points_x_dir) ]
  cis = CartesianIndices(num_points_x_dir)
  N = prod(num_points_x_dir)
  x = Array{Point{D,T}}(undef,N)
  w = fill(one(T)/T(N),N)
  current_point = Vector{T}(undef,D)
  for (i, ci) in enumerate(cis)
    tci = Tuple(ci)
    for (d,i) in enumerate(tci)
      current_point[d] = points_x_dir[d][i]
    end
    x[i] = Point(current_point...)
  end
  msg = "$(D)-dim MonteCarlo Quadrature with $(num_points_x_dir) evaluation points per direction"
  Gridap.ReferenceFEs.GenericQuadrature(x, w, msg)
end

function _generate_random_values(T::Type{<:AbstractFloat}, N, random_dist)
  # Returns a vector if size N with random values within range
  # TO-DO: leverage random_Dist -- Done!
  rand(random_dist, N)
end

function slope(hs,errors)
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
  n_values=Int[]
  current=1
  for power=1:k
    for coefficient=2:10
       n=coefficient*current
       append!(n_values,n)
    end
    current=current*10
  end
  return [1,n_values[1:end]...]
end

"""
   Performs a convergence study.
   Returns a tuple with three entries.
     [1] Values of h.
     [2] Relative errors.
     [3] Slope of the log(h)-log(err) relative error convergence curve.
"""
function convergence_study(f,num_points_in_any_dir,exact_integral,args...)
   errors=Float64[]
   model=CartesianDiscreteModel(args...)
   for num_points in num_points_in_any_dir
     err=f(model,num_points,exact_integral)
     append!(errors,err)
   end
   return num_points_in_any_dir,errors,slope(num_points_in_any_dir,errors)
end

function integrand(x)
  sin(x[1])*cos(x[2])
end

function compute_error(model, n, exact_integral)
   # TO-DO: generate array of MonteCarlo quadratures and call the
   # appropriate constructor of CellQuadrature
   q = Gridap.ReferenceFEs.Quadrature(QUAD, montecarlo, (n,n), dist=Uniform)
   Ω = get_triangulation(model)
   cq1 = CellQuadrature(Ω,q)
   dΩ = Measure(cq1)
   #cq2=CellQuadrature(Ω,Gridap.ReferenceFEs.Quadrature(montecarlo,(2,2)))
   cf = CellField(integrand,Ω)
   abs(sum(∫(cf)dΩ)-exact_integral)/abs(exact_integral)
end

ns = generate_n_values(3)
exact_integral = 4*(sin(1.0)^3)*(cos(1))
ns,errors,slope_fit = convergence_study(compute_error,ns,exact_integral,(0,2,0,2),(2,2))
display(plot(ns, errors, xaxis=:log, yaxis=:log, markershape=:auto))

model = CartesianDiscreteModel((0,2,0,2),(1,1))
Ω = get_triangulation(model)
dΩg = Measure(Ω,100)
cf = CellField(integrand,Ω)
sum(∫(cf)dΩg)

# @test slope ≈ -.5 # TO-DO
