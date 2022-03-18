using Gridap
using Distributions
using Plots
using Flux
using ForwardDiff, ReverseDiff
using StaticArrays
using ChainRules, ChainRulesCore
using DiffResults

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
  T = Float64) where {D}

  msg = """\n
  `MonteCarlo` quadrature rule only available for n-cubes.
  """
  @assert is_n_cube(p) msg
  if is_n_cube(p)
    random_dist = dist(0, 1)
    _generate_montecarlo_quadrature(T, p, num_points_x_dir, random_dist)
  else
    @assert false
  end
end

function _generate_montecarlo_quadrature(
  T::Type{<:AbstractFloat},
  p::Polytope{D},
  num_points_x_dir::NTuple{D,<:Integer},
  random_dist) where {D}

  # TO-DO: to see how we can extract the range from p
  points_x_dir = [_generate_random_values(T, n, random_dist)
                  for (i, n) in enumerate(num_points_x_dir)]
  cis = CartesianIndices(num_points_x_dir)
  N = prod(num_points_x_dir)
  x = Array{Point{D,T}}(undef, N)
  w = fill(one(T) / T(N), N)
  current_point = Vector{T}(undef, D)
  for (i, ci) in enumerate(cis)
    tci = Tuple(ci)
    for (d, i) in enumerate(tci)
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
  rand(random_dist, N) # returns a vector
end

# strictly for an n-cube reference cell
function Gridap.ReferenceFEs.Quadrature(
  p::Polytope,
  ::MonteCarlo,
  num_points::Integer;
  dist::Type{<:Distribution{Univariate}} = Uniform,
  T = Float64)

  msg = """\n
  `MonteCarlo` quadrature rule only available for n-cubes.
  """
  @assert is_n_cube(p) msg
  if is_n_cube(p)
    random_dist = dist(0, 1)
    _generate_montecarlo_quadrature(T, p, num_points, random_dist)
  else
    @assert false
  end
end

# strictly for an n-cube reference cell
function _generate_montecarlo_quadrature(
  T::Type{<:AbstractFloat},
  p::Polytope,
  num_points::Integer,
  random_dist)

  # TO-DO: to see how we can extract the range from p

  # generating random vector on the fly
  # rand_points = rand(random_dist, (D, num_points))

  D = num_dims(p) # Dimension of the reference cell

  total_num_points = num_points^D
  # Need to fix for Polytope{0} and run it in 1D

  x = Vector{Point{D,T}}(undef, total_num_points)
  w = fill(one(T) / T(total_num_points), total_num_points)

  for i in 1:total_num_points
    x[i] = convert(Point{D, T}, rand(random_dist, D))
  end

  msg = "MonteCarlo Quadrature with $(num_points) random evaluation points for each reference cell direction"
  Gridap.ReferenceFEs.GenericQuadrature(x, w, msg)
end

function _generate_montecarlo_quadrature(
  T::Type{<:AbstractFloat},
  p::Polytope{0},
  num_points::Integer,
  random_dist)

  x = [zero(Point(0,T))]
  w = [one(T)]

  msg = "When the polytope dimension is Zero we have 0.0 as our ref. quad point"
  Gridap.ReferenceFEs.GenericQuadrature(x, w, msg)
end

# TO DO: have to automatically select the Quadrature for the polytope dimension
# See how Gridap does this
