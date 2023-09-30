# Here we implement the plain vanilla MonteCarlo quadratures #

# TO DO: try other distributions - either self-defined or from Distributions.jl
# genuinely multi-dimensional distributions usage would be useful as well.

# First goal is to have a consistent usage of Quadrature args and kwargs and
# dist args and kwargs, propagate the T from Measure and CellQuadrature into
# Quadrature method ## Done!##

# we can look at MonteCarloQuadratures.jl see check on how a function is used
# to create a distribution - probably something like piecewise Uniform dist.

struct MonteCarlo <: Gridap.ReferenceFEs.QuadratureName end

const montecarlo = MonteCarlo()

# this might result in an unknown behaviour even for simplices
# his should be restricted to only n_cubes
# probably change the Distribution supertype to Multivariate
function _build_distribution(
  p::Polytope{D},
  ::Type{S},
  args...; kwargs...) where {D,S<:Distribution{<:Univariate}}

  if (D == 0)
    return
  end

  msg = """\n
  Providing arbitrary Distribution is available only for n-cubes
  """
  @assert is_n_cube(p)

  pmin, pmax = Gridap.ReferenceFEs.get_bounding_box(p)
  S(pmin[D],pmax[D],args...; kwargs...)
end

function _build_distribution(
  p::Polytope{D},
  ::Type{S},
  args...; kwargs...) where {D,S<:Union{<:Uniform}}

  if (D == 0)
    return
  end
  # Note: We are assuming here that the bounding box is
  #       an n-cube s.t. all dimensions are of the same length.

  # Note: we are assuming that the code that is consuming the distribution
  #       is going to use the same distribution generate the point in each
  #       direction
  pmin, pmax = Gridap.ReferenceFEs.get_bounding_box(p)
  # bounding box doesn't work as intended for TRI

  S(pmin[D],pmax[D],args...; kwargs...) # temporary fix for simplices
end

# This method is for specifying number of points direction wise
# TO-DO: what kind of extra keyword args may we need
#        to fully customize the prng process
function Gridap.ReferenceFEs.Quadrature(
  p::Polytope{D},
  ::MonteCarlo,
  num_points_x_dir::NTuple{D,<:Integer},
  dist_args...;
  dist_type::Type{<:Distribution{Univariate}} = Uniform,
  random_seed::Int = 0,
  T = Float64,
  dist_kwargs...) where {D}

  msg = """\n
  Currently only direction wise Uniform Distribution is supported!
  """
  @assert dist_type == Uniform

  random_dist = _build_distribution(p,dist_type,dist_args...; dist_kwargs...)

  msg = """\n
  This `MonteCarlo` quadrature method is only available for n-cubes.
  """
  @assert is_n_cube(p) msg
  if is_n_cube(p)
    _generate_montecarlo_quadrature(T, p, num_points_x_dir, random_dist, random_seed)
  else
    @assert false
  end
end

# This method is for specifying number of points direction wise
function _generate_montecarlo_quadrature(
  T::Type{<:AbstractFloat},
  p::Polytope{D},
  num_points_x_dir::NTuple{D,<:Integer},
  random_dist,
  random_seed) where {D}

  Random.seed!(random_seed)

  # TO-DO: to see how we can extract the range from p
  points_x_dir = [_generate_random_values(T, n, random_dist)
                  for (i, n) in enumerate(num_points_x_dir)]
  cis = CartesianIndices(num_points_x_dir)
  N = prod(num_points_x_dir)
  x = Array{Point{D,T}}(undef, N)
  w = Fill(one(T) / T(N), N)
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
  # Returns a vector of size N with random values within range
  rand(random_dist, N)
end

# This is for sampling a given number of points in reference cell
# Strictly for an n-cube reference cell
function Gridap.ReferenceFEs.Quadrature(
  p::Polytope,
  ::MonteCarlo,
  num_points::Integer,
  dist_args...;
  dist_type::Type{<:Distribution{Univariate}} = Uniform,
  random_seed::Int = 0,
  T = Float64,
  dist_kwargs...)

  random_dist = _build_distribution(p,dist_type,dist_args...; dist_kwargs...)

  msg = """\n
  This `MonteCarlo` quadrature method is only available for n-cubes and TRI.
  """
  @assert (is_n_cube(p) || p == TRI) msg
  if is_n_cube(p)
    _generate_montecarlo_quadrature(T, p, num_points, random_dist, random_seed)
  elseif p == TRI # is_simplex(...) to be used in general
    _generate_montecarlo_quadrature_on_TRI(T, num_points, random_dist, random_seed)
  else
    @assert false
  end
end

# This is for sampling a given number of points in reference cell
# Strictly for an n-cube reference cell
function _generate_montecarlo_quadrature(
  T::Type{<:AbstractFloat},
  p::Polytope,
  total_num_points::Integer,
  random_dist,
  random_seed)

  Random.seed!(random_seed)

  D = num_cell_dims(p)
  x = Vector{Point{D,T}}(undef, total_num_points)
  w = Fill(one(T) / T(total_num_points), total_num_points)

  for i in 1:total_num_points
    x[i] = convert(Point{D, T}, rand(random_dist, D))
  end

  msg = "MonteCarlo Quadrature with $(total_num_points) random evaluation points"
  Gridap.ReferenceFEs.GenericQuadrature(x, w, msg)
end

# have to plot and check the point distribution
# based on https://math.stackexchange.com/questions/18686/uniform-random-point-in-triangle-in-3d
# this is for triangles only i.e. 2D (can be embedded in a higher dim as well)
# have to extend for in general simplices of general order
function _generate_montecarlo_quadrature_on_TRI(
  T::Type{<:AbstractFloat},
  total_num_points::Integer,
  random_dist,
  random_seed)

  Random.seed!(random_seed)

  D = 2 # hard coded for a triangle, will remove later
  x = Vector{Point{D,T}}(undef, total_num_points)
  w = Fill(one(T) / T(2*total_num_points), total_num_points)

  for i in 1:total_num_points
    r = rand(random_dist, D)
    x[i] = Point{D, T}(√r[1]*(1-r[2]),r[2]√r[1])
  end

  msg = "MonteCarlo Quadrature with $(total_num_points) random evaluation points"
  Gridap.ReferenceFEs.GenericQuadrature(x, w, msg)
end

# general simplex case - uniform distribution of points
# http://blog.geomblog.org/2005/10/sampling-from-simplex.html
# https://math.stackexchange.com/questions/502583/uniform-sampling-of-points-on-a-simplex
# https://math.stackexchange.com/questions/18686/uniform-random-point-in-triangle-in-3d
# works for all kind of simplices so we can extend it now
# TO DO: Add MonteCarlo quadrature for general "reference" simplices

# to handle boundary points of segments #

function _vertex_quadrature(::Type{T}) where T
  x = [zero(Point{0,T})]
  w = [one(T)]

  msg = "MonteCarlo Quadrature with a single point on 0-dim domain"
  Gridap.ReferenceFEs.GenericQuadrature(x, w, msg)
end

function _generate_montecarlo_quadrature(
  T::Type{<:AbstractFloat},
  p::Polytope{0},
  num_points::Integer,
  random_dist,
  random_seed)

  return _vertex_quadrature(T)
end

function _generate_montecarlo_quadrature(
  T::Type{<:AbstractFloat},
  p::Polytope{0},
  num_points::Tuple{Int},
  random_dist,
  random_seed)
  
  return _vertex_quadrature(T)
end

# think about having external library to perform Quadrature
# especially adaptive quadrature (can start with VEGAS, VEGAS+, but VEGAS
# has refinement which is rigid - octree sort of)
# VEGAS on simplices? atleast to start with in 2D
