using Gridap
using Distributions
using Plots
using Flux
# using ReverseDiff

# import Base: +, *
# +(f::Function, g::Function) = x -> f(x) + g(x)
# *(f::Function, g::Function) = x -> f(x)*g(x)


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

# strictly for an n-cube reference cell
function Gridap.ReferenceFEs.Quadrature(
  p::Polytope{D},
  ::MonteCarlo,
  num_points::Integer;
  dist::Type{<:Distribution{Univariate}} = Uniform,
  T = Float64) where {D}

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
  p::Polytope{D},
  num_points::Integer,
  random_dist) where {D}

  # TO-DO: to see how we can extract the range from p

  # generating random vector on the fly
  # rand_points = rand(random_dist, (D, num_points))

  x = Vector{Point{D,T}}(undef, num_points)
  w = fill(one(T) / T(num_points), num_points)

  for i in 1:num_points
    x[i] = convert(Point{D, T}, rand(random_dist, D))
  end

  msg = "$(D)-dim MonteCarlo Quadrature with $(num_points) random evaluation points in each cell"
  Gridap.ReferenceFEs.GenericQuadrature(x, w, msg)
end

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
   dΩg = Measure(cq1)
   #cq2=CellQuadrature(Ω,Gridap.ReferenceFEs.Quadrature(montecarlo,(2,2)))
   cf = CellField(integrand,Ω)
   abs(sum(∫(integrand)dΩg)-exact_integral)/abs(exact_integral)
end

ns = generate_n_values(3)
exact_integral = 4*(sin(1.0)^3)*(cos(1))
ns,errors,slope_fit = convergence_study(compute_error,ns,exact_integral,(0,2,0,2),(2,2))
display(plot(ns, errors, xaxis=:log, yaxis=:log, markershape=:auto, label=false))

model = CartesianDiscreteModel((0,2,0,2),(1,1))
Ω = get_triangulation(model)
Γ = BoundaryTriangulation(model)

num_rand_x_dir = 100

dΩ = Measure(Ω,num_rand_x_dir)
dΓ = Measure(Γ,num_rand_x_dir)
cf = CellField(integrand,Ω)

sum(∫(cf)dΩ)

# @test slope ≈ -.5 # TO-DO
D = num_dims(model);
# Dummy NN model with just monomials

poly(x) = [1, x[1], x[2], x[1]*x[2], x[1]^2, x[2]^2, x[1]^3, x[2]^3, x[1]^2*x[2], x[1]*x[2]^2]
# this also works for Point{D,T}
num_poly_features = length(poly(Point{2,Float64}(0.,0.)))
NNmodel = Chain(poly, Dense(num_poly_features, 1, bias=false))
NNfunc(x) = sum(NNmodel(x)) # works for Point

# Zygote/Flux graident works with Gridap+Flux model
# TO DO: also test Gridap+Flux AD with Flux.destructure
θ, dsNNmodel = Flux.destructure(NNmodel) # destructured NN model

# Let's suppose we are solving the strong form of PDE
# Lu = f in Ω and u = g on ∂Ω. A Dirichlet boundary value problem
# Let L = -Δ, Laplacian, making the PDE Poisson problem.

# for the manufactured solution sin(πx)sin(πy)
function f(x)
  2* π^2 * sin(π*x[1])*sin(π*x[2])
end

function g(x) # Homogenous Dirichlet BC, satisfies the manufactured solution
  0.0
end

pderesdes(θ, x) = (f(x) + Δ(sum(dsNNmodel(θ)))(x)).^2

pderes(x) = (f(x) + Δ(NNfunc)(x))^2
bcres(x) = (NNfunc(x) - g(x))^2

strong_res() = ∑(∫(pderes)*dΩ  + ∫(bcres)*dΓ)
# as NNfunc is an implicit function of NN parameters, so is strong_res
# strong residual is our loss function, we can also take sqrt of it

# Parameters for optimization

# julia> pderes(Point(0.1,0.2))
# 15.791073260216223

# julia> Flux.gradient(() -> pderes(Point(0.1,0.2)), par)
# ERROR: Need an adjoint for constructor StaticArrays.SVector{2, Float64}. Gradient is of type SparseArrays.SparseVector{Float64, Int64}

num_epochs = 20_000
par = Flux.params(NNmodel)
opt = ADAM(0.001)

println("Strong PDE residual at the start of optimization: ", strong_res())

history_strong_res = zeros(Float64, num_epochs+1)
history_strong_res[1] = strong_res()

for i in 1:num_epochs
  grad_loss = Flux.gradient(() -> strong_res(), par)
  Flux.Optimise.update!(opt, par, grad_loss)
  println("Strong residual after epoch (", i, "): ", strong_res())
  history_strong_res[i+1] = strong_res()
end

display(plot(collect(1:(num_epochs+1)), history_strong_res, yaxis=:log, markershape=:auto, label=false))

#=
strong_res() = ∑(∫(pderes)*dΩ  + ∫(bcres)*dΓ)

Flux.gradient(() -> strong_res(), par) doesn't work out of the box

- either we might have add ChainRules for something related to cell fields
- or an easier solution might be to employ ReverseDiff on destructured NNmodel

even the simple case below results in an error

```julia
Flux.gradient(() -> pderes(Point(0.1,0.2)), par)
ERROR: Need an adjoint for constructor StaticArrays.SVector{2, Float64}. Gradient is of type SparseArrays.SparseVector{Float64, Int64}
```

so Flux.gradient doesn't go well out of the box with Δ from gridap.

point.data check gridap gradient

MWE of the above error:

using Gridap
using Flux
function f(x)
  sin(x[1])*cos(x[2])
end

lf=laplacian(f)
lf(Point(1.4,1.2))

glf=Gridap.gradient(lf)
glf(Point(1.4,1.2))

lff(x)=laplacian(f)(x)
Flux.gradient(lff,Point(1.4,1.2))

=#
