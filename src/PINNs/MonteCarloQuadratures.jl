using Gridap
using Distributions
using Plots
using Flux
using ForwardDiff, ReverseDiff
using StaticArrays
using ChainRules, ChainRulesCore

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
  n_values = Int[]
  current = 1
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
  q = Gridap.ReferenceFEs.Quadrature(QUAD, montecarlo, n, dist = Uniform)
  Ω = get_triangulation(model)
  cq1 = CellQuadrature(Ω, q)
  dΩg = Measure(cq1)
  #cq2=CellQuadrature(Ω,Gridap.ReferenceFEs.Quadrature(montecarlo,(2,2)))
  cf = CellField(integrand, Ω)
  abs(sum(∫(integrand)dΩg) - exact_integral) / abs(exact_integral)
end

ns = generate_n_values(4)
exact_integral = 4 * (sin(1.0)^3) * (cos(1))
ns, errors, slope_fit = convergence_study(compute_error, ns, exact_integral, (0, 2, 0, 2), (2, 2))
display(plot(ns, errors, xaxis = :log, yaxis = :log, markershape = :auto, label = false))

model = CartesianDiscreteModel((0, 2, 0, 2), (1, 1))
Ω = get_triangulation(model)
Γ = BoundaryTriangulation(model)

num_rand_x_dir = 100

dΩ = Measure(Ω, num_rand_x_dir)
dΓ = Measure(Γ, num_rand_x_dir)
cf = CellField(integrand, Ω)

sum(∫(cf)dΩ)

# @test slope ≈ -.5 # TO-DO
D = num_dims(model);

# Dummy NN model with just monomials

poly(x) = [1, x[1], x[2], x[1] * x[2], x[1]^2, x[2]^2, x[1]^3, x[2]^3, x[1]^2 * x[2], x[1] * x[2]^2]
# this also works for Point{D,T}
num_poly_features = length(poly(Point{2,Float64}(0.0, 0.0)))
NNmodel = Chain(poly, Dense(num_poly_features, 1, identity, bias = false))
NNfunc(x) = sum(NNmodel(x)) # works for Point

# Zygote/Flux graident works with Gridap+Flux model
# TO DO: also test Gridap+Flux AD with Flux.destructure
θ, dsNNmodel = Flux.destructure(NNmodel) # destructured NN model

# Let's suppose we are solving the strong form of PDE
# Lu = f in Ω and u = g on ∂Ω. A Dirichlet boundary value problem
# Let L = -Δ, Laplacian, making the PDE Poisson problem.

# for the manufactured solution sin(πx)sin(πy)
function f(x)
  2 * π^2 * sin(π * x[1]) * sin(π * x[2])
end

function g(x) # Homogenous Dirichlet BC, satisfies the manufactured solution
  0.0
end

pderesdes(θ, x) = (f(x) + Δ(sum(dsNNmodel(θ)))(x))*(f(x) + Δ(sum(dsNNmodel(θ)))(x))

pderes(x) = (f(x) + Δ(NNfunc)(x))*(f(x) + Δ(NNfunc)(x))
bcres(x) = (NNfunc(x) - g(x))*(NNfunc(x) - g(x))

strong_res() = ∑(∫(pderes) * dΩ + ∫(bcres) * dΓ)
# as NNfunc is an implicit function of NN parameters, so is strong_res
# strong residual is our loss function, we can also take sqrt of it

# Parameters for optimization

# julia> pderes(Point(0.1,0.2))
# 15.791073260216223

# julia> Flux.gradient(() -> pderes(Point(0.1,0.2)), par)
# ERROR: Need an adjoint for constructor StaticArrays.SVector{2, Float64}. Gradient is of type SparseArrays.SparseVector{Float64, Int64}

# num_epochs = 20_000
# par = Flux.params(NNmodel)
# opt = ADAM(0.001)

# println("Strong PDE residual at the start of optimization: ", strong_res())

# history_strong_res = zeros(Float64, num_epochs + 1)
# history_strong_res[1] = strong_res()

# for i in 1:num_epochs
#   grad_loss = Flux.gradient(() -> strong_res(), par)
#   Flux.Optimise.update!(opt, par, grad_loss)
#   println("Strong residual after epoch (", i, "): ", strong_res())
#   history_strong_res[i+1] = strong_res()
# end

# display(plot(collect(1:(num_epochs+1)), history_strong_res, yaxis = :log, markershape = :auto, label = false))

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
Flux.gradient(lff,Point(1.4,1.2)) # doesn't work
Gridap.gradient(lff, Point(0.1, 0.2)) # works
ForwardDiff.gradient(lff, SVector(Point(0.1, 0.2).data)) # equiv to above under the hood. can also use the splat operator instead of .data, making it more general

But doesn't work out of the box with ReverseDiff, with the same syntax
although for simple function it works for ReverseDiff too

Related issue: https://github.com/FluxML/Zygote.jl/issues/742

TO DO: Explore Fields/AutoDiff.jl to see how Gridap handles Point in derivative
@which Tuple(Point(0.1, 0.2))
@which get_array(Point(0.1, 0.2))
Remember that Tuple is not an AbstractArray and AD don't accept it as an arg
ForwardDiff works faster for small input dimensions, like in the case of PDEs in ambient space-time. Especially when the input is of the form of SVector

But when mixing Flux and Gridap, since Flux has lots of parameters it might not be feasible to use ForwardDiff. So we need to check compativility between ForwardDiff and Flux/Zygote and also ReverseDiff. Even StaticArrays might not be efficient (seems to put pressure on the compiler) the length is large
=#

import Gridap: gradient, laplacian
using Gridap.TensorValues: tr

# Point <: AbstractVector is false, Vector is
# Point <: Number

# function Gridap.gradient(f::Function, x::Type{<:AbstractVector})
#   gradient(f,x,Gridap.Arrays.return_value(f,x))
# end

# function Gridap.gradient(f::Function,x::Type{<:AbstractVector},fx::Number)
#   ForwardDiff.gradient(f,x)
# end

# function Gridap.gradient(f::Function,x::Type{<:AbstractVector},fx::VectorValue)
#   transpose(ForwardDiff.jacobian(y->get_array(f(y)),x))
# end

# function Gridap.laplacian(f::Function, x::T) where {T<:AbstractVector}
#   laplacian(f, x, Gridap.Arrays.return_value(f, x))
# end

# function Gridap.laplacian(f::Function, x::T, fx::Number) where {T<:AbstractVector}
#   Gridap.TensorValues.tr(ForwardDiff.jacobian(y -> ForwardDiff.gradient(f, y), x))
# end

function Gridap.laplacian(f::Function, x::Vector)
  laplacian(f, x, Gridap.Arrays.return_value(f, x))
end

function Gridap.laplacian(f::Function, x::Vector, fx::Number)
  tr(ForwardDiff.jacobian(y -> ForwardDiff.gradient(f, y), x))
end

function Gridap.laplacian(f::Function, x::SVector)
  vector_x = Vector(x) # can also use collect
  laplacian(f, vector_x)
end

function Gridap.laplacian(f::Function, x::SVector, fx::Number)
  vector_x = Vector(x)
  tr(ForwardDiff.jacobian(y -> ForwardDiff.gradient(f, y), vector_x))
end

# overwriting the definition when we take point
# now Flux.gradient(h, Point(0.1, 0.2)) works
# where h(x) = laplacian(h, x)
function Gridap.laplacian(f::Function, x::Point)
  vector_x = collect(x.data) # can also use collect
  laplacian(f, vector_x)
end

function Gridap.laplacian(f::Function, x::Point, fx::Number)
  vector_x = collect(x.data)
  tr(ForwardDiff.jacobian(y -> ForwardDiff.gradient(f, y), vector_x))
end

# adding the above can make Flux.gradient(h, SVector(0.1, 0.5)) work
# passing SVector to laplacian and taking derivative with Flux caused problem

# h(SVector(Point(0.1, 0.2)...) works so we need to convert Point to SVector and
# call the AbstractVector version of laplacian The thing now would be take
# derivative of SVector with respect to Point which is causing all the problem
# supposedly, giving the SparseArrays error. May be we have to write an rrule
# and frule for that. In general converting to SVector makes it much faster or
# may be its better to overload the gradient and jacobain in AD which specialize
# well for SVector to also specialize for Point with an rrule and frule But
# anyway having an SVector doesn't create any advantage for Flux.params as the
# length is huge

#@time laplacian(f, [0.1,0.2])

# julia> g(x) = Gridap.TensorValues.tr(ForwardDiff.jacobian(y->ForwardDiff.gradient(f,y), x))
# g (generic function with 1 method)

# julia> g([0.1, 0.2])
# 2.6

#=

julia> laplacian(f, [0.1, 0.2])
-70.77184725054846

julia> g(x) = Gridap.TensorValues.tr(ForwardDiff.jacobian(y->ForwardDiff.gradient(f,y), x))
g (generic function with 1 method)

julia> g([0.1, 0.2])
-70.77184725054846

julia> Flux.gradient(g, [0.1,0.2])
(  [1]  =  -684.281
  [2]  =  -306.02,)

julia> @time Flux.gradient(g, [0.1,0.2])
  0.000096 seconds (54 allocations: 3.969 KiB)
(  [1]  =  -684.281
  [2]  =  -306.02,)

julia> @time ForwardDiff.gradient(g, [0.1,0.2])
  4.922733 seconds (17.30 M allocations: 1.188 GiB, 4.82% gc time, 99.98% compilation time)
2-element Vector{Float64}:
 -684.2808176329473
 -306.0196847852814

julia> dl = @time Flux.gradient(g, SVector(Point(0.1, 0.2)...))
  0.000046 seconds (37 allocations: 2.062 KiB)
([-684.2808176329473, -306.0196847852814],)

julia> dl = @time Flux.gradient(g, SVector(Point(0.1, 0.4)...))
  0.000049 seconds (37 allocations: 2.062 KiB)
([-1107.189620779677, -116.88911836144842],)

dl = @time ForwardDiff.gradient(g, SVector(Point(0.1, 0.2)...))
  0.144896 seconds (838.80 k allocations: 40.235 MiB, 99.98% compilation time)
2-element SVector{2, Float64} with indices SOneTo(2):
 -684.2808176329473
 -306.0196847852814

 julia> dl = @time ForwardDiff.gradient(g, SVector(Point(0.1, 0.2)...))
  0.000013 seconds (4 allocations: 704 bytes)
2-element SVector{2, Float64} with indices SOneTo(2):
 -684.2808176329473
 -306.0196847852814

 Althrough ForwardDiff is faster, as input size is very small in our Dimension, in case of NNmodel we would have many parameters and using Zygote or ReverseDiff would be more beneficial

 julia> dl = @time ReverseDiff.gradient(g, [0.1, 0.2])
  3.335937 seconds (11.95 M allocations: 748.368 MiB, 4.78% gc time, 99.97% compilation time)
2-element Vector{Float64}:
 -684.2808176329473
 -306.0196847852814

julia> dl = @time ReverseDiff.gradient(g, [0.1, 0.2])
  0.000098 seconds (571 allocations: 22.984 KiB)
2-element Vector{Float64}:
 -684.2808176329473
 -306.0196847852814

 In case of ReverseDiff having SVector doesn't work

 julia> @time Flux.gradient(h, [0.2,0.3])
  0.000123 seconds (92 allocations: 8.344 KiB)
(  [1]  =  -801.17
  [2]  =  -422.909,)

julia> @time Flux.gradient(h, SVector(0.1, 0,2))
ERROR: Need an adjoint for constructor SVector{3, Float64}. Gradient is of type SparseArrays.SparseVector{Float64, Int64}

h(x) = laplacian(f, x)

function lap(f::Function, x::SVector)
           Gridap.TensorValues.tr(ForwardDiff.jacobian(y -> ForwardDiff.gradient(f, y), x))
       end
lap (generic function with 1 method)

julia> lap(f, SVector(0.1, 0.2))
0.0

julia> f(x::SVector) = sum(x.^3)
f (generic function with 2 methods)

julia> lap(f, SVector(0.1, 0.2))
1.8000000000000003

julia>

julia> lf(x) = lap(f, x)
lf (generic function with 1 method)

julia> lf(SVector(0.1, 0.2))
1.8000000000000003

julia> Flux.gradient(lf, SVector(0.1, 0.2))
([6.0, 6.0],)

 =#
