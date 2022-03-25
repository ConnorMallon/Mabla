#=

At present, out of the box both ReverseDiff and Flux/Zygote gradient do not work
with the integrated Gridap CellFields, even when using destructured Flux models.

Although it is good that ForwardDiff works out of the box without any changes
with both Flux model and the destructured version. But this comes at the
computational cost, which becomes very significant once we have deeper layers.
One thing that can be explored is having a Chunk size in ForwardDiff.Config
which seems to speedup the gradient computation.

But sooner or later it would be more realistic to have ReverseDiff and Zygote,
atleast ReverseDiff working as loss function are usually functions of hundreds
of parameters (just have two hidden layers with 10 neurons each, results in 141
parameters, and if we have trainable activation it is even higher). And the
computational cost also increases when we have Float64 computations instead of
Float32 computations, especially in ForwardDiff when we have to do this for each
parameter.

We must note that Gridap internally uses ForwardDiff for Function gradients,
without Chunks and Caches. But has Cache usage for Gridap Arrays and CellFields

So both ReverseDiff and Zygote haver two challenges: first handle the Point type
and second take the derivative of the ForwardDiff call, which further involves Gridap Lazy computations.

=#

using Flux
using Gridap
using Zygote
using ForwardDiff
using ForwardDiff: gradient as fdgrad
using ReverseDiff
using ReverseDiff: gradient as rdgrad
using StaticArrays
using ChainRulesCore
using Gridap.TensorValues: tr
using ChainRulesCore: rrule
using Zygote: gradient as zygrad
using Zygote: @adjoint
using Functors


function f(x)
  sin(x[1])*cos(x[2])
end

Δf = Gridap.Δ(f) # equivalent to laplacian(f) or Δ ≣ ∇²
p = Point(0.1,0.2)
Δf(p)

∇f = Gridap.∇(Δf) # equivalent to gradient(f)
∇f(p)

lf(x)=laplacian(f)(x)
# first we need to observe that the lf works only if the input in a Point


Flux.gradient(lf, p) # doesn't work
# ERROR: Need an adjoint for constructor SVector{2, Float64}. Gradient is of
# type SparseArrays.SparseVector{Float64, Int64}
Flux.gradient(lf, SVector(p.data))
# ERROR: Need an adjoint for constructor SVector{2, Float64}. Gradient is of
# type SparseArrays.SparseVector{Float64, Int64}

Gridap.gradient(lf, p) # works
ForwardDiff.gradient(lf, SVector(p.data))
# equiv to above under the hood. can also use the splat operator instead of
# .data, making it more general
ReverseDiff.gradient(lf, SVector(p.data))
ReverseDiff.gradient(lf, [0.1,0.2])
function run()

  # FE model, triangulation and measures
  n = 1
  model = CartesianDiscreteModel((0.,1.,0.,1.), (n,n))
  Ω = Triangulation(model)
  Γ = BoundaryTriangulation(model)
  D = num_dims(model)

  # Default Gauss integration
  degree = 10
  ∂Ω = Measure(Ω, degree)
  ∂Γ = Measure(Γ, degree)

  # Monte Carlo Integration but fixed random points in ref cell mapped to all
  # cells. Having different ones on each cell can increase the storage
  # requirements
  # num_rand_points = 2500
  # qΩ = Gridap.ReferenceFEs.Quadrature(QUAD, montecarlo, num_rand_points, dist_type = Uniform)
  # qΓ = Gridap.ReferenceFEs.Quadrature(SEGMENT, montecarlo, num_rand_points, dist_type = Uniform)
  # cqΩ = CellQuadrature(Ω, qΩ)
  # cqΓ = CellQuadrature(Γ, qΓ)
  # ∂Ω = Measure(cqΩ)
  # ∂Γ = Measure(cqΓ)

  # Manufactured solutions
  function u_exact(x)
    # sin(cos(5.0*x[1])*x[2]^2)
    x[1]^2 + x[2]^2 + x[1]*x[2]
  end

  function f(x)
    # -Δ(u_exact)(x)
    -Δ(u_exact, x, 0)
  end

  function g(x)
    u_exact(x)
  end

  # FE approximation spaces - trial and test function spaces
  order = 2
  reffe = ReferenceFE(lagrangian,Float64,order) # can also try Float32
  # but remember quadrature is in Float64
  Vₕ = TestFESpace(model,reffe,conformity=:H1,dirichlet_tags="boundary")
  Uₕ = TrialFESpace(Vₕ,g)

  # Weak form and FE problem
  a(u,v) = ∫( ∇(v)⊙∇(u) )*∂Ω
  b(v) = ∫( v*f )*∂Ω
  op = AffineFEOperator(a,b,Uₕ,Vₕ)

  # FE solution
  uₕ = solve(op)

  return uₕ
end

uh = run()

function laplacianRD(f::Function, x::Point)
  laplacianRD(f,x,Gridap.Arrays.return_value(f,x))
end

function laplacianRD(f::Function, x::Point, fx::Number)
  tr(ReverseDiff.jacobian(y->ReverseDiff.gradient(f,y), collect(Tuple(x))))
end
# collect(Tuple(x))
# get_sizedvec
# julia> t = ReverseDiff.gradient(f, SVector(0.1,0.2))
# 2-element MVector{2, Float64} with indices SOneTo(2):
#   0.975170327201816
#  -0.019833838076209875
# ReverseDiff with SVector returns an MVector, let say mv
# We can convert it into SVector(mv)

get_sizedvec(x::Point{D,T}) where {D,T} = SizedVector{D,T}(Tuple(x))

const Δᴿ = laplacianRD

function laplacianFlux(f::Function, x::Point)
  laplacianF(f, x, Gridap.Arrays.return_value(f,x))
end

function laplacianFlux(f::Function, x::Point, fx::Number)
  tr(Flux.jacobian(y->Flux.gradient(f,y), get_array(x)))
end
# collect(Tuple(x))

function laplacianZ(f::Function, x::Point)
  laplacianZ(f, x, Gridap.Arrays.return_value(f,x))
end

function laplacianZ(f::Function, x::Point, fx::Number)
  sum.(Zygote.diaghessian(f, get_array(p)))[1]
end

p = Point(0.1,0.2)

# can use first at the end of the chain to get [1] element
# y, back = Zygote.pullback(h, [1.])

function lpl(f::Function, p::Point)
  tmp = get_array(p)
  tr(ForwardDiff.hessian(f, tmp))
  # having get_array directly also results in the same timing
end

function laplacian_new(f::Function, x::Point)
  laplacian_new(f, x, Gridap.Arrays.return_value(f,x))
end

function laplacian_new(f::Function, x::Point{D,T}, fx::Number) where {D,T}
  # tmp = collect(Tuple(x))
  # tmp = SizedVector{D,T}(Tuple(x))
  tmp = get_array
  tr(ForwardDiff.jacobian(y->ForwardDiff.gradient(f,y), tmp))
  # tr(ForwardDiff.hessian(f, tmp))
  # get_array(x)
end

function laplf(p)
  laplacian(f,p,0)
end
# makes it very fast but f should be modyfying function wouldn't be very useful
# for us a f is modifying but if for a given function we just evaluate laplacian
# at different points this would be useful

# TO DO: Having ReverseDiff working with laplacian or may be even gradient which
# internally uses ForwardDiff

f(a,x) = x[2]^2*norm(a)^3*sin(a[1]^2*cos(x[1])) # let a be parameter
# let a be a Vector and x be Point, but can accept SVector or Array or variants
vp = [0.1,0.2]
sp = SVector(0.1,0.2)
p = Point(0.1,0.2)
lap_gen(a) = tr(ForwardDiff.hessian(x -> f(a,x), sp))
res1 = ReverseDiff.gradient(lap_gen, vp)
# Conclusion ReverseDiff works with ForwardDiff.laplacian with SVector but
# having Vector in parameters
res2 = ReverseDiff.gradient(lap_gen, sp)
# having ReverseDiff with SVector returns MVector
res3 = ForwardDiff.gradient(lap_gen, vp)
# returns vector for a vector
res4 = ForwardDiff.gradient(lap_gen, sp)
# on the other hand ForwardDiff gradient returns an SVector for an SVector

# Let's get to Point as the input
lap_gridap(a) = laplacian_new(x -> f(a,x), p)
@time res5 = ForwardDiff.gradient(lap_gridap, vp)
@time res6 = ReverseDiff.gradient(lap_gridap, vp)
@time res7 = Flux.gradient(lap_gridap, vp)
y, pb = Zygote.pullback(lap_gridap, vp)
pb(y)
# ERROR: Need an adjoint for constructor SVector{2, Float64}. Gradient is of
# type SparseArrays.SparseVector{Float64, Int64} With SizedVector: Mutating
# arrays is not supported -- called setindex!(::SizedVector{2, Float64,
# Vector{Float64}}, _...)
convert_to_svector(x::Vector{T}) where {T} = SVector{length(x),T}(x)
convert_to_svector(x::SVector{D,T}) where {D,T} = x
# better to use @SVector [0.1,0.2] which is much faster, but doesn't work for
# variable inputs
function testzyg(x)
  tmp = convert_to_svector(x)
  norm(tmp)
end

function testpzyg(x)
  norm(x)
end

res8 = ReverseDiff.gradient(testzyg, [0.1,0.2])
res9 = Zygote.gradient(testzyg, [0.1,0.2])

# Why can we not have function taking in Point have derivative with respect to
# it without any conversion, which some rrule. Why does Gridap not use SVector
# instead of Tuple inside Point

function ChainRulesCore.rrule(::typeof(testzyg), x::Vector{T}) where {T}
  tmp = convert_to_svector(x)
  y, pb = Zygote.pullback(testzyg, tmp)
  return y, pb
end

function ChainRulesCore.rrule(::typeof(testpzyg), x::Point{D,T}) where {D,T}
  # tmp = get_array(x)
  y, testpzyg_pullback = Zygote.pullback(testpzyg, get_array(x))
  return y, testpzyg_pullback
end
# @time y, pb = ChainRulesCore.rrule(testzyg,[0.1,0.4])



h(x) = norm(x)

function ChainRulesCore.rrule(::typeof(h), x::Point)
  tmp = get_array(x) # not required
  y, pullback_h = Zygote.pullback(h, tmp)
  return y, pullback_h
end

# how to override the adjoint in Zygote with the new rrule

Zygote.@adjoint h(x::Point) = ChainRulesCore.rrule(h, x)

Zygote.refresh()
p = Point(0.1,0.2)
zygrad(p)


function pde_loss_test()
  model = CartesianDiscreteModel((0.,1.,0.,1.),(2,2))
  Ω = Triangulation(model)
  Γ = BoundaryTriangulation(model)
  D = num_dims(model)

  # Default Gauss integration
  degree = 10
  ∂Ω = Measure(Ω, degree)
  ∂Γ = Measure(Γ, degree)

  # Monte Carlo Integration but fixed random points in ref cell mapped to all
  # cells. Having different ones on each cell can increase the storage
  # requirements
  # num_rand_points = 100
  # qΩ = Gridap.ReferenceFEs.Quadrature(QUAD, montecarlo, num_rand_points, dist_type = Uniform)
  # qΓ = Gridap.ReferenceFEs.Quadrature(SEGMENT, montecarlo, num_rand_points, dist_type = Uniform)
  # cqΩ = CellQuadrature(Ω, qΩ)
  # cqΓ = CellQuadrature(Γ, qΓ)
  # ∂Ω = Measure(cqΩ)
  # ∂Γ = Measure(cqΓ)

  # Manufactured solutions
  function u_exact(x)
    # sin(cos(5.0*x[1])*x[2]^2)
    x[1]^2 + x[2]^2 + x[1]*x[2]
  end

  function f(x)
    -Δ(u_exact)(x)
  end

  function g(x)
    u_exact(x)
  end

  # FE approximation spaces - trial and test function spaces
  order = 2
  reffe = ReferenceFE(lagrangian,Float64,order) # can also try Float32
  # but remember quadrature is in Float64
  Vₕ = TestFESpace(model,reffe,conformity=:H1,dirichlet_tags="boundary")
  Uₕ = TrialFESpace(Vₕ,g)

  # Weak form and FE problem
  a(u,v) = ∫( ∇(v)⊙∇(u) )*∂Ω
  b(v) = ∫( v*f )*∂Ω
  op = AffineFEOperator(a,b,Uₕ,Vₕ)

  # FE solution
  uₕ = solve(op)
  eₕ = u_exact - uₕ

  # Having one Flux Neural Network (Float64) over the whole domain
  NNmodel = Flux.f64(Chain(Dense(D,10,tanh), Dense(10,10,tanh), Dense(10,1,identity)))
  θ, dsNNmodel = Flux.destructure(NNmodel)
  dsNNfunc_point(θ, x) = dsNNmodel(θ)(get_array(x))[1] # x isa Point
  dsNNfunc(θ,x) = dsNNmodel(θ)(x)[1] # takes in an abstract vector

  function domain_loss(θ, x)
    tmp = u_exact(x) - dsNNfunc(θ, x) # testing with u_exact instead of uₕ
    tmp*tmp
  end

  function bc_loss(θ, x)
    tmp = g(x) - dsNNfunc(θ, x)
    tmp*tmp
  end

  loss(θ) = sqrt( ∑(∫(x->domain_loss(θ,x))*∂Ω + ∫(x->bc_loss(θ,x))*∂Γ) )
  # loss(θ) = sqrt( ∑(∫(x->domain_loss(θ,x))*∂Ω) )
  # both the above losses don't have the laplacian in them

  function pderes_ds(θ,x)
    tmp = f(x) + Δ(t->dsNNfunc(θ,t), x)
    return tmp*tmp
  end

  function bcres_ds(θ,x)
    tmp = dsNNfunc(θ, x) - g(x)
    return tmp*tmp
  end

  strong_res_ds(θ) = sqrt(∑(∫(x->pderes_ds(θ,x))*∂Ω)) # + ∫(x->bcres_ds(θ,x))*∂Γ) )

  @time gradRD1 = ReverseDiff.gradient(loss,θ)
  @time gradFD1 = ForwardDiff.gradient(loss,θ)

  @time gradFD2 = ForwardDiff.gradient(strong_res_ds,θ)
  @time gradRD2 = ReverseDiff.gradient(strong_res_ds,θ)
  # This one fails with a huge incomprehensible error

end

pde_loss_test()

# MWE for Zygote.gradient requiring adjoint for SVector constructor
function laplacian_fd(f::Function, x)
  tr(ForwardDiff.jacobian(y->ForwardDiff.gradient(f,y), x))
end
g(a, x) = x[1]*sin(x[2]*norm(a))
# h(a) = tr(ForwardDiff.hessian(x->g(a,x),SVector(0.1,0.2)))
h(a) = laplacian_fd(x->g(a,x), SVector(0.1,0.2))
zygrad(h,[0.1,0.2,0.3]) # fails
# ERROR: Need an adjoint for constructor SVector{2, Float64}. Gradient is of
# type SparseArrays.SparseVector{Float64, Int64}
# julia> zygrad(h,SizedVector{3}(0.1,0.2,0.3))
# ERROR: Need an adjoint for constructor SVector{2, Float64}. Gradient is of type SparseArrays.SparseVector{Float64, Int64}

# julia> rdgrad(h, [0.1,0.2,0.3])
# 3-element Vector{Float64}:
#  -0.002241503587216438
#  -0.004483007174432876
#  -0.0067245107616493134

# julia> rdgrad(h, SA[0.1,0.2,0.3])
# 3-element MVector{3, Float64} with indices SOneTo(3):
#  -0.002241503587216438
#  -0.004483007174432876
#  -0.0067245107616493134

# just an Array in zygrad is faster than SizedVector but for small vectors
# SVector is very fast without any allocations
# SVector is not recommended for large vectors due to "stress on compiler"
# But!!! :(
# h(a) = tr(ForwardDiff.hessian(x->g(a,x),[0.1,0.2]))
# zygrad(h,[0.1,0.2,0.3])# (nothing,)
# ReverseDiff works for the both the above cases
# but doesn't work for cases with Point

# let's scale the example higher including NNs

NNmodel = Chain(Dense(3,20,tanh), Dense(20,20,tanh), Dense(20,1,identity))
θ, dsNNmodel = Flux.destructure(NNmodel)
dsNNfunc(x,θ) = dsNNmodel(θ)(x)[1]

NNmodel_f64 = Flux.f64(Chain(Dense(3,20,tanh), Dense(20,20,tanh), Dense(20,1,identity)))
θ_f64, dsNNmodel_f64 = Flux.destructure(NNmodel_f64)
dsNNfunc_f64(x,θ) = dsNNmodel_f64(θ)(x)[1]

# try using chunk size in ForwardDiff, can make a lot of difference

testfunc(θ) = tr(ForwardDiff.hessian(t->dsNNfunc(t,θ), [0.1,0.2,0.3]))
testfunc_f64(θ) = tr(ForwardDiff.hessian(t->dsNNfunc_f64(t,θ), [0.1,0.2,0.3]))
# this is somewhat equivalent to what is happening in the integration
# Zygote gives nothing meaning identical to zero
# ReverseDiff fails with incomprehensible errors, is it because of conversion between Float64 and Float64, have to test with Foat64 NNmodel
# ForwardDiff gives right results but we must be aware that

ForwardDiff.gradient(testfun,θ) # is decent in speed
ForwardDiff.gradient(t->testfunc(t), θ) # is ultra slow

# may be it is kind of defining a new function, avoid anonymous functions may
# be, but to have to find a work around for integration, actually in such cases
# having imolicit paramters is very useful, but for this Zygote needs to work
# may be we can try by having just the model, but may not work directly we have
# to wrap it in a function with NN params and this is converted to params and
# used, then we can actually take the derivative with Zygote may be. Good idea!
# we can also have a cache inside for it
# such interface is also asked by Optim but since we were using destructured
# model we could directly use it
# And in general it can also be observed that the gradients and hessians wrt x
# are faster using the native Flux model
# can using a functor to declare the parameters of the function, get rid of the # nothing when differentiation a laplacian with Zygote

#=

julia> f(a) = laplacian_fd(x->g(a,x), get_array(Point(0.1,0.2)))
f (generic function with 1 method)

julia> f([0.1,0.2,0.3])
-0.0010466865222526678

julia> rdgrad(f, [0.1,0.2,0.3])
3-element Vector{Float64}:
 -0.002241503587216438
 -0.004483007174432876
 -0.0067245107616493134

julia> fdgrad(f,[0.1,0.2,0.3])
3-element Vector{Float64}:
 -0.002241503587216438
 -0.004483007174432876
 -0.006724510761649313
 =#

 # ReverseDiff MWE

# NNmodel = Chain(Dense(2,5,tanh), Dense(5,1,identity))
# θ, dsNNmodel = Flux.destructure(NNmodel)
# dsNNfunc(x, p) = dsNNmodel(p)(get_Array(x))[1]
# ΔₓdsNNfunc(x, p) = laplacian(y->dsNNfunc(y,p), x)
# rd∇ₚΔₓdsNNfunc(x, p) = rdgrad(q->ΔₓdsNNfunc(x, q),p)
# fd∇ₚΔₓdsNNfunc(x, p) = fdgrad(q->ΔₓdsNNfunc(x, q),p)

# ∇ₚΔₓdsNNfunc(SA[0.1,0.2], θ)

# Forget about Point as of now and see if RD can work with lapalcian of NN

NNmodel = Chain(Dense(2,5,tanh), Dense(5,1,identity))
θ, dsNNmodel = Flux.destructure(NNmodel)
dsNNfunc(x, p) = dsNNmodel(p)(x)[1] # x is an Abstract Array, SVector preferred
ΔₓdsNNfunc(x, p) = laplacian_fd(y->dsNNfunc(y,p), x)
rd∇ₚΔₓdsNNfunc(x, p) = rdgrad(q->ΔₓdsNNfunc(x, q),p)
fd∇ₚΔₓdsNNfunc(x, p) = fdgrad(q->ΔₓdsNNfunc(x, q),p)

# julia> rd∇ₚΔₓdsNNfunc(SVector(0.1,0.2), θ)
# ERROR: MethodError: no method matching Float32(::ForwardDiff.Dual{ForwardDiff.Tag{var"#177#178"{ReverseDiff.TrackedArray{Float32, Float32, 1, Vector{Float32}, Vector{Float32}}}, ForwardDiff.Dual{ForwardDiff.Tag{var"#15#16"{var"#177#178"{ReverseDiff.TrackedArray{Float32, Float32, 1, Vector{Float32}, Vector{Float32}}}}, Float64}, Float64, 2}}, ForwardDiff.Dual{ForwardDiff.Tag{var"#15#16"{var"#177#178"{ReverseDiff.TrackedArray{Float32, Float32, 1, Vector{Float32}, Vector{Float32}}}}, Float64}, Float64, 2}, 2})

# The error seems to be somewhere inside DiffResults convert to Float32/Float64
# may be good to report it. Even then somehow it seems that the it would return
# a gradient of zero from the debuggers inference of the values at that state

# On the other hand it is better optimize wrt to Chunk size for gradient taken
# using ForwardDiff for laplacian defined using ForwardDiff
