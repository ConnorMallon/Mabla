# Minimizing the Galerkin weak residual for the Poisson problem
# and comparing it to the solution of Galerkin FEM
# can try Newton's method as well

using Mabla
using Gridap, ForwardDiff, ReverseDiff, Optim, Flux, FiniteDifferences
using DiffResults, ParameterSchedulers, LinearAlgebra, BenchmarkTools
using Optimisers

# domain = (-1.,1.,-1.,1.)
# partition = (10,10)
domain = (0.,1.,0.,1.)
partition = (30,30)
model = CartesianDiscreteModel(domain,partition)

Ω = Triangulation(model)
Λ = SkeletonTriangulation(model)
Γ = BoundaryTriangulation(model)

dΩ = Measure(Ω,10)
dΛ = Measure(Λ,10)
dΓ = Measure(Γ,10)

n_Γ = get_normal_vector(Γ)
n_Λ = get_normal_vector(Λ)

# f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
# g(x) = sin(π*x[1])*sin(π*x[2])
#=
  β = 150
  r = 0.55
  û(x) = atan(β * (sqrt((x[1] + 0.05)^2 + (x[2] + 0.05)^2) - r))
  q(x) = ∇(û)(x)
  f(x) = -Δ(û)(x)
=#

# steep wave exact solution NIST
# probably better to use a struct and capture
function g(x)
  p₀ = Point(-0.05,-0.05)
  r = sqrt((x[1]-p₀[1])^2 + (x[2]-p₀[2])^2)
  # r₀ = 0.7
  # α = 1000
  α = 150
  r₀ = 0.55
  atan(α*(r - r₀))
end

f(x) = -Δ(g,x,0)
reffe = ReferenceFE(lagrangian,Float64,1)
V = TestFESpace(model,reffe,conformity=:H1,dirichlet_tags="boundary")
U = TrialFESpace(V,g)

l(v) = ∫( v*f )dΩ
a(u,v) = ∫( ∇(v)⋅∇(u) )*dΩ

op = AffineFEOperator(a,l,U,V)

uh = solve(op)
err_cg = sum(∫((uh - g)*(uh - g))*dΩ)

res(u,v) = a(u,v) - l(v)
ener(u) = 0.5*a(u,u) - l(u)

dv = get_fe_basis(V)
weak_res(u) = a(u,dv) - l(dv)

weakresop = WeakResidualOperator(res,U,V) # careful about using Test space twice
θ = rand(num_free_dofs(U))
weakresop(θ)
function j(θ)
  r = weakresop(θ)
  r ⋅ r
  # norm(r,1)
end
j(θ)

nn = f64(Flux.Chain(Flux.Dense(2,5,tanh),Flux.Dense(5,5,tanh),Flux.Dense(5,5,tanh), Flux.Dense(5,1)))

θ_nn,dsnn = Optimisers.destructure(nn)

function simple_interpolate(object, fs::Gridap.FESpaces.SingleFieldFESpace)
  cell_vals = Gridap.FESpaces._cell_vals(fs,object)
  CellField(fs,cell_vals)
end

# need to check correctness with FiniteDifferences and original interpolate
function j_nn(θ)
  nn = dsnn(θ)
  nnfunc(x) = sum(nn(get_array(x)))
  nn_h = simple_interpolate(nnfunc,U) # nodal interpolation of nn
  r = weak_res(nn_h)
  res_vec = Vector{eltype(θ)}(undef,num_free_dofs(V))
  Gridap.FESpaces.assemble_vector!(r,res_vec,U)
  res_vec ⋅ res_vec
end
j_nn(θ_nn)
j_nn(-1*θ_nn)

ForwardDiff.gradient(j,θ)
ReverseDiff.gradient(j,θ)
# ForwardDiff.hessian(j,θ)
# ReverseDiff.hessian(j,θ)

ForwardDiff.gradient(j_nn,θ_nn)
ReverseDiff.gradient(j_nn,θ_nn)

# ForwardDiff over ReverseDiff might not work correctly
# but would work correctly the other way around

θ_min = deepcopy(θ)

function resmin!(j,θ)
  grad_result = DiffResults.GradientResult(θ)
  num_epochs = 0 # 300
  opt = ParameterSchedulers.Scheduler(Step(λ = 0.2, γ = 0.5, step_sizes = [150,150]), Flux.ADAM())

  j_tape = ReverseDiff.GradientTape(j, θ)
  compiled_j_tape = ReverseDiff.compile(j_tape)

  history = zeros(Float64, num_epochs + 1)

  for i in 1:num_epochs
    ReverseDiff.gradient!(grad_result, compiled_j_tape, θ)
    history[i] = DiffResults.value(grad_result)
    println("loss at epoch (", i-1, "): ", history[i])
    Flux.Optimise.update!(opt, θ, DiffResults.gradient(grad_result))
  end
  history[num_epochs+1] = j(θ)
  println("loss at epoch (", num_epochs, "): ", history[num_epochs+1])

  # LBFGS iterations

  function g!(G,θ)
    ReverseDiff.gradient!(G, compiled_j_tape, θ)
  end

  res = Optim.optimize(j, g!, θ, LBFGS(m=100), Optim.Options(iterations = 5000, show_trace = true, store_trace = true))

  θ .= Optim.minimizer(res) # or else final minimiser θ is not updated

  history= [history..., [iteration.value for iteration in Optim.trace(res)]...]
  return θ, history
end

# optim_res, history = weakresmin!(j,θ_min)

resmin!(j,θ_min)
uh_min = FEFunction(U,θ_min)
err_min = sum(∫((uh_min - g)*(uh_min - g))*dΩ)

println(err_cg < err_min) # they are very close and min does very well here
# in both sin case and steep case

# the minimization process with CG weak res significantly faster and of the
# same magnitude as FE solution, compared to the DG weak res
# Newton can possibly make it even faster
# this is convex in nature and DG as well although convex? the optimization is
# much more complex
# this is along the lines of Galerkin Least Squares
# quadrature not required for the residual itself

# when the NN is used to produce the dof values of FEFunction, it is figuring
# out constraining the dofs in some manner such that solution is more accurate
# this is could be in reducing oscillations, some sort of stabilization,
# interesting the solution is in the same space, best approximation of exact
# solution using weakres - magic
# interestingly direct minimization of dofs, doesn't reach a better solution
# than the FEM - no constraint among the dofs - so direct minimization is
# preferring solution with oscillation? perhaps we should try the convection
# -diffusion equation
# this NN which is projected on FEM can be possibly have transferable
# properties as it constraints the dofs in some way

# but finally what is taken as the solution? the FE solution or NN which
# generates the dofs? if we had the exact solution, the nodal interpolation
# is one way to go, or a norm based minimization can also be considered
# so NN would be the final solution if we we think it is trying to figure
# out the generator of dofs or the would it be the projected NN FE solution
# where NN is acting as a constrainer for the dofs of FE space
# this is a complex non-linear constraint on dofs so the mention is non-linear
# in a sense although the approximation space is itself is linear
# Training and initialization bring in some uncertainity, the learning rate
# brings in some stochasticity and hard to analyze

# in this case the minimizer of the weak residual is the FE solution
# is not the best solution due to oscillation etc like usually the case
# in strong convection regimes of convection diffusion problems
# but using the same weak residual minimization framework NN is able to
# constraint to a better solution
# also compare the energy and the a-norm, minimizers of these is the FE solution

# what is the best solution in a FE space? Nodal interpolated exact solution
# or solution projected onto FE space in some norm like L2? which norm?
# or which satisfies the PDE the best but again in which norm or in which way?
# what are the properties a solution should satisfy mathematical and physical
# of course the global minimizer for continuous problem inf sup kind of for
# weak res would be the best solution

# In my case, since its non-conforming the training loss landscape is more
# complicated, but the balance comes from using small neural networks cell wise
# but without parallelization the training times are definitely higher than
# single PINNs majorly due to higher AD time
# Non-conforming piecewise NN-enriched discontinuous and hybridised approximation of PDEs

# is there a general meaning for Hybridised methods or it is specific to HDG kind of method?
# Yes, there is a generic meaning for hybridised formulations
# At the continuous level

# Given a problem L(u) = 0 + bc's in a domain Omega, and a partition into
# Omega_i, the hybrid problem solves the original problem at each subdomain
# Omega_i + a Lagrange multiplier (the dual unknown) to glue together the
# subdomains that is interesting, now I understand that it fits well in
# piecewise nn approach.

# Hybridised formulations, like HDG, are conforming (even if they use global
# disc spaces for the local unknowns), because in the hybridised formulation,
# these unknowns are local to the subdomain, not a global meaning DG is
# non-conforming because we try to approximate a function that is e.g. in H1
# using a discontinuous function

# Note the difference, in hybrisided form of the PDE, the unknowns are u_1, u_2,
# ..., u_N, in the primal form your unknown is u

# So, being precise, I wouldn't say that hybridised formulations using
# discontinuous approximations

#  they are based on discrete spaces which are conforming to the spaces of the
#  continuous problem introduced (Cockburn uniform hybridization)

# Nonconforming and hybridised piecewise Discontinuous Neural Network
# approximation of PDEs

# You have a domain Omega and a partition into subdomains Omega_1, ..., Omega_N
# u_1, ..., u_N are the solutions in these subdomains
# They are defined in H^1(Omega_i), local to each subdomain
# They are glued together via a Lagrange multiplier


#=
  Random.seed!(6) # 6, 123456789
  neuron, activation = 5, tanh
  θ0, unn = destructure(Chain(
  Dense(glo_weights(2, neuron), zeros(neuron), activation),
  Dense(glo_weights(neuron, neuron), zeros(neuron), activation),
  Dense(glo_weights(neuron, neuron), zeros(neuron), activation),
  Dense(glo_weights(neuron, 1), zeros(1))
))
=#

# let's try the difficult slope problem
# choosing a nn deep enough but lower parameters restrict the expressivity
# of the nn and hence when fed to FE dofs can cause a regularizing effect
# trying to choose the simplet possible function

θ_min = deepcopy(θ_nn)
resmin!(j_nn,θ_min)
nn_min = dsnn(θ_min)
nnfunc_min(x) = sum(nn_min(get_array(x)))

uh_nn_test = simple_interpolate(nnfunc_min,U)
uh_nn_min = interpolate(nnfunc_min,U)
err_min = sum(∫((uh_nn_min - g)*(uh_nn_min - g))*dΩ)
err = sum(∫((uh_nn_min - uh_nn_test)*(uh_nn_min - uh_nn_test))*dΩ)
# the above is fishy! will fix later...
# have to pass AD to gather and use FEFunction, but how does it then work
# in the Gridap AD when the CellField is used in the case of CG

writevtk(Ω,"results",nsubcells=10,cellfields=["uh"=>uh,"uh_nn_min"=>uh_nn_min,"g"=>g,"f"=>f]) 

# convergence of direct CG is faster than direct DG minimizations
# but direct CG minimization is slower than direct CG solver
