#=
- Some numerical experiments which show the advantage of using NNs
  in approximating functions
- Majorly focusing on tanh, but also mention about ReLU
- The power of NNs in adapting especially in situations where there is
  non-smoothness or discontinuity
- possibility of over-fitting when NN is richer than data and requirement
  of high quadrature or adaptive quadrature
- The effect of initialization, initialization matters, need of robust
  initialization strategies
- proper optimization strategies, mention of ADAM + LBFGS
- Explore plotting with Gridap Makie interface
- the target if where FE family of methods struggle and require severe
  adaptivty
- not exactly interpolation as function is not strictly satisfied there
=#

using Mabla, Gridap, ForwardDiff, ReverseDiff
using Flux, Optim, BenchmarkTools, ParameterSchedulers, DiffResults
using Plots

domain = (-1.,1.)
partition = (3,)
model = CartesianDiscreteModel(domain,partition)

Ω = Triangulation(model)
Λ = SkeletonTriangulation(model)
Γ = BoundaryTriangulation(model)

dΩ = Measure(Ω,100)
dΛ = Measure(Λ,100)
dΓ = Measure(Γ,100)

# Monte Carlo quadrature

n = 100
q = Gridap.ReferenceFEs.Quadrature(SEGMENT, montecarlo, n)
cq = CellQuadrature(Ω, q)
dΩ = Measure(cq)

# some tests on understanding optimization of hidden terms
# can add an internal bias later
# better to declare CellField so that this is not done again and again

# this is not the perfect problem actually

function learn_cheat(θ,x)
  θ[3]*cos(θ[1]*x[1]) + θ[4]*sin(θ[2]*x[1])
end

function exact(x)
  8.5*cos(0.8*x[1]) + 0.1*sin(-6.27*x[1])
end

function loss(θ)
  function sqerr(x)
    tmp = learn_cheat(θ,x) - exact(x)
    tmp*tmp
  end
  sum(∫(sqerr)*dΩ)
end
# in this case we can directly use ForwardDiff from Optim

θ_init = Flux.glorot_uniform(4) # even this doen't result in better solution
# θ_init = rand(4) # results in a gap in convergence even if iters > 1000
# and even the function is not approximated well, could be a local
# minima as sin and cos are related
θ_init = [0.2,-7.2,8.0,0.3] # cheat initialization close to exact
# converges to the exact function with 20 iters

θ_init = rand(2)
push!(θ_init,zeros(2)...)

θ = deepcopy(θ_init)

function ∇loss!(G,θ)
  ForwardDiff.gradient!(G,loss,θ)
end

function optimize!(θ,loss,∇loss!,max_iter_LBFGS, iter_ADAM, ADAM_start=0.2)
  # ADAM iterations
  num_epochs = iter_ADAM # = 30
  opt = ParameterSchedulers.Scheduler(Step(λ = ADAM_start, γ = 0.5, step_sizes = [10,10,10]), Flux.ADAM())

  grad_result = DiffResults.GradientResult(θ)
  grad = similar(θ)
  history_loss = zeros(Float64, num_epochs)

  for i in 1:num_epochs
    ∇loss!(grad_result,θ)
    grad = DiffResults.gradient(grad_result) # just reference no allocations
    history_loss[i] = DiffResults.value(grad_result)
    println("loss at epoch (", i-1, "): ", history_loss[i])
    Flux.Optimise.update!(opt, θ, grad)
  end

  if max_iter_LBFGS == 0
    push!(history_loss, loss(θ))
    println("loss at epoch (", num_epochs, "): ", history_loss[num_epochs+1])
    return θ, history_loss
  end

  # LBFGS iterations, check also Newton()
  res = Optim.optimize(loss, θ, LBFGS(), autodiff = :forward, Optim.Options(iterations = max_iter_LBFGS, show_trace = true, store_trace = true))

  θ .= Optim.minimizer(res)

  history_loss = [history_loss..., [iteration.value for iteration in Optim.trace(res)]...]
  return res,history_loss
end

res, history = optimize!(θ,loss,∇loss!,10000,30,0.01)

# ADAM along with a good start is crucial to escape local minima
# LBFGS also does well, but Newton struggles without ADAM or RADAM
# the above is with good initialization, with random none works well
# may be we would have to bring in stochasticity
# LBFGS cannot give a better outcome after running Newton which gets stuck in
# local minima or this could also be a Saddle point when Newton can get stuck
# ADAHessian could be useful
approx(x) = learn_cheat(θ,x)

x_grid = -1.0:0.001:1.0
plot(x_grid, exact.(x_grid));
plot!(x_grid, approx.(x_grid))

# Alternative optimization approach

#=
- In particular we are dealing with functions which have internal parameters
  used in generating functions which are used for linear combination by the
  final linear combination parameters
- the idea is to realize that the final linear combination parameters are
  a function of the internal parameters and the loss, i.e. in a sense it means
  optimizing the final layer until convergence for every internal parameter
  is the idea, exploring the full potential of basis functions obtained
- this could be expensive in a complex loss like the weak form loss especially
  for the cell-wise NN approximation, so this can be shifted to once the
  normal optimization reaches flat region
- can stochasticity help ADAM here?
- loss function would be integrated on a part of domain like few cells
- for that we need to use the TriangulationView, but there seems to be no
  MeasureView, a new measure has to be created. But we can only retrieve
  values from the DomainContribution for our cell
=#

θ = deepcopy(θ_init)

θ = rand(2)
push!(θ,zeros(2)...)

function learn_cheat(c,ϕ,x)
  c[1]*cos(ϕ[1]*x[1]) + c[2]*sin(ϕ[2]*x[1])
end

function lc_opt!(c,ϕ,max_internal_iter_LBFGS)
  lc_learn_cheat(a,x) = learn_cheat(a,ϕ,x) # fixes ϕ
  function loss_lc(a)
    function sqerr(x)
      tmp = lc_learn_cheat(a,x) - exact(x)
      tmp*tmp
    end
    sum(∫(sqerr)*dΩ)
  end
  # LBFGS iterations
  res = Optim.optimize(loss_lc, c, LBFGS(), autodiff = :forward, Optim.Options(iterations = max_internal_iter_LBFGS, show_trace = false, store_trace = false))

  c .= Optim.minimizer(res)
end

# the lc parameters can be optimized at some regular intervals
# and all the parameters can be trained together normally
# especially at the start, it might be beneficial to optimize the
# lc parameters, have to perform tests
# ADAM can be added later if required and also cell-wise stochasticity

function alt_optimize!(θ, num_internal_par, num_lc_par, loss,max_internal_iter_LBFGS,max_iter_LBFGS, iter_ADAM=0, ADAM_start=0.2)

  l = length(θ)
  Gridap.Helpers.@check l == num_internal_par + num_lc_par

  c = zeros(num_lc_par) # view(θ,num_internal_par+1:l)
  ϕ = zeros(num_internal_par) # view(θ,1:num_internal_par)

  # c .= view(θ,num_internal_par+1:l)
  # ϕ .= view(θ,1:num_internal_par)
  # # println(c)
  # lc_opt!(c,ϕ,max_internal_iter_LBFGS)
  # # println(c)
  # # println(θ)
  # view(θ,num_internal_par+1:l) .= c
  # println(θ)

  # ADAM iterations
  num_epochs = iter_ADAM # = 30
  # make scheduling more automatic
  opt = ParameterSchedulers.Scheduler(Step(λ = ADAM_start, γ = 0.5, step_sizes = [10,10,10]), Flux.ADAM())

  grad_result = DiffResults.GradientResult(θ)
  grad = similar(θ)
  history_loss = zeros(Float64, num_epochs)

  for i in 1:num_epochs
    c .= view(θ,num_internal_par+1:l)
    ϕ .= view(θ,1:num_internal_par)
    lc_opt!(c,ϕ,max_internal_iter_LBFGS)
    view(θ,num_internal_par+1:l) .= c

    ∇loss!(grad_result,θ)
    grad = DiffResults.gradient(grad_result) # just reference no allocations
    history_loss[i] = DiffResults.value(grad_result)
    println("loss at epoch (", i-1, "): ", history_loss[i])
    Flux.Optimise.update!(opt, θ, grad)
  end

  # we want to have an optimization that is robust to initialization
  # history_loss = Float64[]
  sizehint!(history_loss,num_epochs+max_iter_LBFGS+1)

  push!(history_loss,loss(θ))
  println(history_loss[end])

  for i in 1:max_iter_LBFGS
    c .= view(θ,num_internal_par+1:l)
    ϕ .= view(θ,1:num_internal_par)
    lc_opt!(c,ϕ,max_internal_iter_LBFGS)
    view(θ,num_internal_par+1:l) .= c

    res = Optim.optimize(loss, θ, LBFGS(), autodiff = :forward, Optim.Options(iterations = 1, show_trace = false, store_trace = true))

    θ .= Optim.minimizer(res)
    push!(history_loss,[iteration.value for iteration in Optim.trace(res)]...)
    println(history_loss[end])
  end

  c .= view(θ,num_internal_par+1:l)
  ϕ .= view(θ,1:num_internal_par)
  lc_opt!(c,ϕ,max_internal_iter_LBFGS)
  view(θ,num_internal_par+1:l) .= c

  return θ, history_loss
end

θ,history = alt_optimize!(θ,2,2,loss,1000,1000)
approx(x) = learn_cheat(θ,x)

x_grid = -1.0:0.001:1.0
plot(x_grid, exact.(x_grid));
plot!(x_grid, approx.(x_grid))

# in general periodic activation functions can have very chaotic learning
# the gradient might point to other periodic point for internal params
# this can affect the connected coefficients 
