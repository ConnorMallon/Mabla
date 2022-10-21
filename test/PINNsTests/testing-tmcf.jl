using Gridap, Flux, Optimisers, ForwardDiff, ReverseDiff, FillArrays
using FiniteDifferences, LinearAlgebra

# setting up the DiscreteModel of the domain and the quadratures
domain = (0.,1.,0.,1.)
partition = (3,3)
model = CartesianDiscreteModel(domain,partition)

Ω = Triangulation(model)
Λ = SkeletonTriangulation(model)
Γ = BoundaryTriangulation(model)

dΩ = Measure(Ω,30)
dΛ = Measure(Λ,30)
dΓ = Measure(Γ,30)

# neural network to construct reference NN elements and NNParamMaps
# refnn = f64(Flux.Chain(Flux.Dense(2,3,tanh),Flux.Dense(3,3,tanh),Flux.Dense(3,1)))
refnn = f64(Flux.Chain(Flux.Dense(2,5,tanh),Flux.Dense(5,1)))
refnnfunc(x) = sum(refnn(get_array(x)))

nnparammap = FluxNNParamMap(refnn)
cell_refnne = ReferenceNNE(model,nnparammap)
N = NNSpace(model,cell_refnne)

nfree = num_free_dofs(N)
uhcf = CellWiseNNFunction(N,rand(nfree))
uh = Gridap.FESpaces.FEFunction(N,rand(nfree))

θ,_ = Optimisers.destructure(refnn)
repeatθ = repeat(θ,9)
uh = CellWiseNNFunction(N,repeatθ)

sum(∫(uh)*dΩ)
sum(∫(refnnfunc)*dΩ)
# it is interesting that the above two are not equal
# is it the case also for Float64 NN? let's check
# still not the same
# the above should match as the integral is over (0,1,0,1) domain and the
# partition is uniform
# with higher quadrature degree (30) the values are same now, so this is some
# quadrature error, with degree 5 there was 5th decimal place error

# test(x) = 1.0
# a = CellField(1.0,dΩ.quad.trian,dΩ.quad.data_domain_style)
# b = CellField(test,dΩ.quad.trian,dΩ.quad.data_domain_style)

# sum(∫(a)*dΩ) == sum(∫(b)*dΩ)
# sum(∫(a)*dΩ) ≈ sum(∫(b)*dΩ)

# a has domain_style as reference domain
# b - when it is function to CellField, the domain style is chosen as physical
# in the case of CellField in ReferenceDomain all calculations happen in
# reference domain and finally transformed to physical so it would be more
# accurate

# how can you ensure C0-continuity in the cell-wise NN variant?
# because I am using the same NN in each cell - this not sure, look at the
# edge values they wouldn't be the same
# and the function wouldn't be the same as well with such above definition
# but the integral should be for a uniform partition over (0,1,0,1) that I am sure

# to enforce continuity we need to have overlapping support for NNs
# basically in the above you are integrating the same function 9 times and
# and ading it up 9 times
# writevtk(Ω,"results",cellfields=["uh"=>uh,"f"=>refnnfunc])
# the function defined cell wise is discontinuous
# but the integral should be the same
# now I understand that in the first case there is more quadrature
# in the second case there is less quadrature and multiplied 9 times
# hence the difference
# the first one would be more accurate in contrary to what I said before
# also check CellState

n_Γ = get_normal_vector(Γ)
n_Λ = get_normal_vector(Λ)

a_Ω(u,v) = ∫( ∇(v)⊙∇(u) )dΩ

f(x) = 2*π*π*sin(π*x[1])*sin(π*x[2])
g(x) = sin(π*x[1])*sin(π*x[2])
l_Ω(v) = ∫( v*f )dΩ

order =  5 # have to test this one
L = 1.0
n = 3
h = L / n
γ = 10*order*(order+1)
a_Γ(u,v) = ∫( - v*(∇(u)⋅n_Γ) - (∇(v)⋅n_Γ)*u + (γ/h)*v*u )dΓ
l_Γ(v)   = ∫(                - (∇(v)⋅n_Γ)*g + (γ/h)*v*g )dΓ

a_Λ(u,v) = ∫( - jump(v*n_Λ)⊙Gridap.mean(∇(u))
              - Gridap.mean(∇(v))⊙jump(u*n_Λ)
              + (γ/h)*jump(v*n_Λ)⊙jump(u*n_Λ) )dΛ

a_dg(u,v) = a_Ω(u,v) + a_Γ(u,v) + a_Λ(u,v)
l(v) = l_Ω(v) + l_Γ(v)

reffe = ReferenceFE(lagrangian,Float64,2)
V = TestFESpace(model,reffe,conformity=:L2)

U = V
op = AffineFEOperator(a_dg, l, U, V)
uh_dg = solve(op)

sum(∫(uh_dg - g)*dΩ)

sum(a_dg(uh,uh)) # we can verify it by intepolating on high-order FESpace

# choice of integration based on interpolate can be done
# th = FEFunction(V,rand(num_free_dofs(V)))
# uh_fe = interpolate(uh,V)
# # for projection onto higher-order FESpace, we can see the errors are very high
# # could be the oscillations in the approximation
# sum(∫((uh_fe -uh)*(uh_fe-uh))*dΩ) # good with order = 5

# sum(a_dg(uh_fe,uh_fe)) # good accuracy, so uh seems to work
# uh_fe_ew = interpolate_everywhere(uh,V)
# sum(∫((uh_fe_ew - uh)*(uh_fe_ew - uh))*dΩ)
# in case of DG both interpolate and interpolate everywhere would be the same
# as Dirichlet conditions are not present in FESpace and enforced weakly

ener(uh) = 0.5*a_dg(uh,uh) - l(uh)
ener_val(uh) = sum(ener(uh))

function ener_opt(θ)
  # uh = CellWiseNNFunction(N,θ)
  uh = Gridap.FESpaces.FEFunction(N,θ)
  ener_val(uh)
end

# function ener_opt(θ)
#   uh = CellWiseNNFunction(N,θ)
#   ener(uh)
# end
# Base.zero(::Gridap.CellData.DomainContribution) = Gridap.CellData.DomainContribution()

@time gradforwd = ForwardDiff.gradient(ener_opt,repeatθ)
@time gradfinid = grad(central_fdm(5,1),ener_opt,repeatθ)[1]
norm(gradforwd - gradfinid)
@time gradreved = ReverseDiff.gradient(ener_opt,repeatθ)
norm(gradreved - gradforwd)

# for a fixed quadrature most efficient form of ReverseDiff would do well
# and is allocation free as well, returns both value and gradient

# first try Gridap AD works or not
# then do function approximation

# have to decide on the SingleFieldCellWiseNNFunction
# the problem is SingleFieldFEFunction is a concrete type
# or we should just use the SingleFieldFEFunction itself
# the type parametrization tells it is from TrainableModelCellField

# doing all computations in Float32 should be made possible for
# speed, it is well known that PINNs with the usual training procedure
# can't go below 1e-5, so Float32 would be enough precision
# currently we can run all in Float64!

# Gridap.gradient(ener,th)


# let's try function approximation

function L2errorDC(uh)
  tmp = uh - f
  ∫(tmp*tmp)*dΩ
end

function L2error(uh)
  tmp = uh - f
  sum(∫(tmp*tmp)*dΩ)
end

function loss(θ)
  # uh = CellWiseNNFunction(N,θ)
  uh = FEFunction(N,θ)
  L2error(uh)
end

refnn = f64(Flux.Chain(Flux.Dense(2,5,tanh),Flux.Dense(5,1)))
θ,_ = Optimisers.destructure(refnn)
repeatθ = repeat(θ,num_cells(model))
uhcf = CellWiseNNFunction(N,repeatθ)
uh = FEFunction(N,repeatθ)

writevtk(Ω,"results",nsubcells=10,cellfields=["uhcf"=>uhcf,"uh"=>uh])

# the test for Gridap AD working

gu = Gridap.gradient(L2errorDC,uh_dg)
Gridap.assemble_vector(gu,V)

gg = Gridap.gradient(L2errorDC,uh)
test = Gridap.assemble_vector(gg,N)
gradforwd = ForwardDiff.gradient(loss,repeatθ)
norm(test - gradforwd)
# awesome works! compare the the timings wrt to the best global ReverseDiff
# TODO assemble the hessian into a matrix to be passed to Optim
# can do by assemble_matrix(h,V,V), h is the hessian

hdc = Gridap.hessian(L2errorDC,uh)
h = assemble_matrix(hdc,N,N)

hfd = ForwardDiff.hessian(loss,repeatθ)
maximum(h-hfd) # works

ener(uh)
energrad = assemble_vector(Gridap.gradient(ener,uh),N)
gradfdener = ForwardDiff.gradient(ener_opt,repeatθ)
norm(energrad - gradfdener)

function func_approx(θ)
  grad_result = DiffResults.GradientResult(θ)
  num_epochs = 1000
  # opt = Flux.Optimise.ADAM(0.003) # doesn't work with Optimise.ADAM
  opt = ParameterSchedulers.Scheduler(Step(λ = 0.2, γ = 0.5, step_sizes = [200,500,300]), Flux.ADAM())

  history_loss = zeros(Float64, num_epochs + 1)
  cfg = ForwardDiff.GradientConfig(loss,θ,ForwardDiff.Chunk{63}())

  for i in 1:num_epochs
    grad_result = ForwardDiff.gradient!(grad_result, loss, θ, cfg)
    history_loss[i] = DiffResults.value(grad_result)
    println("loss at epoch (", i-1, "): ", history_loss[i])
    Flux.Optimise.update!(opt, θ, DiffResults.gradient(grad_result))
  end
  history_loss[num_epochs+1] = loss(θ)
  println("loss at epoch (", num_epochs, "): ", history_loss[num_epochs+1])

  return θ, history_loss
end

θ_opt, history = func_approx(repeatθ)
uh_opt = CellWiseNNFunction(N,θ_opt)
error = uh_opt - f

writevtk(Ω,"results",nsubcells=10,cellfields=["uh"=>uh_opt,"f"=>f, "error"=>error])

# compare this with Single NN over whole domain
# can do much better which parameter scheduling and also ReverseDiff
# clubbing with LBFGS would also be good
# keep test and train error for comparison
# test in the case of 1D for a square wave sort of function with tanh
# because in the case of smooth functions FE interpolation works very well

interf = interpolate(f,V)
sum(∫(interf-f)*dΩ)

# optimizing DG energy

θ,_ = Optimisers.destructure(refnn)
repeatθ = repeat(θ,num_cells(model))
uh = CellWiseNNFunction(N,repeatθ)

function ritz(θ)
  grad_result = DiffResults.GradientResult(θ)
  num_epochs = 1500
  # opt = Flux.Optimise.ADAM(0.003) # doesn't work with Optimise.ADAM
  opt = ParameterSchedulers.Scheduler(Step(λ = 0.1, γ = 0.8, step_sizes = [250,250,250,250,250,250]), Flux.ADAM())

  cfg = ForwardDiff.GradientConfig(ener_opt,θ,ForwardDiff.Chunk{21}())

  history_ener = zeros(Float64, num_epochs + 1)

  for i in 1:num_epochs
    grad_result = ForwardDiff.gradient!(grad_result, ener_opt, θ, cfg)
    history_ener[i] = DiffResults.value(grad_result)
    println("loss at epoch (", i-1, "): ", history_ener[i])
    Flux.Optimise.update!(opt, θ, DiffResults.gradient(grad_result))
  end
  history_ener[num_epochs+1] = ener_opt(θ)
  println("loss at epoch (", num_epochs, "): ", history_ener[num_epochs+1])

  return θ, history_ener
end

θ_opt, history = ritz(repeatθ)
uh_opt = CellWiseNNFunction(N,θ_opt)
error = uh_opt - g

writevtk(Ω,"results",nsubcells=10,cellfields=["uh"=>uh_opt,"g"=>g, "error"=>error])

ener_val_exact = ener_val(uh_dg)

# using the fastest and zero memory ReverseDiff

θ,_ = Optimisers.destructure(refnn)
repeatθ = repeat(θ,num_cells(model))
uh = CellWiseNNFunction(N,repeatθ)

function ritz_rd(θ)
  grad_result = DiffResults.GradientResult(θ)
  num_epochs = 500
  opt = ParameterSchedulers.Scheduler(Step(λ = 0.2, γ = 0.5, step_sizes = [100,400]), Flux.ADAM())

  f_tape = ReverseDiff.GradientTape(ener_opt, θ)
  compiled_f_tape = ReverseDiff.compile(f_tape)

  history_ener = zeros(Float64, num_epochs + 1)

  for i in 1:num_epochs
    ReverseDiff.gradient!(grad_result, compiled_f_tape, θ)
    history_ener[i] = DiffResults.value(grad_result)
    println("loss at epoch (", i-1, "): ", history_ener[i])
    Flux.Optimise.update!(opt, θ, DiffResults.gradient(grad_result))
  end
  history_ener[num_epochs+1] = ener_opt(θ)
  println("loss at epoch (", num_epochs, "): ", history_ener[num_epochs+1])

  # LBFGS iterations

  # G = similar(θ)
  function g!(G,θ)
    ReverseDiff.gradient!(G, compiled_f_tape, θ)
  end

  res = Optim.optimize(ener_opt, g!, θ, LBFGS(), Optim.Options(iterations = 1000, show_trace = true, store_trace = true))

  history_ener = [history_ener..., [iteration.value for iteration in Optim.trace(res)]...]
  return θ, history_ener
end

@time θ_opt, history = ritz_rd(repeatθ)
uh_opt = CellWiseNNFunction(N,θ_opt)
error = uh_opt - g

writevtk(Ω,"results",nsubcells=10,cellfields=["uh"=>uh_opt,"g"=>g, "error"=>error])

# better to have LBFGS from Optim in combination with ADAM and repeating
# seems to be better to optimise each NN separately

# try 1D to case to visualize the performance on square wave
# write the LinearCombinationParallel NN Flux
