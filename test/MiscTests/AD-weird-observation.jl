using ForwardDiff
using ReverseDiff
using Zygote
using Optim
using LinearAlgebra
using Flux
using Plots
using Random

rng = Random.default_rng()
Random.seed!(rng, 121)
T = Float32

(T == Float64) ? F = f64 : F = f32
nn = F(Flux.Chain(Flux.Dense(1,10,tanh),Flux.Dense(10,1)))
θ,dsnn = Flux.destructure(nn)
N = length(θ)

xdata = collect(T,transpose(0.0f0:0.001f0:1.0f0))
xdatafine = collect(T,transpose(0.0f0:0.0005f0:1.0f0))

u(x) = sin(5*π*x[1])

function fa(x)
  nn = dsnn(x[1:N])
  err = nn(xdata) .- u.(xdata)
  norm(err)
end

function fb(x)
  nn = dsnn(x[N+1:end])
  err = nn(xdata) .- u.(xdata)
  norm(err)
end

function gradfa!(G,x)
  # ReverseDiff.gradient!(G,fa,x)
  G .= Zygote.gradient(fa, x)[1]
end

function gradfb!(G,x)
  # ReverseDiff.gradient!(G,fb,x)
  G .= Zygote.gradient(fb, x)[1]
end

x = repeat(θ,2) # [θ...,θ...]

res_a = optimize(fa,gradfa!,x,LBFGS(),Optim.Options(show_trace=true,iterations=500, store_trace=true))

res_b = optimize(fb,gradfb!,x,LBFGS(),Optim.Options(show_trace=true,iterations=500, store_trace=true))

# also test with a non Quasi-Newton Optimizer like Adam
# x_a = deepcopy(x)
# opt = Flux.Adam(0.0001)
# G_a = similar(x_a)
# for i in 1:10000
#   gradfa!(G_a,x_a)
#   Flux.Optimise.update!(opt,x_a,G_a)
# end

# x_b = deepcopy(x)
# opt = Flux.Adam(0.0001)
# G_b = similar(x_b)
# for i in 1:10000
#   gradfb!(G_b,x_b)
#   Flux.Optimise.update!(opt,x_b,G_b)
# end

x_a = res_a.minimizer[1:N]
res_a.minimizer[N+1:end] == θ
x_b = res_b.minimizer[N+1:end]
res_b.minimizer[1:N] == θ

# x_a[N+1:end] == θ
# x_a = x_a[1:N]
# x_b[1:N] == θ
# x_b = x_b[N+1:end]

nn_a = dsnn(x_a)
nn_b = dsnn(x_b)

plot(xdatafine',u.(xdatafine)',label="u", linecolor="blue");
plot!(xdatafine',nn_a(xdatafine)',label="a", linecolor="orange")
plot!(xdatafine',nn_b(xdatafine)',label="b", linecolor="green")

# nn_a_init = dsnn(res_a.initial_x[1:N])
# nn_b_init = dsnn(res_b.initial_x[N+1:end])
# plot(xdatafine',nn_a_init(xdatafine)',label="a", linecolor="orange");
# plot!(xdatafine',nn_b_init(xdatafine)',label="b", linecolor="green")

# this is possibly because of the choice of perturbation followed in AD packages

# in a given layer it is unnecessary to have same initialization of several
# neural weights as they will start behaving similarly, as the architecture
# is equal likely for all neurons
# x = 0.1*ones(Float32,2*N) works well for jump as effectively there is only
# one neural used

# function u(x)
#   if x[1] ≥  0.5
#     return one(eltype(x))
#   else
#     return zero(eltype(x))
#   end
# end
# preliminary observation is that lower the width easy to capture jumps
# this is similar to polynomials, some experiments show using L1 loss and
# along with L1 regularization can help

# Zygote is very fast actually, when spatial derivatives are not involved
# Have to try out Enzyme
# There is a lot of difference between Zygote and ReverseDiff results
