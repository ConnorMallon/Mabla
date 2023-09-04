using Lux
using ForwardDiff
using ReverseDiff
using Random

nn = Lux.Chain(Lux.Dense(1, 10, tanh), Lux.Dense(10, 1))
rng = Random.default_rng()
Random.seed!(rng, 123)

ps, st = Lux.setup(rng, nnmodel)
ca = ComponentArray(ps)

function simple_pinn_loss(ps)
  function field(x)
    y,_ = Lux.apply(nnmodel, x, ps, st)
    y[1]
  end
  ∇field = ForwardDiff.gradient(field, [0.1f0])
  sum(∇field)
end

simple_pinn_loss(ps)
simple_pinn_loss(ca)

ForwardDiff.gradient(simple_pinn_loss,ca)
ReverseDiff.gradient(simple_pinn_loss,ca)

ax = getaxes(ca)

function simple_pinn_loss_vec(θ)
  ps = ComponentArray(θ,ax)
  function field(x)
    y,_ = Lux.apply(nnmodel, x, ps, st)
    y[1]
  end
  ∇field = ForwardDiff.gradient(field, [0.1f0])
  sum(∇field)
end

θ = collect(ca)
simple_pinn_loss_vec(θ)
simple_pinn_loss(ca)

ForwardDiff.gradient(simple_pinn_loss_vec,θ)
ReverseDiff.gradient(simple_pinn_loss_vec,θ)
