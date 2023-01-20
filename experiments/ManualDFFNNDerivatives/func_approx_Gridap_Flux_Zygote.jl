# the goal is to see if we can use Zygote with Gridap + Flux
# without having to destructure the Flux NN

using Gridap
using Flux
using Zygote

domain = (0.,1.)
partition = (1,)

model = CartesianDiscreteModel(domain,partition)
Ω = Triangulation(model)
dΩ = Measure(Ω,10)

Γ = BoundaryTriangulation(model)
dΓ = Measure(Γ,10)

nn = f64(Chain(Dense(1,3,tanh),Dense(3,1)))
nnfunc(x) = sum(nn(get_array(x)))
f(x) = sin(π*x[1])

function loss()
  res(x) = f(x) - nnfunc(x)
  function sqres(x)
    tmp = res(x)
    tmp*tmp
  end
  sum(∫(sqres)*dΩ)
end

par = Flux.params(nn)
Zygote.gradient(()-> loss(), par)

# can use Zygote.withgradient to get both value and grad

function simple(a)
  g(x) = f(x) - a
  sum(∫(g)*dΩ + ∫(a)*dΓ)
end

Zygote.gradient(simple,1.0)
# we get the same error as the above


