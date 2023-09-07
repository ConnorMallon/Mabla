using Lux
using Gridap
using Random
using Optimisers
using ComponentArrays
using Zygote
using ReverseDiff
using ForwardDiff
using FiniteDifferences
using Optim
using LinearAlgebra
# using Plots
# using documentation - https://lux.csail.mit.edu/stable/
# Lux.jl uses Optimisers.jl, so have to make the existing methods
# compatible with Optimisers.jl

rng = Random.default_rng()
Random.seed!(rng, 123)

# nnmodel = Lux.Chain(Lux.Dense(1, 10, tanh), Lux.Dense(10, 1))
nnmodel = Lux.Chain(Lux.Dense(1, 20, tanh), Lux.Dense(20, 1))
# nnmodel = Chain(Dense(1,10,tanh), Dense(10,10,tanh), Dense(10,1))
# nnmodel doesn't hold any parameter values, it is just the architecture info

# Parameter and State Variables
ps, st = Lux.setup(rng, nnmodel)

# would have been good to have global flattened params and then use views

# parameters ps - are stored as NamedTuple under each layer name

# Dummy input batch
x = rand(rng, Float32, 1, 10)

# Run the model
y, st = Lux.apply(nnmodel, x, ps, st)

# what is the role of st - state variables? here it remains identical

function simple_loss(ps)
  y,_ = Lux.apply(nnmodel, [0.1f0], ps, st)
  y[1]
end

simple_loss(ps)

# below doesn't work out of the box with the given ps type
# ReverseDiff.gradient(simple_loss,ps)
# may be component arrays exists for this reason

pst = ComponentArray(ps)
y, st = Lux.apply(nnmodel, x, pst, st)
# so ps can be transformed to ComponentArray and works with Lux.apply as usual!

grad_rd = ReverseDiff.gradient(simple_loss,pst)
grad_fd = ForwardDiff.gradient(simple_loss,pst)
# ReverseDiff and ForwardDiff seems to work with ComponentArray

# both work with Zygote
grad_zy = Zygote.gradient(simple_loss,ps)[1]
grad_zy = Zygote.gradient(simple_loss,pst)[1]


function simple_pinn_loss(ps)
  function field(x)
    y,_ = Lux.apply(nnmodel, x, ps, st)
    y[1]
  end
  ∇field = ForwardDiff.gradient(field, [0.1f0])
  sum(∇field)
end

ReverseDiff.gradient(simple_pinn_loss,pst)
ForwardDiff.gradient(simple_pinn_loss,pst)

simple_pinn_loss(pst)

flat = collect(pst)
# Can perform mathematical operations directly with ComponentArray

sum(pst) == sum(flat)
sum(x->x^2,pst) == sum(x->x^2,flat) # sum(abs2,pst)
# this we would be useful for the regularization term

# Linear Algebra operations also seem to work, great!
norm(pst) == norm(flat)
pst ⋅ pst == flat ⋅ flat
pst' * pst == flat' * flat

# properties of ComponentArray - subtype of AbstractVector which is very useful
supertypes(typeof(pst))
pst isa AbstractVector{Float32}
typeof(pst) <: AbstractVector{Float32}

# TO THINK: How do efficiently adapt the NNModel and NNField constructs here
# Good to propose a proper plan before implementing and add to Lux.jl issue
# ofcourse only if Lux NN and ComponentArrays are compatible with our workflow

## Function approximation without Gridap.jl ##

# g(x) = sin(4*π*x[1])
function g(x)
  if x[1] ≥ 0.5
    return one(eltype(x))
  else
    return zero(eltype(x))
  end
end
# no need to destructure like Flux neural network
function nnfunc(x,ps)
  y,_ = Lux.apply(nnmodel, x, ps, st) # nnmodel and st can be put into NNModel
  y
end

xdata = collect(transpose(0.0f0:0.005f0:1.0f0))

# L2loss function
function f(pst)
  err = nnfunc(xdata,pst) .- g.(xdata)
  # sqrt(err ⋅ err/length(xdata)) + 1.0e-6*sum(abs2,pst) + 1.0e-4*sum(abs,pst)
  sum(abs,err)/length(xdata) + 1.0e-6*sum(abs,pst)/length(xdata) #+ 1.0e-6*sum(abs2,pst)
end

function g!(G,pst)
  ReverseDiff.gradient!(G,f,pst)
end

# if not provided Optim.jl uses central finite differences to obtain gradient
# res = optimize(L2loss,pst,BFGS(),Optim.Options(show_trace=true))
res = optimize(f,g!,pst,BFGS(),Optim.Options(show_trace=true,iterations=10000))
pmin = res.minimizer
# res = optimize(f,g!,pmin,LBFGS(),Optim.Options(show_trace=true))
# pmin = res.minimizer


# preliminary - the quality of gradient matters a lot for both LBFGS and
# BFGS, especially the later is more sensitive to inaccurate gradient

xdatafine = collect(transpose(0.0f0:0.0005f0:1.0f0))
plot(xdatafine',g.(xdatafine)');
plot!(xdatafine',nnfunc(xdatafine,pmin)')

# there are high chances of gibbs kind of oscillation near the jump

h(x) = sin(4*π*x[1])
function fmulti(params)
  err1 = nnfunc(xdata,params[1]) .- g.(xdata)
  err2 = nnfunc(xdata,params[2]) .- h.(xdata)
  sqrt(err1 ⋅ err1/length(xdata)) + sqrt(err2 ⋅ err2/length(xdata)) +
  1.0e-6*sum(abs2,params[1]) + 1.0e-4*sum(abs2,params[2])
end

fmulti([pst, pst])
ReverseDiff.gradient(fmulti,[pst,pst])
# the above doesn't work out of the box and ofcourse would not also work
# with Optim.jl for updates

# can we convert a flat vector into a component array if length is compatible?
# this is in regards to the cell-wise neural network
# But for SingleFieldGlobalNNSpace, we can already use Lux NN

# there already seems to way to do this :D
x = collect(pst)
ax = getaxes(pst)
cx = ComponentArray(x,ax)
cx == pst

function fmultivec(params)
  # pst1 = ComponentArray(params[62:end],ax)
  pst2 = ComponentArray(params[1:61],ax)
  # err1 = nnfunc(xdata,pst1) .- g.(xdata)
  err2 = nnfunc(xdata,pst2) .- g.(xdata)
  norm(err2) # ⋅ norm(err1)
end

xcombi = ones(Float32,122)
fmultivec(xcombi)

grad = ReverseDiff.gradient(fmultivec,xcombi) # works

function gmulti!(G,x)
  ReverseDiff.gradient!(G,fmultivec,x)
end

res = optimize(fmultivec,gmulti!,xcombi,BFGS(),Optim.Options(show_trace=true,iterations=10000))
pmin = res.minimizer

pmin1ca = ComponentArray(pmin[1:61],ax)
pmin2ca = ComponentArray(pmin[62:end],ax)
plot!(xdatafine',nnfunc(xdatafine,pmin1ca)')
plot!(xdatafine',nnfunc(xdatafine,pmin2ca)')

function testf(x)
  n = length(x) ÷ 2
  norm(x[1:n]) + norm(x[n+1:end])
end

function gtestf!(G,x)
  ReverseDiff.gradient!(G,testf,x)
end

res = optimize(testf,gtestf!,ones(Float64,20),BFGS(),Optim.Options(show_trace=true))

xres = res.minimizer
xres = ones(Float32,20)
norm(xres[1:10] - xres[11:20])

using Flux

nn = Flux.Chain(Flux.Dense(1,20,tanh),Flux.Dense(20,1))
θ,dsnn = Flux.destructure(nn)

function fmultivec(params)
  nn = dsnn(params[1:61])
  # nn = dsnn(params[62:end])
  err = nn(xdata) .- g.(xdata)
  norm(err)
end

function gmulti!(G,θ)
  ReverseDiff.gradient!(G,fmultivec,θ)
end

ycombi = ones(Float32,122)
res = optimize(fmultivec,gmulti!,ycombi,BFGS(),Optim.Options(show_trace=true,iterations=10000))

θ_final = res.minimizer
nn_final = dsnn(θ_final[1:61])
# nn_final = dsnn(θ_final[62:end])
plot(xdatafine',g.(xdatafine)')
plot!(xdatafine',nn_final(xdatafine)')

# wow! the perturbation in AD process seems to make a lot of difference

# to have Float64 model
p = ComponentArray(ps)
p = ps |> ComponentArray
Float64.(p)
p .|> Float64

x = rand(Float64,length(p))
ax = getaxes(p)
cx = ComponentArray(x,ax)
x .= ones(Float64, length(p)) # modifies cx as well as view is used

# handling the state with flexibility

y, st_ = Lux.apply(nnmodel, x, ps, st)
st_ === st
typeof(st_)

# Try using Ref to automatically update the state - `st` in the structs we have

# when a state is updated (although probably we won't be using it)
# it would be hard to accommodate inside a struct, the struct has to be
# mutable to handle a changing st

# passing the weights init function in Lux

# for a ComponentArray instead of using collect, we can get the wrapped
# vector inside the component array by ComponentArrays.getdata(ca)
# note that modifying this modifies the ca array too
# ComponentArray created from x with ax, also is a wrap arrow x and modifying
# x modifies
