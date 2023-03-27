#=
Here we experiment whether having a Finite Element support function
is good enough for exact dirichlet boundary condition enforcement

Actually there is no requirement of being a distance function, just that it
has to be positive and with a concave shape overall so that the slope is not
close to zero at the boundary and value is not close to zero else where

In this case, we just have a homogeneous Dirichlet data case

We can check how things change based on refinement of the grid
and the neural network depth and width, and the order FE which we
are projecting to.

We can also test the function approximation case and play around with the
initialization of the neural network

for rectangular domain distance function is like a pyramid
but it doesn't have to be a distance function to support the neural network

symmetric support functions and non-symmetric target function
to see if the neural network is struggling with the (non-) inductive bias
and check if increasing the size of the neural network helps

symmetric support functions and symmetric target function

testing the functions
let's start with 1D
=#

using Mabla
using Test
using Gridap
using Flux
using Optimisers
using FillArrays
using StaticArrays
using Plots
using DrWatson
using LinearAlgebra
using UnicodePlots

domain = ComputationalDomain((0,1))
num_cells_per_axis = 10

model = domain(num_cells_per_axis)
Ω = Triangulation(model)
Γ = BoundaryTriangulation(model)
n̂ = get_normal_vector(Γ)

# ϕ_1(x) = x[1]*(1-x[1])
# ϕ(x) = sin(π*x[1])
# u(x) = x[1]*(1-x[1])
# g(x) = 0.0

# ϕ(x) = 1.0
# u(x) = sin(x[1])
# g(x) = 0.0

# ϕ(x) = x[1]*(1-x[1])/sqrt(x[1]^2 + (1-x[1])^2)
# ϕ(x) = 1.0
# u(x) = 0.5 - x[1]^2/2 + x[1]^3/3 - 10*x[1]^4/12
# f(x) = 1 - 2*x[1] + 10*x[1]^2
# g(x) = 0.5 - x[1]
# g(x) = 0.0

# 1D testing
u(x) = x[1]*(1-x[1])
ϕ(x) = sin(π*x[1])
g(x) = 0.0

neurons_per_layer = 5
num_hidden_layers = 1
nn = buildFluxNN(model,Fill(neurons_per_layer,num_hidden_layers),Fill(tanh,num_hidden_layers),1)
_,dsnn = Optimisers.destructure(nn)

quad = QuadratureComplex(Ω,Γ,n̂,100,2,150,2,500,2,T=Float32)
Φ = AnalyticalExactDiriAuxFuncs(ϕ,g)
# @time approx_results = ExactDiriNNFunctionApproxTest(nn,Φ,u,quad,-1, max_iters_ADAM=50)

@time approx_results = ExactDiriNNEnergyTest(nn,Φ,u,quad,-1)
@time approx_results_fe_1 = ExactDiriNNEnergyTest(nn,Φ,u,quad,1)
@time approx_results_fe_2 = ExactDiriNNEnergyTest(nn,Φ,u,quad,2)
@time approx_results_fe_3 = ExactDiriNNEnergyTest(nn,Φ,u,quad,3)

using LaTeXStrings
gr()
# plot settings
plot_font = "Computer Modern"
default(
  fontfamily=plot_font,
  tickfontsize=10,
  legendfontsize=10,
  linewidth=1,
  framestyle=:box,
  label=nothing,
  grid=true,
  legend=:topright # to put the legend outside the plot
)

fig = plot(xlabel="epochs", ylabel=L"$L^2$ error");
plot!(fig, 1:length(approx_results.history_L2error), approx_results.history_L2error, yaxis=:log, label="exact-phi");

plot!(fig, 1:length(approx_results_fe_1.history_L2error), approx_results_fe_1.history_L2error, yaxis=:log, label="exact-phi-proj-FE-1");

plot!(fig, 1:length(approx_results_fe_2.history_L2error), approx_results_fe_2.history_L2error, yaxis=:log, label="exact-phi-proj-FE-2");

plot!(fig, 1:length(approx_results_fe_3.history_L2error), approx_results_fe_3.history_L2error, yaxis=:log, label="exact-phi-proj-FE-3")

Plots.savefig(fig, "./exact-diri-test.pdf")
