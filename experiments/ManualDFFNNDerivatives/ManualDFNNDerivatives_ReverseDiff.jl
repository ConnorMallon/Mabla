#= What are we trying to do:

We wish to use ReverseDiff with manual spatial derivatives, as a first step
we wish to not use caches as it creates an issue with Float and Dual types
when we perform an in-place copy (i.e. using caches), later we can probably
use two caches one with Floats and one with ReverseDiff Tracked Duals. The
advantage of ReverseDiff is using compile mode, which doesn't allocate any
memory for the computing the gradient and value, given the algorithm used is
static (quadrature is fixed).

The flow for the first try is as follows:
(1) Generate a new NN inside loss.
(2) Build a cache inside loss.
(3) Call the the spatial derivatives code with the new NN + cache.

(1), (2) and (3) is not the most efficient approach, in particular, we would like to avoid (1) and (2) inside loss
=#

using Flux
using Gridap
using LinearAlgebra
using Test
using ForwardDiff
using ReverseDiff
using DiffResults
using BenchmarkTools
using Mabla

include("ManualDFNNDerivatives.jl")

using Main.ManualDFNNDerivatives

input_size  = 3 # 3D space
output_size = 3 # tensor-valued field
num_hidden_layers = 100
neurons_x_layer = 20
time_and_test_jacobians(input_size,output_size,num_hidden_layers,neurons_x_layer);

input_size  = 3 # 3D space
output_size = 1 # scalar-valued field
num_hidden_layers = 3
neurons_x_layer = 5
dfnn = build_flux_dfnn(input_size,output_size,num_hidden_layers,neurons_x_layer)

params = Flux.params(dfnn)
θ, dsnn = Flux.destructure(dfnn) # destructured NN model
println(θ)
num_collocation_points = 1
x = rand(input_size)#,num_collocation_points)

jout,jcache = fast_jacobian(dfnn,x)

function loss_manual_spatial_derivs(θ)
  nn = dsnn(θ)
  jout,jcache = fast_jacobian(nn,x)
  sum(jout'⋅jout)
end

function loss_auto_spatial_derivs(θ)
  nn = dsnn(θ)
  jauto = ForwardDiff.jacobian(nn,x)
  sum(jauto'⋅jauto)
end

# Tried to pursue this approach ... but abandoned it
# It is quite dirty ... as it involves the definition of
# another variant of the loss function to work with
# dual numbers
# function loss_auto_spatial_derivs(θ::Vector{<:ForwardDiff.Dual})
#  Gridap.Helpers.@notimplemented
# end

# Tried to pursue this approach ... but abandoned it
# The same as above but with ForwardDiff. Not the way to go.
#function loss_auto_spatial_derivs(θ::ReverseDiff.TrackedArray)
#  Gridap.Helpers.@notimplemented
#end

@assert loss_auto_spatial_derivs(θ)        ≈ loss_manual_spatial_derivs(θ)
@assert loss_auto_spatial_derivs(θ .+ 0.1) ≈ loss_manual_spatial_derivs(θ .+ 0.1)
@assert loss_auto_spatial_derivs(θ .+ 0.2) ≈ loss_manual_spatial_derivs(θ .+ 0.2)
@assert loss_auto_spatial_derivs(θ .+ 0.3) ≈ loss_manual_spatial_derivs(θ .+ 0.3)

ForwardDiff.gradient(loss_auto_spatial_derivs,θ) ≈
                    ForwardDiff.gradient(loss_manual_spatial_derivs,θ)
ReverseDiff.gradient(loss_auto_spatial_derivs,θ) ≈
                    ReverseDiff.gradient(loss_manual_spatial_derivs,θ)

# Also have to check with ForwardDiff using Chunks as internally Gridap
# derivatives use ForwardDiff with Chunks (Chunk size equal to param size)

# ReverseDiff with compilation
const loss_auto_spatial_tape = ReverseDiff.GradientTape(loss_auto_spatial_derivs, θ)
const loss_manual_spatial_tape = ReverseDiff.GradientTape(loss_manual_spatial_derivs, θ)

const compiled_loss_auto_spatial_tape = ReverseDiff.compile(loss_auto_spatial_tape)
const compiled_loss_manual_spatial_tape = ReverseDiff.compile(loss_manual_spatial_tape)

result_auto_spatial = DiffResults.GradientResult(θ)
result_manual_spatial = DiffResults.GradientResult(θ)

@btime ForwardDiff.gradient(loss_auto_spatial_derivs,θ)
@btime ForwardDiff.gradient(loss_manual_spatial_derivs,θ)
@btime ReverseDiff.gradient(loss_auto_spatial_derivs,θ)
@btime ReverseDiff.gradient(loss_manual_spatial_derivs,θ)

@btime ReverseDiff.gradient!(result_auto_spatial, compiled_loss_auto_spatial_tape, θ)
@btime ReverseDiff.gradient!(result_manual_spatial, compiled_loss_manual_spatial_tape, θ)

#=

Following are the comparison benchmark timings (I am not using caches in the manual derivatives to make ForwardDiff (FD) and ReverseDiff (RD) work), NN used input_size = 3 , output_size = 1 , num_hidden_layers = 3 , neurons_x_layer = 10  (271 parameters) (using Alberto's test example for Mabla.jl - which has one collocation point)
FD over auto_spatial_derivs - 659.465 μs (3685 allocations: 2.04 MiB)
FD over manual_spatial_derivs -  1.022 ms (4789 allocations: 4.36 MiB)
RD over auto_spatial_derivs -  238.931 μs (10862 allocations: 488.41 KiB)
RD over manual_spatial_derivs -  189.076 μs (9039 allocations: 419.31 KiB)
RD_compiled (along with loss computation) over  auto_spatial_derivs - 49.359 μs (0 allocations: 0 bytes)
RD_compiled (along with loss computation) over  manual_spatial_derivs - 39.706 μs (0 allocations: 0 bytes)

if I increase the neurons_x_layer = 20 (941 parameters), following are the timings:
FD over auto_spatial_derivs - 4.491 ms (13551 allocations: 19.37 MiB)
FD over manual_spatial_derivs -  7.321 ms (17501 allocations: 31.18 MiB)
RD over auto_spatial_derivs -  732.782 μs (34650 allocations: 1.48 MiB)
RD over manual_spatial_derivs - 568.048 μs (29347 allocations: 1.28 MiB)
RD_compiled (along with loss computation) over  auto_spatial_derivs - 172.509 μs (0 allocations: 0 bytes)
RD_compiled (along with loss computation) over  manual_spatial_derivs - 146.862 μs (0 allocations: 0 bytes)


if I decrease the neurons_x_layer = 5 (86 parameters), following are the timings:
FD over auto_spatial_derivs - 156.824 μs (1132 allocations: 297.45 KiB)
FD over manual_spatial_derivs - 202.791 μs (1492 allocations: 757.45 KiB)
RD over auto_spatial_derivs -  93.865 μs (3921 allocations: 177.67 KiB)
RD over manual_spatial_derivs - 80.054 μs (3238 allocations: 152.02 KiB)
RD_compiled (along with loss computation) over  auto_spatial_derivs - 15.989 μs (0 allocations: 0 bytes)
RD_compiled (along with loss computation) over  manual_spatial_derivs - 13.708 μs (0 allocations: 0 bytes)
=#
