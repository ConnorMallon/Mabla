# using benchmark problem from https://github.com/BadiaLab/Mabla.jl/issues/22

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

input_size  = 1 # 3D space
output_size = 1 # scalar-valued field
num_hidden_layers = 2
neurons_x_layer = 10
neurons_x_layers = [neurons_x_layer for i=1:num_hidden_layers]
push!(neurons_x_layers,output_size)
act_x_layer = Vector{Function}([relu for i=1:num_hidden_layers])
push!(act_x_layer, identity)
dfnn = f32(build_flux_dfnn(input_size,num_hidden_layers,neurons_x_layers,act_x_layer))

params = Flux.params(dfnn)
θ, dsnn = Flux.destructure(dfnn) # destructured NN model
num_collocation_points = 100
x = rand(Float32,input_size,num_collocation_points)

@btime dfnn(x) # 38.5 μs

function loss_manual_spatial_derivs(θ,x)
  nn = dsnn(θ)
  T = eltype(θ)
  jout,jcache = fast_jacobian(nn,x[:,1])
  # cache created on dummy input for reuse inside single epoch
  # until the batch jacobian is available
  # TO THINK - how to use batch jacobian with Gridap integration machinery
  loss = zero(T)
  for i in 1:num_collocation_points
    jout, _ = fast_jacobian!(jcache,nn,x[:,i])
    # doesn't work right now with view(x,:,i)
    # we have to generalize function argument types to AbstractVector
    # so that SubArray is accepted!
    loss += sum(jout'⋅jout)
  end
  loss
end
# in this case each jacobian call takes 3.5 μs and for whole x takes 3.5 ms
# the auto case is better as it takes 552 μs, but what matters is the
# gradient with respect to parameters time

@btime loss_manual_spatial_derivs($θ,$x)
# 3 821 μs

function loss_auto_spatial_derivs(θ,x)
  nn = dsnn(θ)
  T = eltype(θ)
  x_eg = x[:,1]
  y_eg = nn(x_eg)
  cfg = ForwardDiff.JacobianConfig(nn, x_eg, ForwardDiff.Chunk{input_size}())
  result = DiffResults.JacobianResult(y_eg, x_eg)
  loss = zero(T)
  for i in 1:num_collocation_points
    result = ForwardDiff.jacobian!(result,nn,view(x,:,i),cfg)
    jac = DiffResults.jacobian(result)
    loss += sum(jac'⋅jac)
  end
  loss
end

@btime loss_auto_spatial_derivs($θ,$x)
# 526.867 μs (12602 allocations: 841.73 KiB)

# full chunk batch manual jacobian evaluation
# the problem with full batch is that we cannot reuse the cache
function loss_manual_batch_derivs(θ,X)
  nn = dsnn(θ)
  jout,_ = fast_jacobian(nn,X)
  loss = sum(abs2,jout)
  loss
end

@btime loss_manual_batch_derivs($θ,$x)

loss_manual(θ) = loss_manual_spatial_derivs(θ,x)
loss_auto(θ) = loss_auto_spatial_derivs(θ,x)
loss_manual_batch(θ) = loss_manual_batch_derivs(θ,x)

ForwardDiff.gradient(loss_auto,θ) ≈ ForwardDiff.gradient(loss_manual,θ)
ReverseDiff.gradient(loss_auto,θ) ≈ ReverseDiff.gradient(loss_manual,θ)
ForwardDiff.gradient(loss_manual_batch,θ) ≈ ForwardDiff.gradient(loss_manual,θ)
ReverseDiff.gradient(loss_manual_batch,θ) ≈ ReverseDiff.gradient(loss_manual,θ)

loss_auto_tape = ReverseDiff.GradientTape(loss_auto, θ)
loss_manual_tape = ReverseDiff.GradientTape(loss_manual, θ)
loss_manual_batch_tape = ReverseDiff.GradientTape(loss_manual_batch, θ)

compiled_loss_auto_tape = ReverseDiff.compile(loss_auto_tape)
compiled_loss_manual_tape = ReverseDiff.compile(loss_manual_tape)
compiled_loss_manual_batch_tape = ReverseDiff.compile(loss_manual_batch_tape)

result_auto_spatial = DiffResults.GradientResult(θ)
result_manual_spatial = DiffResults.GradientResult(θ)
result_manual_batch_spatial = DiffResults.GradientResult(θ)

# @btime ForwardDiff.gradient(loss_auto,θ)
# @btime ForwardDiff.gradient(loss_manual,θ)
# @btime ReverseDiff.gradient(loss_auto,θ)
# @btime ReverseDiff.gradient(loss_manual,θ)

l = length(θ)
fd_cfg_auto = ForwardDiff.GradientConfig(loss_auto,θ,ForwardDiff.Chunk{l}())
fd_cfg_manual = ForwardDiff.GradientConfig(loss_manual,θ,ForwardDiff.Chunk{l}())
fd_cfg_manual_batch = ForwardDiff.GradientConfig(loss_manual_batch,θ,ForwardDiff.Chunk{l}())

@btime ForwardDiff.gradient!(result_auto_spatial,loss_auto,θ,fd_cfg_auto)
@btime ForwardDiff.gradient!(result_manual_spatial,loss_manual,θ,fd_cfg_manual)
@btime ForwardDiff.gradient!(result_manual_batch_spatial,loss_manual_batch,θ,fd_cfg_manual_batch)

@btime ReverseDiff.gradient!(result_auto_spatial, compiled_loss_auto_tape, θ)
@btime ReverseDiff.gradient!(result_manual_spatial, compiled_loss_manual_tape, θ)
@btime ReverseDiff.gradient!(result_manual_batch_spatial, compiled_loss_manual_batch_tape, θ)
