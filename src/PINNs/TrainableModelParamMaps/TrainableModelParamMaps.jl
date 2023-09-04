module TrainableModelParamMaps

using Gridap
using Gridap.Arrays
using Mabla.NNUtils
using Mabla.DiffUtils
using Flux
using Optimisers
using Lux
using ComponentArrays

"""
Signifies the model that has parameters which are trainable, and
when particular parameters are passed returns a field i.e. something that
is evaluatable at the data objects (points)

NTS ((Mutating Trainable State))- Boolean to signify if the trainable state is
mutating, this can happen, for example if the network network has some dropout
layers
"""
abstract type TrainableModelParamMap{
  NTS<:NatureOfTrainableState,
  M,
  P,
  T<:Number,
  N<:TrainableModel,
  SG<:DiffTool} <: Gridap.Arrays.Map end

export TrainableModelParamMap

export NNParamMap

export FluxNNParamMap
export FluxCTSNNParamMap

export LuxNNParamMap
export LuxCTSNNParamMap

export GradientNNField
export HessianNNField
export num_params
export get_params
export update_field!

include("NNParamMap.jl")
include("FluxNNParamMap.jl")
include("LuxNNParamMap.jl")

end # module
