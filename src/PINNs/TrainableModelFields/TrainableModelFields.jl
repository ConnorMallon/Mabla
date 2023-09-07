module TrainableModelFields

using Mabla.NNUtils
using Mabla.TrainableModelParamMaps
using Mabla.DiffUtils
using Gridap
using ForwardDiff
using Flux
using Lux
using ComponentArrays
using ReverseDiff
using Mabla.TrainableModelParamMaps: FluxNNParamMap, FluxCTSNNParamMap
using Mabla.TrainableModelParamMaps: LuxNNParamMap, LuxCTSNNParamMap
import Mabla.TrainableModelParamMaps: get_params
import Gridap.Arrays: return_cache, evaluate!, evaluate

"""
  An abstract type for any approximation model that is trainable! Although FE
  model is also trainable, here are we are specific to models that can be
  written as a Neural Network or the approximation is predominantly via
  Training i.e.Optimization with problem dependent loss function. The
  implementation can be tested by having a polynomial linear combination
  written as a TrainableModelField.
"""
abstract type TrainableModelField{
  NTS<:NatureOfTrainableState,T,D,M,V} <: Gridap.Fields.Field end

"""
  Given a TrainableModelField, return the number of parameters that
  have to be trained during with the optimization loop.
"""
function num_params(::TrainableModelField)
  Gridap.Helpers.@abstractmethod
end

"""
  Given a TrainableModelField, returns an array with the internal params.
"""
function get_params(::TrainableModelField{NTS,T,D,M,V})::V where {NTS,T,D,M,V}
  Gridap.Helpers.@abstractmethod
end

"""
  Given a TrainableModelField, and an array of parameter values,
  updates the model with these parameters.
"""
function update_field!(::TrainableModelField,::AbstractVector)
  Gridap.Helpers.@abstractmethod
end

export TrainableModelField
export num_params
export get_params
export get_∂ₓ
export NNField
export get_params_eltype

export FluxNNField
export FluxCTSNNField

export LuxNNField
export LuxCTSNNField

include("NNField.jl")
include("FluxNNField.jl")
include("LuxNNField.jl")

end # module
