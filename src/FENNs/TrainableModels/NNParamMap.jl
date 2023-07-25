using Gridap.Arrays
# using Mabla.FluxNNUtils

"""
Signifies the model that has parameters which are trainable, and
when particular parameters are passed returns a field i.e. something that
is evaluatable at the data objects (points)

NTS ((Mutating Trainable State))- Boolean to signify if the trainable state is
mutating, this can happen, for example if the network network has some dropout
layers
"""
abstract type TrainableModel{
  NTS<:NatureOfTrainableState,M,P,T} <: Gridap.Arrays.Map end

"""
  NNParamMap denotes a TrainableModel based on neural network

  NTS (Mutating Trainable State) - a Bool which signifies if the Trainable
    State is mutating, ex. dropout
  T - is the floating point type of the values in the parameter array
  V - type of the parameter array (usually a subtype of AbstractArray)
"""
abstract type NNParamMap{NTS,M,P,T} <: TrainableModel{NTS,M,P,T} end
