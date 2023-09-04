"""
  NNParamMap denotes a TrainableModel based on neural network

  NTS (Nature of Trainable State) - a Bool which signifies if the Trainable
    State is mutating, ex. dropout
  M - NN model being used
  P - type of the parameter array (usually a subtype of AbstractArray)
  T - is the floating point type of the values in the parameter array
  N - Neural Network architecture being used for the NN model
  SG - spatial gradient diff tool type
"""
abstract type NNParamMap{
  NTS,
  M,
  P,
  T,
  N<:NeuralNetwork,
  SG<:DiffTool} <: TrainableModelParamMap{NTS,M,P,T,N,SG} end
