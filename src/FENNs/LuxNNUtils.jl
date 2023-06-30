# module LuxNNUtils

using Gridap
using Lux
using Random
# using Mabla.Helpers

abstract type LuxJLNN <: MablaType end

"""
A fully connected (F) feed forward (F) NN (FFNN) constructed using Flux.jl.
Also known as an Multi-layer Perceptron (MLP)
"""
struct LuxJLFFNN <: LuxJLNN end
const LuxFFNN = LuxJLFFNN()

"""
Extreme Learning Machine or Random Neural Network constructed using Flux.jl
"""
struct LuxJLELM <: LuxJLNN end
const LuxELM = LuxJLELM()

"""
In Lux `model` only holds the architecture information. Trainable parameters of
the NN are in `ps` and the state of NN is reflected by `st`.
"""
struct LuxNNComponents{M,P,S,A} <: NNComponents
  model::M
  ps::P
  st::S
  ax::A
  in_dim::Integer
  out_dim::Integer
end


# end # module
