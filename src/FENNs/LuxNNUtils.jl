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





# end # module
