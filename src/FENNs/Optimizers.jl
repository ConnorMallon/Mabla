# We have to decide on the high-level API for a solver using cell-wise
# NN machinery. Should be user-friendly where the optimizer and the related
# args and/or kwargs are passed in. It is also ideal to use strongly typed
# structs for storing all the non-changing solver information

# We start with a PINN solver setup High-level API
# To keep it simple we focus on weakly enforced traditional PINN

"""
A generic Solver type for solving an approximation problem posed as a minimization problem.
"""
abstract type AbstractTraining <: MablaType end

abstract type OptimisersJLTraining <: AbstractTraining end
abstract type OptimJLTraining <: AbstractTraining end 
