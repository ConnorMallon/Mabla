# module TrainableModelTests

using Gridap
using Flux
using Mabla
using FillArrays
using ForwardDiff
using ReverseDiff

NNmodel = Chain(Dense(2,10,tanh), Dense(10,10,tanh), Dense(10,1,identity))
testp = Point(0.1,0.2)
flux_model = FluxModel(NNmodel)

# thinking on whether FluxModel objects being callable
# the behaviour of FluxModel evaluation is different for a single point
# and a vector points, as in later we can leverage the advantages of
# nn_model evaluation of a matrix, which is faster and saves memory
# we can write multiple methods for it, one for a single point and
# Vector of Points, if required a SVector of Points can also have a method

@time sum(NNmodel(get_array(testp))) # just to check if values match

cache = Gridap.Arrays.return_cache(flux_model, testp)
@time flux_model_testp = Gridap.Arrays.evaluate!(cache, flux_model, testp)
testps = [testp, 2*testp, 0.2*testp]

caches = Gridap.Arrays.return_cache(flux_model, testps)
@time flux_model_testps = Gridap.Arrays.evaluate!(caches, flux_model, testps)

# check also with Gridap.Arrays.evaluate directly on memory consumption
# reference test to check for correctness


model = CartesianDiscreteModel((0.,1.,0.,1.), (2,2))
NNarray = Fill(NNmodel, num_cells(model))
# question: Does FillArray remain internal to NNcf after NNcf construction?
# if yes then this might be a problem as we cannot update the coefficients
# of a neural network separately
Ω = Triangulation(model)
dΩ = Measure(Ω,2)
NNcf = Gridap.CellData.GenericCellField(NNarray, Ω, ReferenceDomain())
# NNcf_ref = Gridap.CellData.change_domain(NNcf, Gridap.CellData.ReferenceDomain(), Gridap.CellData.ReferenceDomain())
# NNcf === NNcf_ref

dΩ isa CellQuadrature # Measure just wraps around CellQuadrature
dΩ.quad isa CellQuadrature

cell_points = get_cell_points(dΩ)

# we want evaluate to work with NNcf like evaluate(uh,cell_points)
# which includes working with evaluate! and return_cache

Gridap.Arrays.evaluate(flux_model, testp) # works automatically as it is
# defined using evaluate! and return_cache
# Gridap.Arrays.evaluate(NNcf,cell_points) # doesn't work
# as NN cannot be evaluated at Gridap Point or VectorValue
# we have to pack it into a Trainable model cell field

# Gridap.Arrays.evaluate(flux_model,cell_points.cell_ref_point[1])
# Gridap.Arrays.evaluate(x->sin(norm(x)),cell_points)

# we want the below to work like how it works as gradient(uh)
# Gridap.gradient(NNcf)

# grad_flux_model = GradientFluxModel(flux_model)
# ForwardDiff.gradient(flux_model.nn_func, get_array(testp))
# grad_flux_model(testp)
# # have to test with vector of points
# # next have to test it with quadrature and MC quadrature
# # and then test with NN on each cell

# # For AD with respect to Flux parameters
# # we need a way to update the nn_model inside the flux_model
# # using the flattened vector of parameters θ
# # problem is when we have updated parameters, a new nn_model
# # is to be created using ds_nn_model(θ), the updated flux model
# # needs to be updated in higher order derivatives and the thing
# # we have to check is does it automatically update or do we
# # have to create new higher order objects?

# #= To summarize the current possible working on such model
# We have `mutable FluxModel` where we store the nn_model and
# ds_nn_model and nn_func. nn_model is updated every single time
# there is a change in parameters and nn_func automatically updates
# =#
# lapl_flux_model = LaplacianFluxModel(flux_model)
# lapl_flux_model(testp)
# laplacian(flux_model.nn_func, testp)


# end
