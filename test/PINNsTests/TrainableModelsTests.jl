module TrainableModelTests

using Gridap
using Flux
using Mabla
using FillArrays

NNmodel = Chain(Dense(2,10,tanh), Dense(10,1,identity))
testp = Point(0.1,0.2)
flux_model = FluxModel(NNmodel)

@time sum(NNmodel(get_array(testp))) # just to check if values match

cache = Gridap.Arrays.return_cache(flux_model, testp)
@time flux_model_testp = Gridap.Arrays.evaluate!(cache, flux_model, testp)
testps = [testp, 2*testp, 0.2*testp]

caches = Gridap.Arrays.return_cache(flux_model, testps)
@time flux_model_testps = Gridap.Arrays.evaluate!(caches, flux_model, testps)

# reference test to check for correctness


model = CartesianDiscreteModel((0.,1.,0.,1.), (2,2))
NNarray = Fill(NNmodel, num_cells(model))
Ω = Triangulation(model)
NNcf = Gridap.CellData.GenericCellField(NNarray, Ω, ReferenceDomain())
NNcf_ref = Gridap.CellData.change_domain(NNcf, Gridap.CellData.ReferenceDomain(), Gridap.CellData.ReferenceDomain())

NNcf === NNcf_ref

grad_flux_model = GradientFluxModel(flux_model)
end
