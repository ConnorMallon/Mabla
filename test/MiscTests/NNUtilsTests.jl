using Mabla
using FillArrays
using Lux
using Flux
using Random
using ComponentArrays
using LinearAlgebra

seed = 0
rng = Random.default_rng()
Random.seed!(rng, seed)

luxnnmodel = Mabla._buildLuxFFNN(1,Fill(5,2),1,Fill(Lux.σ,2))

ps,st = Lux.setup(rng,luxnnmodel)
ps_ = ComponentArray(ps)
ps_flat = collect(ps_)

luxbb = LuxNNBuildingBlocks(luxnnmodel,rng=rng,random_seed=seed,T=Float64)
luxbb.ps == ps_
norm(luxbb.ps - ps_)

psflat = collect(luxbb.ps)
ps_flat == psflat

fluxnnmodel = Mabla._buildFluxFFNN(1,Fill(5,2),1,Fill(Flux.σ,2),T=Float32,random_seed=seed,rng=rng)

θ,dsnn = Flux.destructure(fluxnnmodel)
θ == ps_flat

# Lux does during rng+seed for all Dense, it uses the modified rng
# Need to rewrite so that the _buildFluxFFNN is similar to _buildLuxFFNN
