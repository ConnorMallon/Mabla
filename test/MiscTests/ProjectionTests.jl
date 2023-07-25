using Gridap
using LinearAlgebra
using Plots

model = CartesianDiscreteModel((0,1),(31,))
Ω = Triangulation(model)

order = 7
degree = 2*order + 1
dΩ = Measure(Ω,degree)

k = 100
f(x) = tanh(k*(x[1] - 0.5))

reffe = ReferenceFE(lagrangian,Float64,order)
V = FESpace(model,reffe,conformity=:H1)

a(u,v) = ∫(u*v)*dΩ
l(v) = ∫(f*v)*dΩ

op = AffineFEOperator(a,l,V,V)
uh = solve(op)

M = Gridap.FESpaces.assemble_matrix(a,V,V)
det(M)

X = 0:0.001:1.0
uhf(x) = uh(Point(x))
let
  plot(X,f.(X),label="target")
  plot!(X,uhf.(X),label="approx")
end

# the observation is that the balance of k, h and p is crucial, especially
# k and h to capture a discontinuity or sharp variation
# so for every h and p, if we can show there exists a k for which the approx
# is very good - that is the best we can get actually, best L2 results in
# oscillations, so smoothing or adding diffusion is crucial!
# can the optimization way do this automatically?

# so exact solution is to be smoothened selectively..., can this be done
# by the NN that is being projected onto the polynomial space?
# what is then the right kind of loss to ensure this happens?
# we can first try on a functional approximation case, basically we need
# something sub-optimal in the usual norms like L2 error
# this can be through the choice of the norms or even weighting of the norms...
