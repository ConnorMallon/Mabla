using Gridap
using LinearAlgebra

gm = CartesianDiscreteModel((0.,1.,0.,1.), (2,2))
Ω = Triangulation(gm)
dΩ = Measure(Ω,4)
g(x) = sin(norm(x))

reffe = ReferenceFE(lagrangian,Float64,4)
V = TestFESpace(gm,reffe;conformity=:H1,dirichlet_tags="boundary")
U = TrialFESpace(V,g)

uh = FEFunction(U, rand(num_free_dofs(U)))

∇(uh) # === Gridap.gradient(uh)
# this hits Gridap.CellData.get_data(uh) which is uh.cell_field.cell_field
# for a GenericCellField it would be only u.cell_field

cell_points = Gridap.CellData.get_cell_points(dΩ)
evaluate(uh, cell_points)

# For neural network cell field we cannot use Fill array, if if the nn_model is
# is the same, we have to a separate evaluation model for each cell based on
# parameters, the model is not partitionable like the linear combination one
# it would however be possible by using only destructure model but it is
# inefficient.
# Or anyways as model is recreated and assigned we can just have a ds_nn_model
# FillArray and vector of vector of params for each cell like how Gridap has
# and then create this temporary nn_model for particular set of coefficients
