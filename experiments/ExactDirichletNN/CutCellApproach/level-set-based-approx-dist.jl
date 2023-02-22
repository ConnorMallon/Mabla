# The goal here is to costruct a discrete version of signed distance function
# using level sets available in GridapEmbedded.
# later we can write functions for converting from STL representation to
# level-sets so that this approach can be used

# looking at the LevelSetCuttersTests.jl
using Gridap
using GridapEmbedded
using Gridap.Geometry
using Gridap.ReferenceFEs
using GridapEmbedded.Interfaces
using GridapEmbedded.Interfaces: compute_bgcell_to_inoutcut
using GridapEmbedded.LevelSetCutters

R = 0.5
L = 0.5*R
p1 = Point(0.0,0.0)
geo1 = disk(R,x0=p1,name="disk1")
# seems to have a Binary tree inside with one leaf node, with details of bbox
# inside geo there is sort of squared signed distance function, negative inside
# and positive outside

# GridapEmbedded has functions for performing binary operations with
# the analytical geometries

p2 = p1 + Point(-L,L)
geo2 = disk(R,x0=p2,name="disk2")

geo3 = setdiff(geo1,geo2)
bbox = geo1.tree.data[3]
pmin = bbox.pmin
pmax = bbox.pmax
n = 10
model = CartesianDiscreteModel(pmin,pmax,(n,n))
cutter = LevelSetCutter()
cutgeo1 = cut(cutter,model,geo1)

# cut_sub_triangulation_with_boundary in CutTriangulations.jl
# is where the cutting is happening of the provided boundary model

# best to plot cutgeo
trian_geo1 = Triangulation(cutgeo1,PHYSICAL)
trian = Triangulation(model)
writevtk(trian,"bgtrian")
writevtk(trian_geo1,"cut_cell_trian")

# somehow the cut mesh is not symmetric
# and seems to prefer the x + y = 1 line for creating subcells to approximate
# the geometry, ofcourse this is on Cartesian meshes
# can we also use simplices for the background mesh

# we can also perform averaging based on distance, calculating distances is
# possibly hard thing to do, going to each point, the averaging can be such
# that it obeys directional derivative on the edge to 1 as many distance
# distance function computations do

# before that we have see if using a FE solution to build ansatz satisfying the
# Dirichlet boundary conditions performs well, standard FE solution is only
# C0 globally
