#1. Generate collocation points. Training and residual points.
#2. Define the objective/loss function. For evaluating the residual of the PDE,
#   we are going to need strong differential operators. gradient, laplacian, divergence,
#   etc. In particular, when applied to a neural network model.
#3. Compute the gradient of the objective function with respect to parameters.
#4. Compute integrals where the expression in the integrand is a composition of neural networks.

#1.

# We want to leverage Gridap. The features provided by DiscreteModel. It provides a
# polynomial approximation of the boundary of the domain, and classifies the different
# objects in the boundary using identifiers.

using Gridap

domain= (0,10,0,10)
cells = (4,4)
model = ReadCartensianModelFromFile(domain,cells)

# The domain and its boundary are split into geometrical primitives/entities
# which are given a unique identifier
# If you have a box, then the vertices, edges, and facets of the boundary of the
# box, and the volume would be geometrical entities

### FACE LABELING ###
face_labeling = get_face_labeling(model) # model.face_labeling

# Mapping among faces (identifiers) and geometrical entities (identifiers)
face_labeling.d_to_dface_to_entity[1]
face_labeling.d_to_dface_to_entity[2][4]
face_labeling.d_to_dface_to_entity[3]

# Mapping among tags and entities
face_labeling.tag_to_entities
face_labeling.tag_to_name

# Mapping among tags and names
face_labeling.tag_to_name

### TOPOLOGY ### (relationships among faces, i.e., composition and adjacency)
topology=Gridap.Geometry.get_grid_topology(model)

# Adjacency matrix
# "Cells around edges"
topology.n_m_to_nface_to_mfaces[2,3]
# "Vertices of each cell"
topology.n_m_to_nface_to_mfaces[3,1]
# "Vertices of each edge"
topology.n_m_to_nface_to_mfaces[2,1][4]

### GEOMETRY ###

grid=get_grid(model)
node_coordinates=Gridap.Geometry.get_node_coordinates(grid)
get_cell_coordinates(grid)
fe_map=get_cell_map(grid)

# Domain: Vector of numbers
# Range : Vector of numbers, BUT squared
struct SquareMap <: Gridap.Fields.Map
end

function Gridap.Arrays.return_cache(M::SquareMap, a::Vector{T}) where T<:Number
  Gridap.Arrays.CachedArray(a)
end

function Gridap.Arrays.evaluate!(cache,M::SquareMap,a::Vector{T}) where T <: Number
  Gridap.Arrays.setsize!(cache,size(a))
  cache.array .= a .* a
  cache.array
end

sm=SquareMap()
@time evaluate(sm,[1,2,3])
cache=Gridap.Arrays.return_cache(sm,Vector{Int64}(undef,3))
a=[1,2,3]
@time evaluate!(cache,sm,a)
b=[3,2,3]
@time evaluate!(cache,sm,a)
c=[7,2,3]
@time evaluate!(cache,sm,a)
d=[1,2,3,4]
@time evaluate!(cache,sm,d)
e=[45,2,3,4]
@time evaluate!(cache,sm,d)

numbers = [ [1,2,3,4] for i=1:100 ]



@allocated map(sm,numbers)[3]

function g(X)
  X=lazy_map(sm,numbers)
  sum=0
  for i=1:length(X)
    Xi=X[i] ### sm(X[i]) ###
    for j in Xi
      sum=sum+j
    end
  end
  return sum
end

function g_opt(X)
  cache=array_cache(X) # cache has inside the cache of SquareMap
  sum=0
  for i=1:length(X)
    Xi=getindex!(cache,X,i)   # X[i] === getindex(X,i)
    for j in Xi
      sum=sum+j
    end
  end
  return sum
end

@allocated g(numbers)
@allocated g_opt(numbers)

# Given a cell-wise array of finite element mappings
# among reference cell and physical cells, let us
# evaluate, at each cell, that map in a set of points
# in reference space

# Map -> evaluate
#     -> cell array of fields
#     -> cell array of array of points
cw_fe_map=get_cell_map(grid)

function training_points_in_ref_space()
   [Point(rand(),rand()) for i=1:4]
end

using FillArrays

cw_collocation_points=Fill(training_points_in_ref_space(),num_cells(grid))
lazy_map(evaluate,cw_fe_map,cw_collocation_points)[16]
