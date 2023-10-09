module TrainableModelSpaces

using Gridap
using Mabla.Helpers: MablaType
using Mabla.DiffUtils
using Mabla.NNUtils
using Mabla.TrainableModelParamMaps
using Mabla.TrainableModelFields
using Mabla.TrainableModelCellFields
using Flux
using Lux
using FillArrays
import Gridap.CellData: CellField, get_data, get_triangulation, DomainStyle
import Gridap.FESpaces: num_free_dofs, FEFunction
import Gridap.FESpaces: get_free_dof_values, get_fe_space
import Gridap.FESpaces: scatter_free_and_dirichlet_values
import Gridap.Fields: evaluate, evaluate!, return_cache
import Mabla.TrainableModelFields: get_params_eltype

export ReferenceNNE
export GenericRefNNE
export GenericParametricSpace
export NNSpace
export GlobalNNSpace
export SingleFieldGlobalNNSpace
export SingleFieldPiecewiseNNSpace
export CellField
export num_free_dofs
export FEFunction
export NNCellField
export GenericCellNNField
export GlobalNNCellField
export NNFunction
export GlobalNNFunction
export SingleFieldGlobalNNFunction
export DomainStyle
export get_data
export get_params_eltype
export get_triangulation

include("ReferenceNNEs.jl")
include("GlobalNNSpaces.jl")
include("NNSpaces.jl")

end # module
