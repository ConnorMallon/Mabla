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
import Gridap.CellData: CellField
import Gridap.FESpaces: num_free_dofs, FEFunction
import Gridap.FESpaces: scatter_free_and_dirichlet_values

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

include("ReferenceNNEs.jl")
include("GlobalNNSpaces.jl")
include("NNSpaces.jl")

end # module
