module ReverseDiff


import Gridap
import Gridap: FEFunction, FESpace, TrialFESpace, assemble_vector, lazy_map, ⋅
import Gridap: num_free_dofs, num_dirichlet_dofs, num_cells, jacobian, get_array
import Gridap: get_cell_dof_ids, get_cell_dof_values, get_triangulation
import Gridap.FESpaces: interpolate_everywhere!, get_fe_space, get_fe_basis
import Gridap.Arrays: autodiff_array_jacobian, array_cache, getindex!, evaluate
import Gridap.CellData: DomainContribution, add_contribution!, _point_to_cell!
import Gridap.CellData: make_inverse_table, _point_to_cell_cache, get_data
import Gridap.CellData: KDTreeSearch, Broadcasting, Reindex
import Gridap.Fields: inverse_map
import Gridap.Geometry: get_cell_map
import Gridap.Helpers: @check
import ChainRulesCore
import ChainRulesCore: Tangent, NoTangent

import FillArrays: Fill

include("ObservationOperatorArgs.jl")
export ObservationOperatorArgs

include("ParameterizedFunctionArgs.jl")
export ParameterizedFunctionArgs

include("ResidualAssemblyArgs.jl")
export ResidualAssemblyArgs

include("ResidualCalculatorArgs.jl")
export ResidualCalculatorArgs

include("TrialFunctionArgs.jl")
export TrialFunctionArgs


end  # module
