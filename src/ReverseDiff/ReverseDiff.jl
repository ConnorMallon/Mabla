module ReverseDiff


import Gridap
import Gridap: FEFunction, FESpace, TrialFESpace, VectorValue
import Gridap: assemble_vector, lazy_map, ⋅
import Gridap: num_free_dofs, num_dirichlet_dofs, num_cells, jacobian, get_array
import Gridap: get_cell_dof_ids, get_cell_dof_values, get_triangulation
import Gridap.FESpaces: DirichletFESpace, gather_free_and_dirichlet_values!
import Gridap.FESpaces: _compute_cell_ids, _cell_vals, get_fe_space, get_fe_basis
import Gridap.Arrays: autodiff_array_jacobian, array_cache, getindex!, evaluate
import Gridap.CellData: DomainContribution, add_contribution!, _point_to_cell!
import Gridap.CellData: make_inverse_table, _point_to_cell_cache, get_data
import Gridap.CellData: KDTreeSearch, Broadcasting, Reindex, get_domains
import Gridap.Fields: inverse_map
import Gridap.Geometry: get_cell_map
import ChainRulesCore
import ChainRulesCore: Tangent, NoTangent

import FillArrays: Fill

include("FEFunctionInstantiator.jl")
export FEFunctionInstantiator

include("FEObservationOperator.jl")
export FEObservationOperator

include("ParamFunctionInterpolator.jl")
export ParamFunctionInterpolator

include("ResidualAssembler.jl")
export ResidualAssembler

include("ResidualCalculator.jl")
export ResidualCalculator


end  # module
