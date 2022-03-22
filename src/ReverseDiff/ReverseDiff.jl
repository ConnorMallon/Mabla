module ReverseDiff


import Gridap
import Gridap: FEFunction, FESpace, TrialFESpace, assemble_vector, lazy_map, ⋅
import Gridap: num_free_dofs, num_dirichlet_dofs, num_cells, jacobian, get_array
import Gridap: get_cell_dof_ids, get_cell_dof_values
import Gridap.FESpaces: interpolate_everywhere!
import Gridap.Arrays: autodiff_array_jacobian
import Gridap.CellData: DomainContribution, add_contribution!, _point_to_cell!
import Gridap.CellData: Broadcasting, Reindex, make_inverse_table
import Gridap.Helpers: @check
import ChainRulesCore
import ChainRulesCore: Tangent, NoTangent

import FillArrays: Fill

<<<<<<< HEAD
include("ObsOperatorArgs.jl")
export ObsOperatorArgs
=======
include("ObservationOperatorArgs.jl")
export ObservationOperatorArgs
>>>>>>> add rrule for obs operator

include("ParameterizedFunctionArgs.jl")
export ParameterizedFunctionArgs

include("ResidualAssemblyArgs.jl")
export ResidualAssemblyArgs

include("ResidualCalculatorArgs.jl")
export ResidualCalculatorArgs

include("TrialFunctionArgs.jl")
export TrialFunctionArgs


end  # module
