module ReverseDiff


import Gridap: FEFunction, FESpace, TrialFESpace, assemble_vector, lazy_map
import Gridap: get_cell_dof_values, num_free_dofs, num_dirichlet_dofs, num_cells
import Gridap: jacobian, get_array
import Gridap.FESpaces: interpolate_everywhere!
import Gridap.Arrays: autodiff_array_jacobian
import Gridap.CellData: DomainContribution, add_contribution!

import ChainRulesCore
import ChainRulesCore: Tangent, NoTangent

import FillArrays: Fill


include("ParamFunctionArgs.jl")
export ParamFunctionArgs

include("ResidualAssemblyArgs.jl")
export ResidualAssemblyArgs

include("ResidualCalculatorArgs.jl")
export ResidualCalculatorArgs

include("TrialFunctionArgs.jl")
export TrialFunctionArgs


end  # module
