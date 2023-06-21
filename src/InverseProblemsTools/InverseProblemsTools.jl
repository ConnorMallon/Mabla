module InverseProblemsTools

import Gridap, ChainRulesCore, Flux, ForwardDiff, Zygote

import Gridap: FEFunction, FESpace, TrialFESpace, VectorValue, MultiFieldFESpace
import Gridap: assemble_vector, assemble_matrix, lazy_map, ⋅, solve!
import Gridap: num_free_dofs, num_dirichlet_dofs, num_cells, get_array
import Gridap: get_cell_dof_ids, get_cell_dof_values, get_triangulation
import Gridap.Algebra: numerical_setup, numerical_setup!, symbolic_setup
import Gridap.Algebra: SymbolicSetup, NumericalSetup, LinearSolver, LUSolver
import Gridap.FESpaces: SparseMatrixAssembler, assemble_matrix_and_vector
import Gridap.FESpaces: assemble_vector!, collect_cell_matrix_and_vector
import Gridap.FESpaces: _compute_cell_ids, _cell_vals, scatter_free_and_dirichlet_values
import Gridap.FESpaces: DirichletFESpace, ConstraintStyle, zero_dirichlet_values
import Gridap.FESpaces: get_free_dof_values, get_dirichlet_dof_values
import Gridap.FESpaces: get_fe_space, get_fe_basis, get_trial_fe_basis, get_fe_dof_basis, get_vector_type
import Gridap.Arrays: return_cache, array_cache, getindex!, evaluate, evaluate!
import Gridap.Arrays: autodiff_array_jacobian, CachedArray
import Gridap.CellData: get_contribution, add_contribution!, _point_to_cell!
import Gridap.CellData: make_inverse_table, _point_to_cell_cache, get_data, get_domains
import Gridap.CellData: KDTreeSearch, Broadcasting, DomainContribution, Reindex
import Gridap.CellData: GenericCellField, CellField, get_cell_points
import Gridap.Fields: inverse_map
import Gridap.Geometry: get_cell_map
import Gridap.ReferenceFEs: ReferenceFEName, Lagrangian, RaviartThomas, Nedelec
import Gridap.MultiField: DensifyInnerMostBlockLevelMap, MultiFieldFEFunction
import Gridap.MultiField: MultiFieldCellField, ConsecutiveMultiFieldStyle
import Gridap.MultiField: StridedMultiFieldStyle, MultiFieldStyle
import Gridap.Helpers: @notimplemented

import ChainRulesCore: Tangent, NoTangent

import FillArrays: Fill

import Optimisers: Restructure

import ForwardDiff: JacobianConfig, Chunk

import SparseArrays: AbstractSparseMatrix, SparseMatrixCSC, sparse, spzeros

import LinearAlgebra: Diagonal, I, mul!

import Random: rand, rand!


include("FEObservationOperators.jl")
export FEObservationOperator

include("ParamFuncFEInterpolators.jl")
export ParamFuncFEInterpolator
export SingleFieldParamFuncFEInterpolator
export MultiFieldParamFuncFEInterpolator
export CompositeParamFuncFEInterpolator

include("ResidualCalculators.jl")
export ResidualCalculator
export AffineResidualCalculator
export ForwardAffineResidualCalculator

include("ImplicitInversors.jl")
export ImplicitInversor

include("PDEConstrainedLosses.jl")
export PDEConstrainedLoss
export LinearPDEConstrainedLoss

end  # module
