module InverseProblemsTools

import Gridap, ChainRulesCore, Flux, ForwardDiff, Zygote

import Gridap: FEFunction, FESpace, TrialFESpace, VectorValue
import Gridap: assemble_vector, assemble_matrix, lazy_map, ⋅, solve!
import Gridap: num_free_dofs, num_dirichlet_dofs, num_cells, get_array
import Gridap: get_cell_dof_ids, get_cell_dof_values, get_triangulation
import Gridap.Algebra: numerical_setup, numerical_setup!, symbolic_setup
import Gridap.Algebra: SymbolicSetup, NumericalSetup, LinearSolver, LUSolver
import Gridap.Arrays: return_cache, array_cache, getindex!, evaluate, evaluate!
import Gridap.CellData: _point_to_cell!, get_cell_points
import Gridap.CellData: make_inverse_table, _point_to_cell_cache, get_data
import Gridap.CellData: KDTreeSearch, Broadcasting, DomainContribution, Reindex
import Gridap.CellData: GenericCellField, CellField
import Gridap.FESpaces: SingleFieldFESpace, ZeroMeanFESpace
import Gridap.FESpaces: SparseMatrixAssembler, assemble_matrix_and_vector
import Gridap.FESpaces: assemble_vector!, collect_cell_matrix_and_vector
import Gridap.FESpaces: zero_free_values, get_free_dof_values, get_dirichlet_dof_values
import Gridap.FESpaces: get_fe_basis, get_trial_fe_basis
import Gridap.FESpaces: get_fe_dof_basis, get_vector_type
import Gridap.Fields: inverse_map
import Gridap.Geometry: get_cell_map
import Gridap.Helpers: @notimplemented
import Gridap.ReferenceFEs: LagrangianDofBasis, MomentBasedDofBasis
import Gridap.MultiField: MultiFieldFESpace, MultiFieldStyle
import Gridap.MultiField: StridedMultiFieldStyle, ConsecutiveMultiFieldStyle

import ChainRulesCore: Tangent, NoTangent

import FillArrays: Fill

import Optimisers: Restructure

import SparseArrays: AbstractSparseMatrix, SparseMatrixCSC, sparse, spzeros

import LinearAlgebra: Diagonal, mul!

import Random: rand!


abstract type InverseProblemsToolType end

function Base.show(io::IO, iv::InverseProblemsToolType)
  println(io, typeof(iv).name.name, "()")
end


include("FEObservationOperators.jl")
export FEObservationOperator
export filter_observation_values

include("ParamFuncFEInterpolators.jl")
export ParamFuncFEInterpolator
export MultiFieldParamFuncFEInterpolator
export CompositeParamFuncFEInterpolator

include("ResidualCalculators.jl")
export ResidualCalculator

include("ImplicitInversors.jl")
export ImplicitInversor

include("PDEConstrainedLosses.jl")
export PDEConstrainedLoss
export get_state_function

end  # module
