module FEINNs

import Gridap, ChainRulesCore, Flux, ForwardDiff, Zygote, Optim
import GridapDistributed, PartitionedArrays, MPI, LinearAlgebra

import Gridap: FEFunction, FESpace, TrialFESpace, VectorValue
import Gridap: assemble_vector, assemble_matrix, lazy_map, solve!
import Gridap: num_free_dofs, num_dirichlet_dofs, num_cells, get_array
import Gridap: get_cell_dof_ids, get_cell_dof_values, get_triangulation
import Gridap: ∫, ∇, ∑, ⋅, ⊙, ×
import Gridap.Algebra: numerical_setup, numerical_setup!, symbolic_setup
import Gridap.Algebra: SymbolicSetup, NumericalSetup, LinearSolver, LUSolver
import Gridap.Arrays: return_cache, array_cache, getindex!, evaluate, evaluate!
import Gridap.CellData: _point_to_cell!, get_cell_points
import Gridap.CellData: make_inverse_table, _point_to_cell_cache, get_data
import Gridap.CellData: KDTreeSearch, Broadcasting, DomainContribution, Reindex
import Gridap.CellData: GenericCellField, CellField, Measure
import Gridap.FESpaces: SingleFieldFESpace, ZeroMeanFESpace, DirichletFESpace
import Gridap.FESpaces: FESpaceWithLinearConstraints, HomogeneousTrialFESpace
import Gridap.FESpaces: SparseMatrixAssembler, assemble_matrix_and_vector
import Gridap.FESpaces: assemble_vector!, collect_cell_matrix_and_vector
import Gridap.FESpaces: zero_free_values, get_free_dof_values, get_dirichlet_dof_values
import Gridap.FESpaces: get_fe_basis, get_trial_fe_basis
import Gridap.FESpaces: get_fe_dof_basis, get_vector_type, _DOF_to_dof
import Gridap.Fields: inverse_map
import Gridap.Geometry: get_cell_map
import Gridap.Helpers: @notimplemented, @abstractmethod, @unreachable
import Gridap.ReferenceFEs: LagrangianDofBasis, MomentBasedDofBasis
import Gridap.MultiField: MultiFieldFESpace, MultiFieldStyle
import Gridap.MultiField: StridedMultiFieldStyle, ConsecutiveMultiFieldStyle
import Gridap.MultiField: num_fields
import GridapDistributed: DistributedCellField, DistributedMultiFieldFEFunction
import GridapDistributed: DistributedFESpace, DistributedDiscreteModel
import GridapDistributed: DistributedMeasure
import GridapDistributed: DistributedSingleFieldFESpace, DistributedMultiFieldFESpace
import GridapDistributed: fetch_vector_ghost_values!, generate_gids, get_cell_gids
import GridapDistributed: local_views
import PartitionedArrays: PVector, MPIArray, DebugArray, LocalIndices
import PartitionedArrays: own_to_local, local_to_owner, own_to_owner, ghost_to_local
import PartitionedArrays: local_to_global, own_to_global, ghost_to_global
import PartitionedArrays: partition, i_am_main, own_values

import ChainRulesCore: Tangent, NoTangent, unthunk

import FillArrays: Fill

import Optimisers: Restructure

import SparseArrays: AbstractSparseMatrix, SparseMatrixCSC, sparse, spzeros, droptol!

import LinearAlgebra: Diagonal, mul!, norm1, norm2, norm_sqr

import Random: rand!


abstract type FEINNType end

function Base.show(io::IO, iv::FEINNType)
  print(io, typeof(iv).name.name, "()")
end

export norm1, norm2, norm_sqr

include("FEObservationOperators.jl")
export FEObservationOperator
export MultiFieldDataMisfitCalculator
export filter_observation_values

include("ImplicitInversors.jl")
export ImplicitInversor

include("ParamFuncFEInterpolators.jl")
export ParamFuncFEInterpolator
export MultiFieldParamFuncFEInterpolator
export CompositeParamFuncFEInterpolator

include("ResidualCalculators.jl")
export ResidualCalculator

include("PDEConstrainedLosses.jl")
export PDEConstrainedLoss
export get_state_function

include("utilities.jl")
export mpi_optimise!
export compute_l2_norm
export compute_l2_h1_norms
export compute_l2_hdiv_norms
export compute_l2_hcurl_norms
export compute_relative_l2_error
export compute_relative_l2_h1_errors
export compute_relative_l2_hdiv_errors
export compute_relative_l2_hcurl_errors
export cdf_gradient

end  # module
