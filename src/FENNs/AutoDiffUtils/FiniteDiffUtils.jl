abstract type FDTool <: DiffTool end

"""
  M - denotes the method (need to have a relevant supertype)
  N - order of the finite difference
"""
struct FiniteDifferencesJL{M,N} <: FDTool end
