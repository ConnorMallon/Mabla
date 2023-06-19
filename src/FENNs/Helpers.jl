# module Helpers

"""
Supertype of Mabla owned types, to replicate what Gridap.jl does.
"""
abstract type MablaType end

function Base.show(io::IO,object::MablaType)
  print(io,"$(nameof(typeof(object)))()")
end

export MablaType

# end # module
