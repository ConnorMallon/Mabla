module Helpers

"""
Supertype of all Mabla.jl owned types.
"""
abstract type MablaType end

function Base.show(io::IO,object::MablaType)
  print(io,"$(nameof(typeof(object)))()")
end

export MablaType

end # module
