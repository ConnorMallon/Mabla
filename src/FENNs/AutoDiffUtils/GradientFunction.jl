abstract type DiffTool <: MablaType end
abstract type ADTool <: DiffTool end
abstract type ManualDerivative <: DiffTool end

"""
This is aimed at the parameter gradient and not the spatial gradient,
have to think about if it is reusable there.

F - signature of object whose derivative we hold
D - signature of the DiffTool tool used
V - expected parameter container type, the floating point type can vary
"""
struct GradientFunction{D,G,F,V} <: MablaType
  grad!::G
  function GradientFunction(g!,f,sample_x,δ::DF) where DF <: DiffTool
    D = typeof(δ)
    G = typeof(g!)
    F = typeof(f)
    V = typeof(sample_x)
    new{D,G,F,V}(g!)
  end
end
