abstract type DiffTool <: MablaType end
abstract type ADTool <: DiffTool end

abstract type DerivativeFunction{M,N,O} <: MablaType end

"""
This is aimed at the parameter gradient and not the spatial gradient,
have to think about if it is reusable there.

The input_cache is used particularly for converting Gridap Point to Vector,
or else it is just `nothing`.
"""
struct GradientFunction{
  I,P,D<:DiffTool,G,F,V,W,M,N} <: DerivativeFunction{M,N,1}

  grad!::G
  input_cache::P

  function GradientFunction(
    g!,
    input_cache,
    in_place,
    f,
    sample_x,
    sample_output,
    δ::D) where D <: DiffTool

    G = typeof(g!)
    F = typeof(f)
    V = typeof(sample_x)
    W = typeof(sample_output)
    M = length(sample_x)
    N = length(sample_output)
    P = typeof(input_cache)

    new{in_place,P,D,G,F,V,W,M,N}(g!,input_cache)
  end
end

function (gf::GradientFunction{true,Nothing})(G, x)
  gf.grad!(G,x)
end

function (gf::GradientFunction{true})(G, x::Gridap.VectorValue)
  copyto!(gf.input_cache, x)
  gf.grad!(G, gf.input_cache)
end

function (gf::GradientFunction{false,Nothing})(x)
  gf.grad!(x)
end

function (gf::GradientFunction{false})(x::Gridap.VectorValue)
  copyto!(gf.input_cache, x)
  gf.grad!(gf.input_cache)
end

function GradientFunction(f,sample_x::AbstractArray,δ)
  sample_output = f(sample_x)
  GradientFunction(f,sample_x,sample_output,δ)
end

is_inplace_call(δ::DiffTool) = Gridap.Helpers.@abstractmethod
