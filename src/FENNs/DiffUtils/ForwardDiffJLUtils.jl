"""
  M - denotes the chunk size to be used in ForwardDiff.jl
  N - order of the derivative
  I - in-place version of ForwardDiff
"""
struct ForwardDiffJL{M,N,I} <: ADTool
  function ForwardDiffJL(chunk_size::Int = 1, order = 1; in_place::Bool = true)
    new{chunk_size, order, in_place}()
  end
end

chunk_size(∂::ForwardDiffJL{M}) where M = M

function GradientFunction(
  f,
  sample_x::AbstractArray,
  sample_output::Number,
  δ::ForwardDiffJL{M,1,false}) where {M}

  cfg = ForwardDiff.GradientConfig(f, sample_x, ForwardDiff.Chunk{M}())
  g!(x) = ForwardDiff.gradient(f, x, cfg)

  GradientFunction(g!,nothing,f,sample_x,sample_output,δ)
end

function GradientFunction(
  f,
  sample_p::Gridap.VectorValue,
  sample_output::Number,
  δ::ForwardDiffJL{M,1,false}) where {M}

  sample_x = get_array(sample_p)
  input_cache = deepcopy(sample_x)
  cfg = ForwardDiff.GradientConfig(f, sample_x, ForwardDiff.Chunk{f.in_dim}())
  g!(x) = VectorValue(ForwardDiff.gradient(f, x, cfg))

  GradientFunction(g!,input_cache,f,sample_p,sample_output,δ)
end

function GradientFunction(
  f,
  sample_x::AbstractArray,
  sample_output::Number,
  δ::ForwardDiffJL{M,1,true}) where {M}

  cfg = ForwardDiff.GradientConfig(f, sample_x, ForwardDiff.Chunk{f.in_dim}())
  g!(G,x) = ForwardDiff.gradient!(G, f, x, cfg)

  GradientFunction(g!,nothing,f,sample_x,sample_output,δ)
end

function GradientFunction(
  f,
  sample_p::Gridap.VectorValue,
  sample_output::Number,
  δ::ForwardDiffJL{M,1,true}) where {M}

  sample_x = get_array(sample_p)
  input_cache = deepcopy(sample_x)
  cfg = ForwardDiff.GradientConfig(f, sample_x, ForwardDiff.Chunk{f.in_dim}())
  g! = function (G, x)
    ForwardDiff.gradient!(G, f, x, cfg)
    VectorValue(G)
  end

  GradientFunction(g!,input_cache,f,sample_p,sample_output,δ)
end
