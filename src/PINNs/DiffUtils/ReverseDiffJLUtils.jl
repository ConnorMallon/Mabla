"""
  C - denotes true or false for compilation in ReverseDiff.jl
"""
struct ReverseDiffJL{C,I} <: ADTool
  function ReverseDiffJL(;compile::Bool = true, in_place::Bool = true)
    new{compile,in_place}()
  end
end

function GradientFunction(
  f,
  sample_x::AbstractArray,
  sample_output::Number,
  δ::ReverseDiffJL{true,true})

  tape = ReverseDiff.GradientTape(f, sample_x)
  compiled_tape = ReverseDiff.compile(tape)
  g! = function (G,x)
    ReverseDiff.gradient!(G, compiled_tape, x)
  end
  GradientFunction(g!,nothing,true,f,sample_x,sample_output,δ)
end

function GradientFunction(
  f,
  sample_x::AbstractArray,
  sample_output::Number,
  δ::ReverseDiffJL{false,true})

  g! = function (G,θ)
    ReverseDiff.gradient!(G, f, θ)
  end
  GradientFunction(g!,nothing,true,f,sample_x,sample_output,δ)
end

function GradientFunction(
  f,
  sample_x::AbstractArray,
  sample_output::Number,
  δ::ReverseDiffJL{true,false})

  tape = ReverseDiff.GradientTape(f, sample_x)
  compiled_tape = ReverseDiff.compile(tape)
  g! = function (x)
    ReverseDiff.gradient(compiled_tape, x)
  end
  GradientFunction(g!,nothing,false,f,sample_x,sample_output,δ)
end

function GradientFunction(
  f,
  sample_x::AbstractArray,
  sample_output::Number,
  δ::ReverseDiffJL{false,false})

  g! = function (x)
    ReverseDiff.gradient(f, x)
  end
  GradientFunction(g!,nothing,false,f,sample_x,sample_output,δ)
end
