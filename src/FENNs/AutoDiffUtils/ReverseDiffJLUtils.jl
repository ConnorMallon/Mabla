"""
  C - denotes true or false for compilation in ReverseDiff.jl
"""
struct ReverseDiffJL{C} <: ADTool
  function ReverseDiffJL(;compile::Bool=true)
    new{compile}()
  end
end

function GradientFunction(f, sample_x::AbstractArray, δ::ReverseDiffJL{true})
  tape = ReverseDiff.GradientTape(f, sample_x)
  compiled_tape = ReverseDiff.compile(tape)
  g! = function (G,θ)
    ReverseDiff.gradient!(G, compiled_tape, θ)
  end
  GradientFunction(g!,f,sample_x,δ)
end
