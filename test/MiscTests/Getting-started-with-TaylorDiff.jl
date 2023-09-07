using TaylorDiff
using Flux
using LinearAlgebra

f(x) = sin(norm(x))

a = [0.0,0.0]
df = TaylorDiff.derivative(f,a,[1.0,0.0],Val(2))
