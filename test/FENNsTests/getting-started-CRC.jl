using Zygote
using ReverseDiff
using ChainRulesCore
using ChainRules
using ForwardDiff

#= There are few goals here:
- A way to have ChainRules used along with ReverseDiff and ForwardDiff,
  Zygote has already full support which Wei is making use of, so this effort
  will help us reconciling branches
- Gridap doesn't cannot out of the box be used with Zygote, especially as
  Zygote cannot handle Dict and IdDict (used in Gridap.DomainContribution)
- Gridap AD which Wei uses is based on cell-wise ForwardDiff, with full Chunk,
  which can be a bottle next for large number of parameters like in the case
  of neural networks.
- Can we add ReverseDiff support to Gridap.jl? For this we will need to
  add an extra option Gridap.gradient function which helps in taking parametric
  AD (currently using ForwardDiff)
=#
