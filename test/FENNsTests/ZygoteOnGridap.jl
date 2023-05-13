using Zygote, Gridap
import Base: size

model = CartesianDiscreteModel((0,1,0,1),(4,4))
Ω = Triangulation(model)

u(x) = sin(π*x[1])*sin(π*x[2])

order = 2
reffe = ReferenceFE(lagrangian,Float64,order)
V = TestFESpace(model,reffe,conformity=:H1,dirichlet_tags="boundary")
U = TrialFESpace(V,u)

uh = FEFunction(U, rand(num_free_dofs(U)))

degree = order*2
dΩ = Measure(Ω,degree)

Γ = BoundaryTriangulation(model)
dΓ = Measure(Γ,degree)

n = num_free_dofs(U)

function test_loss(θ)
  uh = FEFunction(U,θ)
  dc = ∫(uh*uh)*dΩ
  sum(dc)
end

function test_complex_loss(θ)
  uh = FEFunction(U,θ)
  dc = ∫(∇(uh)⋅∇(uh))*dΩ
  sum(dc)
end

function just_func_eval(θ)
  # normal function eval cannot ADed as there is search involved
  uh = FEFunction(U,θ)
  uh(Point(0.1,0.2))
end

Base.size(v::Union{Base.KeySet,Base.ValueIterator}) = (length(v.dict),)
# this is not enough it also ask's for the adjoint
# ERROR: Need an adjoint for constructor Base.ValueIterator

test_loss(rand(n))
test_loss(zeros(n))

θ = rand(n)

grad = Zygote.gradient(test_loss,θ) # doesn't work, have to debug!
grad = Zygote.gradient(test_complex_loss, θ)

# reproducing the above error with a minimum failing example :)
# MFE of size(Base.ValueIterator)
function mfe(x::Vector)
  y = x.^2
  collection = Dict("copy"=> x, "squares" => y)
  sum(map(sum,values(collection)))
end

grad = Zygote.gradient(mfe,θ)

# reaching where the error exatcly occurs and what we need to provide to fix
collection = Dict("copy"=> θ, "squares" => θ.^2)
v = values(collection)
typeof(v)
length(v) # works
size(v)

function possible_workaround(x::Vector)
  y = x.^2
  collection = Dict("copy"=> x, "squares" => y)
  v = vcat(values(collection)...)
  sum(v)
end

x = rand(3)
grad = Zygote.gradient(possible_workaround, x)
# even this requires an adjoint


# MFE to report
function mfe1(x::Vector)
  y = x.^2
  collection = Dict(:a => x, :b => y)
  sum(map(sum,values(collection)))
end

function mfe2(x::Vector)
  y = x.^2
  collection = Dict(:a => x, :b => y)
  v = vcat(values(collection)...)
  sum(v)
end

function mwe(x::Vector)
  y = x.^2
  collection = Dict(:a => x, :b => y)
  s = zero(eltype(x))
  for k in keys(collection)
    s += sum(collection[k])
  end
  s
end

# doesn't work, results in same errors as the above
function mwe2(x::Vector)
  y = x.^2
  collection = Dict(:a => x, :b => y)
  svec = map(t -> zero(eltype(t)), values(collection))
  count = 0
  for k in keys(collection)
    count += 1
    svec[count] = sum(collection[k])
  end
  sum(svec)
end

# this works :) somehow - don't know why [serendepity]
# probably this is natural to how sum works and transfering type info
function mwe3(x::Vector)
  y = x.^2
  collection = Dict(:a => x, :b => y)
  s = zero(first(values(collection))[1])
  for k in keys(collection)
    @inbounds s += sum(collection[k])
  end
  s
end

# but this doesn't :|
function mwe4(x::Vector)
  y = x.^2
  collection = Dict(:a => x, :b => y)
  s = zero(first(collection.vals)[1])
  for k in keys(collection)
    s += sum(collection[k])
  end
  s
end

function mwe5(x::Vector)
  y = x.^2
  collection = Dict(:a => x, :b => y)
  s = zero(first(collection.vals[1]))
  for k in keys(collection)
    s += sum(collection[k])
  end
  s
end

# Base.size(v::Union{Base.KeySet,Base.ValueIterator}) = (length(v.dict),)

# Zygote.gradient(mfe1,x)
# Zygote.gradient(mfe2,x)
# Zygote.gradient(mwe,x)


grad = Zygote.gradient(test_loss,θ)
grad = Zygote.gradient(test_complex_loss, θ)

# this is after updating the sum(::DomainContribution) function
#= seems hopeless, this is due to IdDict :| it has ccall inside

ERROR: Can't differentiate foreigncall expression $(Expr(:foreigncall, :(:jl_eqtable_nextind), UInt64, svec(Any, UInt64), 0, :(:ccall), %2, %5, %4)).
You might want to check the Zygote limitations documentation.
https://fluxml.ai/Zygote.jl/latest/limitations
=#

# https://github.com/JuliaLang/julia/blob/master/base/iddict.jl
# https://github.com/FluxML/Flux.jl/issues/1338
# https://github.com/JuliaLang/julia/blob/master/base/iddict.jl#L143
# DomainContribution use IdDict, due to usage in LazyArray I think
# is to implement optimizations



# the above issue persists even when sum(::DomainContribution) is updated
# but it resolves the issues with Base.ValueIterator
# https://github.com/FluxML/Zygote.jl/issues/1421

# Base.sum(a::DomainContribution) = sum(map(sum,values(a.dict)))

# function Base.sum(a::DomainContribution)
#   s = zero(first(values(a.dict))[1])
#   for k in keys(a.dict)
#     s += sum(a.dict[k])
#   end
#   s
# end

# construct an MFE and submit an issue
