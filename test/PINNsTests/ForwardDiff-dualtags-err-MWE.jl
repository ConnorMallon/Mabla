using ForwardDiff, Flux, LinearAlgebra
using FiniteDifferences # to check the correctness of the gradient
using Gridap, Mabla
using Zygote
using ReverseDiff

m = Chain(Dense(1,1,tanh), Dense(1,1))
θ,dsm = Flux.destructure(m)

function test_loss(θ)
  mfunc(x) = sum(dsm(θ)(x))
  x = [0.5,]
  norm(ForwardDiff.gradient(mfunc,x))
end

# following the strategy of Gridap Arrays Autodiff.jl
cfg = ForwardDiff.GradientConfig(nothing,θ,ForwardDiff.Chunk{4}())
cfg isa ForwardDiff.GradientConfig{Nothing}
function cfg_type(cfg::ForwardDiff.GradientConfig{T}) where T
  T
end
cfg_type(cfg)

xdual = cfg.duals
ForwardDiff.seed!(xdual, θ, cfg.seeds)

ydual = test_loss(xdual) # this the same place the error occurs for
# the TrainableModelCellField a(i_to_xdual)
result = similar(θ, ForwardDiff.valtype(ydual))

result = ForwardDiff.extract_gradient!(cfg_type(cfg),result,ydual)


#= The same error that we have in TrainableModelCellField

The only difference is it occurs much later due to the Lazy evaluation and as
the REPL points out this is cause of the error in that situation as well

ERROR: Cannot determine ordering of Dual tags ForwardDiff.Tag{var"#mfunc#11"{Vector{ForwardDiff.Dual{Nothing, Float32, 4}}}, Float64} and Nothing
Stacktrace:
  [1] ≺(a::Type, b::Type)
    @ ForwardDiff ~/.julia/packages/ForwardDiff/DHWMq/src/dual.jl:54
  [2] *
    @ ~/.julia/packages/ForwardDiff/DHWMq/src/dual.jl:140 [inlined]
  [3] generic_matvecmul!(C::Vector{Union{}}, tA::Char, A::Matrix{ForwardDiff.Dual{Nothing, Float32, 4}}, B::Vector{ForwardDiff.Dual{ForwardDiff.Tag{var"#mfunc#11"{Vector{ForwardDiff.Dual{Nothing, Float32, 4}}}, Float64}, Float64, 1}}, _add::LinearAlgebra.MulAddMul{true, true, Bool, Bool})
    @ LinearAlgebra ~/julia-src/julia-1.7.2/share/julia/stdlib/v1.7/LinearAlgebra/src/matmul.jl:759
  [4] mul!
    @ ~/julia-src/julia-1.7.2/share/julia/stdlib/v1.7/LinearAlgebra/src/matmul.jl:81 [inlined]
  [5] mul!
    @ ~/julia-src/julia-1.7.2/share/julia/stdlib/v1.7/LinearAlgebra/src/matmul.jl:275 [inlined]
  [6] *
    @ ~/julia-src/julia-1.7.2/share/julia/stdlib/v1.7/LinearAlgebra/src/matmul.jl:51 [inlined]
  [7] (::Dense{typeof(tanh), Matrix{ForwardDiff.Dual{Nothing, Float32, 4}}, Vector{ForwardDiff.Dual{Nothing, Float32, 4}}})(x::Vector{ForwardDiff.Dual{ForwardDiff.Tag{var"#mfunc#11"{Vector{ForwardDiff.Dual{Nothing, Float32, 4}}}, Float64}, Float64, 1}})
    @ Flux ~/.julia/packages/Flux/7nTyc/src/layers/basic.jl:158
  [8] applychain
    @ ~/.julia/packages/Flux/7nTyc/src/layers/basic.jl:47 [inlined]
  [9] (::Chain{Tuple{Dense{typeof(tanh), Matrix{ForwardDiff.Dual{Nothing, Float32, 4}}, Vector{ForwardDiff.Dual{Nothing, Float32, 4}}}, Dense{typeof(identity), Matrix{ForwardDiff.Dual{Nothing, Float32, 4}}, Vector{ForwardDiff.Dual{Nothing, Float32, 4}}}}})(x::Vector{ForwardDiff.Dual{ForwardDiff.Tag{var"#mfunc#11"{Vector{ForwardDiff.Dual{Nothing, Float32, 4}}}, Float64}, Float64, 1}})
    @ Flux ~/.julia/packages/Flux/7nTyc/src/layers/basic.jl:49
 [10] (::var"#mfunc#11"{Vector{ForwardDiff.Dual{Nothing, Float32, 4}}})(x::Vector{ForwardDiff.Dual{ForwardDiff.Tag{var"#mfunc#11"{Vector{ForwardDiff.Dual{Nothing, Float32, 4}}}, Float64}, Float64, 1}})
    @ Main ~/Documents/Special/PhD-learning-work-notes/Work/BadiaLab/Mabla.jl/test/PINNsTests/ForwardDiff-dualtags-err-MWE.jl:7
 [11] vector_mode_dual_eval!
    @ ~/.julia/packages/ForwardDiff/DHWMq/src/apiutils.jl:37 [inlined]
 [12] vector_mode_gradient(f::var"#mfunc#11"{Vector{ForwardDiff.Dual{Nothing, Float32, 4}}}, x::Vector{Float64}, cfg::ForwardDiff.GradientConfig{ForwardDiff.Tag{var"#mfunc#11"{Vector{ForwardDiff.Dual{Nothing, Float32, 4}}}, Float64}, Float64, 1, Vector{ForwardDiff.Dual{ForwardDiff.Tag{var"#mfunc#11"{Vector{ForwardDiff.Dual{Nothing, Float32, 4}}}, Float64}, Float64, 1}}})
    @ ForwardDiff ~/.julia/packages/ForwardDiff/DHWMq/src/gradient.jl:106
 [13] gradient(f::Function, x::Vector{Float64}, cfg::ForwardDiff.GradientConfig{ForwardDiff.Tag{var"#mfunc#11"{Vector{ForwardDiff.Dual{Nothing, Float32, 4}}}, Float64}, Float64, 1, Vector{ForwardDiff.Dual{ForwardDiff.Tag{var"#mfunc#11"{Vector{ForwardDiff.Dual{Nothing, Float32, 4}}}, Float64}, Float64, 1}}}, ::Val{true})
    @ ForwardDiff ~/.julia/packages/ForwardDiff/DHWMq/src/gradient.jl:19
 [14] gradient(f::Function, x::Vector{Float64}, cfg::ForwardDiff.GradientConfig{ForwardDiff.Tag{var"#mfunc#11"{Vector{ForwardDiff.Dual{Nothing, Float32, 4}}}, Float64}, Float64, 1, Vector{ForwardDiff.Dual{ForwardDiff.Tag{var"#mfunc#11"{Vector{ForwardDiff.Dual{Nothing, Float32, 4}}}, Float64}, Float64, 1}}}) (repeats 2 times)
    @ ForwardDiff ~/.julia/packages/ForwardDiff/DHWMq/src/gradient.jl:17
 [15] test_loss(θ::Vector{ForwardDiff.Dual{Nothing, Float32, 4}})
    @ Main ~/Documents/Special/PhD-learning-work-notes/Work/BadiaLab/Mabla.jl/test/PINNsTests/ForwardDiff-dualtags-err-MWE.jl:8
 [16] top-level scope
    @ ~/Documents/Special/PhD-learning-work-notes/Work/BadiaLab/Mabla.jl/test/PINNsTests/ForwardDiff-dualtags-err-MWE.jl:22
=#

# a simple fix, have a unique function to tag which is not used anywhere else

function special_unique()
  nothing
end

# repeat the strategy followed and test the result with usual
# ForwardDiff.gradient and also with FiniteDifferences.jl
p = reshape(x[i+1:i+length(p)], size(p))
# a special_unique tag
cfg = ForwardDiff.GradientConfig(special_unique,θ,ForwardDiff.Chunk{4}())
cfg isa ForwardDiff.GradientConfig{Nothing}

xdual = cfg.duals
ForwardDiff.seed!(xdual, θ, cfg.seeds)

ydual = test_loss(xdual) # this the same place the error occurs for
# the TrainableModelCellField a(i_to_xdual)
result = similar(θ, ForwardDiff.valtype(ydual))

result = ForwardDiff.extract_gradient!(cfg_type(cfg),result,ydual)

θ
ForwardDiff.gradient(test_loss,θ)

grad(central_fdm(10,1),test_loss,θ)[1]

# it is interesting that the values don't match

# testing the correctness of the above using a simple function
# works for below but somehow doesn't work in the above

testfunc(x) = norm(sin.(x))
x = rand(4)
cfg = ForwardDiff.GradientConfig(testfunc,x,ForwardDiff.Chunk{4}())
cfg isa ForwardDiff.GradientConfig{Nothing}

xdual = cfg.duals
ForwardDiff.seed!(xdual, x, cfg.seeds)

ydual = testfunc(xdual) # this the same place the error occurs for
# the TrainableModelCellField a(i_to_xdual)
result = similar(θ, ForwardDiff.valtype(ydual))

result = ForwardDiff.extract_gradient!(cfg_type(cfg),result,ydual)

ForwardDiff.gradient(testfunc,x)

# much more simpler case of the derivative to verify by hand

function simple_func(y)
  tmpfunc(x) = sum(x .* sin.(y))
  x = [-1.,0.,1.]
  sum(ForwardDiff.gradient(tmpfunc,x))
end

y = rand(3)
simple_func(y)

cfg_test = ForwardDiff.GradientConfig(nothing,y,ForwardDiff.Chunk{3}())
cfg_test isa ForwardDiff.GradientConfig{Nothing}
function cfg_type(cfg::ForwardDiff.GradientConfig{T}) where T
  T
end
cfg_type(cfg_test)

xdual = cfg_test.duals
ForwardDiff.seed!(xdual, y, cfg_test.seeds)

ydual = simple_func(xdual) # this the same place the error occurs for
# the TrainableModelCellField a(i_to_xdual)
result = similar(y, ForwardDiff.valtype(ydual))

result = ForwardDiff.extract_gradient!(cfg_type(cfg_test),result,ydual)

# running with a tag and checking the result with FiniteDifferences and
# also the derivatives by hand
# also an important thing here is having a chunk size not the same
# as the size of the input vector

cfg_tag = ForwardDiff.GradientConfig(special_unique,y,ForwardDiff.Chunk{1}())
cfg_tag isa ForwardDiff.GradientConfig{Nothing}
function cfg_type(cfg::ForwardDiff.GradientConfig{T}) where T
  T
end
cfg_type(cfg_tag)

xdual = cfg_tag.duals
ForwardDiff.seed!(xdual, y, cfg_tag.seeds)

ydual = simple_func(xdual) # this the same place the error occurs for
# the TrainableModelCellField a(i_to_xdual)
result = similar(y, ForwardDiff.valtype(ydual))

result = ForwardDiff.extract_gradient!(cfg_type(cfg_tag),result,ydual)
ForwardDiff.gradient(simple_func, y)
grad(central_fdm(10,1),simple_func,y)[1]
# exact by hand gradient is cos.(y)
cos.(y) # it matches with the above

#= *** Important for future, for now runs
restruction of @notimplementedif ForwardDiff.chunksize(cfg) != length(x)

Chunk size not equals to the size of input array fails with the
route Gridap has taken for AD in Autodiff.jl like we can see above
the gradient has only one term matching with this procedure

In our case the input vector i.e. the params of each cell FluxModel
can be of the order 100-1000 which can put lot of pressure on the
compiler may, and we ll have to check if it provides any advantage

Have to check what ForwardDiff is doing under the hood with respect
to generating tags and also in regarding AD itself when Chunk size
is not the same as the length of the input

ForwardDiff seems to use two modes one is the vector mode and the
other chunk mode gradients

Instead of the path following in Gridap, wecan may be directly use
ForwardDiff.Gradient as a lazy map for all mappings of contributions
after Reindex-ing

For final testing purposes, along with the above we can have a usual
Gridap FE calculation and also have an equivalent polynomial as a
Neural Network with the same basis polynomials and can check the
correctness for a simple functional involving grad and laplacian which
could be calculated by hand

Also an other thing is for single or double hidden layer NNs in 1D
and for 2D with single hidden layer, we can find write down the derivative
and gradient by hand and have it in the loss function and verify the
above calculations, this can be combined along with FiniteDifferences
verification so that there is no AD involved in the verification

read about meta programming and generated functions with regards to
generating a tag automatically when a nested derivative is called, before
that we can test if replacing `nothing` in the Gridap Autodiff.jl with
a dummy function can make it work. We can copt that file into this repos
and make changes and use these news functions in the code and check
=#

# trying the Gridap way for copy! of Zygote

m = Chain(Dense(1,1,tanh), Dense(1,1))
θ,dsm = Flux.destructure(m)
par = Flux.params(m)
copy!(par,2*θ)

function custom_copy!(ps::Params, x::AbstractVector)
  @assert length(x) == sum(length(p) for p in ps)
  i = 0
  for p in ps
    # p points to the arrays in ps, doing below makes it point else where
    # p = reshape(x[i+1:i+length(p)], size(p)) # just = is not changing par
    p .= reshape(x[i+1:i+length(p)], size(p)) # fails with duals due to in-place copy
    i += length(p)
  end
  ps
end

function simple_eval(θ)
  # copy!(par,θ) # doesn't work
  custom_copy!(par,θ)
  sum(m([Float32(0.1)]))
end

simple_eval(θ)
cfg_tag = ForwardDiff.GradientConfig(special_unique,θ,ForwardDiff.Chunk{4}())
xdual = cfg_tag.duals
ForwardDiff.seed!(xdual, θ, cfg_tag.seeds)

ydual = simple_eval(xdual)
result = similar(θ, ForwardDiff.valtype(ydual))

result = ForwardDiff.extract_gradient!(cfg_type(cfg_tag),result,ydual)
ForwardDiff.gradient(simple_eval,θ)
# it is wierd that the above results in zero gradient

ReverseDiff.gradient(simple_eval,θ)

x = rand(4)
function test_copy(x)
  # y = similar(x)
  # y .= x
  # y = x
  y = zeros(4)
  y = reshape(x, size(y))
  sum(sin.(y))
end

ForwardDiff.gradient(test_copy,x)

# _change_argument in FEAutodiff.jl creates a new CellField for evaluation
# we can just replace the dofs once the CellField is created with dual
# number compatibility. currently MemoArray has been disabled


@time x = par[1] # no memory allocated
x[1] = 2.0 # changes reflected, but this is in place
par[1]

y = 2*x
x = 0.4*y
par[1] # above is not reflected
par[1] = x # not possible
