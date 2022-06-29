# module TrainableModelCellFieldsTests

using Gridap
using Flux
using Mabla
using FillArrays
using ForwardDiff
using ReverseDiff
using Plots
using LaTeXStrings

function run_func_approx()

  function u(x)
    sin(10*x[1])
  end

  # square wave
  # function u(x)
  #   if x[1] < 1.0/3
  #     return 0.0
  #   elseif x[1] > 2.0/3
  #     return 0.0
  #   else
  #     return 1.0
  #   end
  # end

  model = CartesianDiscreteModel((0.,1.), (5,))
  Ω     = Triangulation(model)
  dΩ    = Measure(Ω,20)
  input_size         = num_dims(model)
  num_hidden_layers  = 2
  neurons_x_layer    = [10,10,1]
  activation_x_layer = [tanh,tanh,identity]
  # activation_x_layer = [relu,relu,identity]
  function single_cell_NNmodel()
    arch=[]
    arch=push!(arch,Dense(input_size,
                neurons_x_layer[1],
                activation_x_layer[1]))
    for j=2:num_hidden_layers+1
      push!(arch,Dense(neurons_x_layer[j-1],
                      neurons_x_layer[j],
                      activation_x_layer[j]))
    end
    NNmodel = f64(Chain(arch...))
  end

  cell_array=collect(lazy_map(FluxModel,[single_cell_NNmodel() for i=1:num_cells(model)]))
  uh = TrainableModelCellField(cell_array,Ω,ReferenceDomain())
  # grad_uh=Gridap.gradient(uh)
  # x=get_cell_points(dΩ.quad)
  # grad_uh_x=grad_uh(x)

  # Mabla.update_models!(uh,rand(length(uh.θ)))
  # println(Flux.params(uh.cell_field[1].nn_model))
  # grad_uh=Gridap.gradient(uh)
  # x=get_cell_points(dΩ.quad)
  # grad_uh_x=grad_uh(x)

  f(uh)=∫((u-uh)*(u-uh))*dΩ
  # f(uh)=∫((uh)*(uh))dΩ
  # fuh=f(uh)
  # grad_fuh=Gridap.gradient(f,uh)
  # grad_fuh_arr=get_array(grad_fuh)

  function loss(uh)
    fuh = f(uh)
    sum(get_array(fuh))
  end

  function grad_loss!(grad_θ, uh)
    grad_fuh = get_array(Gridap.gradient(f,uh))
    s = 1
    cache = array_cache(grad_fuh)
    for cell = 1:length(grad_fuh)
      grad_fuh_cell = getindex!(cache, grad_fuh, cell)
      e = s + length(grad_fuh_cell) - 1
      view(grad_θ,s:e) .= grad_fuh_cell
      s = e + 1
    end
    return grad_θ
  end

  gradθ = similar(uh.θ)
  gradθ = grad_loss!(gradθ, uh)

  loss(uh)

  # TO DO: have to start using GalacticOptim and ParametersScheduler
  # for atleast the Flux optimisers
  function optimize!(uh)
    num_epochs = 4_000
    opt = ADAM(0.01)

    history_loss = zeros(Float64, num_epochs + 1)
    θ = uh.θ
    gradθ = similar(θ)

    history_loss[1] = sqrt(loss(uh))
    println("Strong residual start (", 0, "): ", history_loss[1])

    for i in 1:num_epochs
      if(i == 1500) opt = ADAM(0.001) end
      if(i == 3000) opt = ADAM(0.0003) end

      grad_loss!(gradθ, uh)
      Flux.Optimise.update!(opt, θ, gradθ)
      Mabla.update_models!(uh, θ)
      history_loss[i+1] = sqrt(loss(uh))
      println("Strong residual after epoch (", i, "): ", history_loss[i+1])

      if history_loss[i+1] < 1e-5
        num_epochs = i
        break
      end
    end

    return θ, history_loss, num_epochs
  end

  θ, history, epochs_used = optimize!(uh)
  Mabla.update_models!(uh,θ)
  grid = collect(0.0:0.001:1.0)
  mesh = Point.(grid)
  y_nn = uh.(mesh) # this goning through interpolaton and works
  y_exact = u.(mesh)

  plot_font = "Computer Modern"
    default(
      fontfamily=plot_font,
      linewidth=2,
      framestyle=:box,
      label=nothing,
      grid=false,
      legend=:outertopright # to put the legend outside the plot
    )

  fig1 = plot(xlabel=L"x", ylabel=L"f")
  plot!(fig1, grid, y_exact, label=L"\mathrm{exact}")
  plot!(fig1, grid, y_nn, label=L"\mathrm{NN}") # , linestyle=:auto)

  fig2 = plot(xlabel="epochs", ylabel="loss", xaxis=:log, yaxis=:log)
  plot!(fig2, 1:epochs_used+1, history[1:epochs_used+1], legend=false)

  display(fig1)
  display(fig2)

  # savefig(fig, "plot_test.pdf")
end
  # Good to have all the model roughly same initialization so that
  # the weights and biases are not such that the node contributions
  # are far outside the reference cell

function run_pinn()
  function u(x)
    -100*sin(10*x[1])
  end

  function f(x)
    sin(10*x[1])
  end

  # square wave
  # function f(x)
  #   if x[1] < 1.0/3
  #     return 0.0
  #   elseif x[1] > 2.0/3
  #     return 0.0
  #   else
  #     return 1.0
  #   end
  # end

  model = CartesianDiscreteModel((0.,1.), (2,))
  Ω     = Triangulation(model)
  dΩ    = Measure(Ω, 100)
  Γ     = BoundaryTriangulation(Ω)
  dΓ    = Measure(Γ, 1)
  input_size         = num_dims(model)
  num_hidden_layers  = 2
  neurons_x_layer    = [10,10,1]
  activation_x_layer = [tanh,tanh,identity]
  # activation_x_layer = [relu,relu,identity]
  function single_cell_NNmodel()
    arch=[]
    arch=push!(arch,Dense(input_size,
                neurons_x_layer[1],
                activation_x_layer[1]))
    for j=2:num_hidden_layers+1
      push!(arch,Dense(neurons_x_layer[j-1],
                      neurons_x_layer[j],
                      activation_x_layer[j]))
    end
    NNmodel = f64(Chain(arch...))
  end

  cell_array=collect(lazy_map(FluxModel,[single_cell_NNmodel() for i=1:num_cells(model)]))
  uh = TrainableModelCellField(cell_array,Ω,ReferenceDomain())
  Gridap.laplacian(uh)(Point(0.1))

  # grad_uh=Gridap.gradient(uh)
  # x=get_cell_points(dΩ.quad)
  # grad_uh_x=grad_uh(x)

  # Mabla.update_models!(uh,rand(length(uh.θ)))
  # println(Flux.params(uh.cell_field[1].nn_model))
  # grad_uh=Gridap.gradient(uh)
  # x=get_cell_points(dΩ.quad)
  # grad_uh_x=grad_uh(x)

  w1, w2 = (1.0,1.0)

  # ERROR: MethodError: no method matching *(::Float64, ::Gridap.CellData.Integrand) - fixed usage
  #=
  ERROR: MethodError: no method matching +(::Gridap.CellData.Integrand)
  Closest candidates are:
    +(::P, ::ChainRulesCore.Tangent{P}) where P at ~/.julia/packages/ChainRulesCore/RbX5a/src/tangent_arithmetic.jl:133
    +(::Any, ::ChainRulesCore.AbstractThunk) at ~/.julia/packages/ChainRulesCore/RbX5a/src/tangent_arithmetic.jl:123
    +(::Any, ::ChainRulesCore.ZeroTangent) at ~/.julia/packages/ChainRulesCore/RbX5a/src/tangent_arithmetic.jl:100
  =#
  # we can try to split them for now

  function r_Ω(uh)
    tmp = (f + Gridap.laplacian(uh))
    ∫(w1*tmp*tmp)*dΩ
  end

  function r_Γ(uh)
    ∫(w2*(u-uh)*(u-uh))*dΓ
  end

  r(uh) = r_Γ(uh) + r_Ω(uh)

  # f(uh)=∫((uh)*(uh))dΩ
  # fuh=f(uh)
  # grad_fuh=Gridap.gradient(f,uh)
  # grad_fuh_arr=get_array(grad_fuh)

  function loss(uh)
    sum(r_Ω(uh)) + sum(r_Γ(uh))
  end

  function grad_loss!(grad_θ, uh)
    grad_ruh = Gridap.CellData.get_contribution(Gridap.gradient(r,uh))
    s = 1
    cache = array_cache(grad_ruh)
    for cell = 1:length(grad_ruh)
      grad_ruh_cell = getindex!(cache, grad_ruh, cell)
      e = s + length(grad_ruh_cell) - 1
      view(grad_θ,s:e) .= grad_ruh_cell
      s = e + 1
    end
    return grad_θ
  end

  #=
  function grad_loss!(grad_θ, uh)
    grad_θ .= zero(eltype(grad_θ))
    grad_r_uh=Gridap.gradient(r,uh)
    for trian in get_domains(grad_r_uh)
       cell_ids=_compute_cell_ids(uh,trian)
       grad_ruh=get_contribution(grad_r_uh,trian)
       cache = array_cache(grad_ruh)
       for i in 1:lenngth(grad_ruh)
          grad_ruh_cell = getindex!(cache, grad_ruh, i)
          # Calculate s, e from cell_ids[i] (TO-DO)
          view(grad_θ,s:e) .+= grad_ruh_cell
       end
    end
    return grad_θ
  end
  =#

  gradθ = similar(uh.θ)
  gradθ = grad_loss!(gradθ, uh)

  loss(uh)

  function optimize!(uh)
    num_epochs = 2_000
    opt = ADAM(0.001)

    history_loss = zeros(Float64, num_epochs + 1)
    θ = uh.θ
    gradθ = similar(θ)

    history_loss[1] = sqrt(loss(uh))
    println("Strong residual start (", 0, "): ", history_loss[1])

    for i in 1:num_epochs
      # if(i == 100)  opt = ADAM(0.01) end
      # if(i == 300)  opt = ADAM(0.003) end
      # if(i == 700) opt = ADAM(0.001) end
      # if(i == 3000) opt = ADAM(0.0003) end
      # if(i == 4000) opt = ADAM(0.0001) end

      grad_loss!(gradθ, uh)
      Flux.Optimise.update!(opt, θ, gradθ)
      Mabla.update_models!(uh, θ)
      history_loss[i+1] = sqrt(loss(uh))
      println("Strong residual after epoch (", i, "): ", history_loss[i+1])

      if history_loss[i+1] < 5.0e-5
        num_epochs = i
        break
      end
    end

    return θ, history_loss, num_epochs
  end

  θ, history, epochs_used = optimize!(uh)
  Mabla.update_models!(uh,θ)
  grid = collect(0.0:0.001:1.0)
  mesh = Point.(grid)
  y_nn = uh.(mesh) # this goning through interpolaton and works
  y_exact = f.(mesh)

  plot_font = "Computer Modern"
    default(
      fontfamily=plot_font,
      linewidth=2,
      framestyle=:box,
      label=nothing,
      grid=false,
      legend=:outertopright # to put the legend outside the plot
    )

  fig1 = plot(xlabel=L"x", ylabel=L"f")
  plot!(fig1, grid, y_exact, label=L"\mathrm{exact}")
  plot!(fig1, grid, y_nn, label=L"\mathrm{NN}") # , linestyle=:auto)

  fig2 = plot(xlabel="epochs", ylabel="loss", xaxis=:log, yaxis=:log)
  plot!(fig2, 1:epochs_used+1, history[1:epochs_used+1], legend=false)

  display(fig1)
  display(fig2)
end

function learn_FE_solution() # or dG solution

end


model = CartesianDiscreteModel((0.,1.),(5,))
m = f64(Chain(Dense(1,5,tanh), Dense(5,5,tanh), Dense(5,1)))
cell_array = collect(lazy_map(FluxModel,[m for i in 1:num_cells(model)]))
Ω = Triangulation(model)
Γ = BoundaryTriangulation(model)
Λ = SkeletonTriangulation(model)
dΩ = Measure(Ω,5)
dΓ = Measure(Γ,2)
dΛ = Measure(Λ,4)
uh = TrainableModelCellField(cell_array,Ω,ReferenceDomain())
θ = uh.θ


f(uh) = ∫(∇(uh)⋅∇(uh))*dΩ + ∫(uh*uh)*dΓ + ∫(jump(uh))*dΛ
∇(uh)
# ∇(uh)(Point(0.1,0.2)) # doesn't work
function loss(θ)
  Mabla.update_models!(uh,θ)
  sum(f(uh))
end

loss(θ)
cfg = ForwardDiff.GradientConfig(loss,θ,ForwardDiff.Chunk{46}())
gradloss = ForwardDiff.gradient(loss,θ,cfg) # can put big chunk size and compare
#= Fixed in Gridap on the latest commit?
Cannot determine ordering of Dual tags ForwardDiff.Tag{Mabla.var"#fmfunc#9"{FluxModel{Float64, Optimisers.Restructure{Chain{Tuple{Dense{typeof(tanh), Matrix{Float64}, Vector{Float64}}, Dense{typeof(tanh), Matrix{Float64}, Vector{Float64}}, Dense{typeof(identity), Matrix{Float64}, Vector{Float64}}}}, NamedTuple{(:layers,), Tuple{Tuple{NamedTuple{(:weight, :bias, :σ), Tuple{Int64, Int64, Tuple{}}}, NamedTuple{(:weight, :bias, :σ), Tuple{Int64, Int64, Tuple{}}}, NamedTuple{(:weight, :bias, :σ), Tuple{Int64, Int64, Tuple{}}}}}}}, Int64}}, Float64} and ForwardDiff.Tag{typeof(loss), Real}

but still the same error Cannot determine ordering of Dual tags
have to construct an MWE with just FluxModel

The problem could be that after working with ForwardDiff, the nn_modle params
remain dualized in the procedure followed which is not desired

MWE:
nn = Chain(Dense(2,10,tanh),Dense(10,1))
fm = FluxModel(nn)
function losstmp(θ)
  Mabla.update_model!(fm,θ)
  norm(θ)*fm(Point(0.1,0.2))
end
θ = Mabla.get_params(fm)
∇(fm)(Point(0.1,0.2)) # works
ForwardDiff.gradient(losstmp,θ)
fm.nn_model.layers[1].weight see that all weights are dualized

To avoid this we will have to create a new Trainable CellFiled every single
time the parameters have to be updated. This is the case even with FE, when a
new FEFunction is constructed in order to work with ForwardDiff and ReverseDiff

The way to go ahead can be that we split the existing struct into two parts
one where we only have the destructured model and one in which we only the
flux_nn_models, the first can be immutable struct and the second one has to
mutable struct and a new Trainable Model is to be created every single time
any how the same thing happens when we update the parameters and create the
nn_model using the ds_nn_model 
=#

# performance of the runs
# good, direct ForwardDiff works through the above
# the think we have to check is to ForwardDiff on each cell
# not going through low level API path that Gridap takes
# but still we ll have to tell what to ignore and what to consider
# the cell volume integral and boundary of the cell have to be considered
# if cell is at boundary then boundary terms have to considered as well

# would be good to have it working with ReverseDiff

#=
caused by: Cannot determine ordering of Dual tags ForwardDiff.Tag{Mabla.var"#8#11"{FluxModel{ForwardDiff.Dual{Nothing, Float32, 141}, Flux.var"#66#68"{Chain{Tuple{Dense{typeof(tanh), Matrix{ForwardDiff.Dual{Nothing, Float32, 141}}, Vector{ForwardDiff.Dual{Nothing, Float32, 141}}}, Dense{typeof(tanh), Matrix{ForwardDiff.Dual{Nothing, Float32, 141}}, Vector{ForwardDiff.Dual{Nothing, Float32, 141}}}, Dense{typeof(identity), Matrix{ForwardDiff.Dual{Nothing, Float32, 141}}, Vector{ForwardDiff.Dual{Nothing, Float32, 141}}}}}}, Int64}}, Float64} and Nothing
=#

# end
