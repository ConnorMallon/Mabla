using Mabla
using Gridap
using Flux
using Printf

# square wave
function u(x)
  a = 1.0/3.0
  if x[1] < a
    return 0.0
  elseif x[1] > 1.0-a
    return 0.0
  else
    return 1.0
  end
end

f(uh,dΩ) = ∫((u-uh)*(u-uh))*dΩ
function loss(uh,dΩ)
  fuh = f(uh,dΩ)
  fuh
end

function run_fem_optimization(ncells,order,num_epochs;
                              α=0.001,
                              rtol=5.0e-5,
                              print_convergence_on_screen=true)

  model       = CartesianDiscreteModel((0.,1.), (ncells,))
  Ω           = Triangulation(model)
  dΩ          = Measure(Ω,2*order+1)
  reffe       = ReferenceFE(lagrangian,Float64,order)
  V           = TestFESpace(model,reffe;conformity=:H1)
  U           = TrialFESpace(V)
  loss_dΩ(uh) = loss(uh,dΩ)

  function grad_loss!(grad_θ, uh)
    dc=Gridap.gradient(loss_dΩ,uh)
    Gridap.FESpaces.assemble_vector!(dc,grad_θ,V)
  end
  opt   = ADAM(α)
  uh    = FEFunction(U,zeros(num_free_dofs(U)))
  θ     = get_free_dof_values(uh)
  dofs, history_loss, converged_num_epochs =
     optimize!(opt,θ,uh,loss_dΩ,grad_loss!,num_epochs,rtol,print_convergence_on_screen)
  dofs, history_loss, converged_num_epochs, uh
end

function optimize!(opt,
                   θ,
                   uh,
                   loss,
                   grad_loss!,
                   num_epochs,
                   rtol,
                   print_convergence_on_screen;
                   update_models=nothing)
  gradθ = similar(θ)
  dofs  = zeros(Float64,length(θ),num_epochs+1)
  history_loss = zeros(Float64, num_epochs + 1)
  history_loss[1] = sum(loss(uh))
  r0 = history_loss[1]
  history_loss[1] = r0/r0

  dofs[:,1]=θ
  if (print_convergence_on_screen)
    println("Loss after epoch (", 0, "): ", history_loss[1])
  end
  converged_num_epochs=num_epochs
  for i in 1:num_epochs
    grad_loss!(gradθ, uh)
    Flux.Optimise.update!(opt, θ, gradθ)
    if (update_models != nothing)
      update_models(uh,θ)
    end
    history_loss[i+1] = sum(loss(uh))/r0
    dofs[:,i+1]=θ
    if (print_convergence_on_screen)
      println("Loss after epoch (", i, "): ", history_loss[i+1])
    end
    if history_loss[i+1]/r0 < rtol
      converged_num_epochs = i
      break
    end
  end
  return dofs, history_loss, converged_num_epochs
end


function run_nn_optimization(ncells,
                             num_hidden_layers,
                             neurons_x_layer,
                             activation_x_layer,
                             num_epochs;
                             α=0.001,
                             rtol=5.0e-5,
                             print_convergence_on_screen=true,
                             degree=2)
    model       = CartesianDiscreteModel((0.,1.), (ncells,))
    Ω           = Triangulation(model)
    dΩ          = Measure(Ω,degree)
    loss_dΩ(uh) = loss(uh,dΩ)
    input_size  = num_dims(model)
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

    cell_array=lazy_map(FluxModel,[single_cell_NNmodel() for i=1:num_cells(model)])
    cell_array=collect(cell_array)
    uh = TrainableModelCellField(cell_array,Ω,ReferenceDomain())
    θ = uh.θ

    function grad_loss!(grad_θ, uh)
      grad_ruh = Gridap.CellData.get_contribution(Gridap.gradient(loss_dΩ,uh),Ω)
      s = 1
      cache = array_cache(grad_ruh)
      for cell = 1:length(grad_ruh)
        grad_ruh_cell = getindex!(cache, grad_ruh, cell)
        e = s + length(grad_ruh_cell) - 1
        view(grad_θ,s:e) .= grad_ruh_cell
        s = e + 1
      end
    end
    opt   = ADAM(α)
    dofs, history_loss, converged_num_epochs =
     optimize!(opt,θ,uh,loss_dΩ,grad_loss!,num_epochs,rtol,print_convergence_on_screen;update_models=Mabla.update_models!)
    dofs, history_loss, converged_num_epochs, uh
end


using GLMakie, Makie
using Makie: hbox!, vbox!


  cols = [:red, :blue, :green, :orange, :purple]
  lins = [nothing, :dash, :dot, :dashdot, :dashdotdot]

  ncells=100
  k=1
  max_nepochs=1000
  dofs,history_loss,nepochs,uh=run_fem_optimization(ncells,k,max_nepochs; α=0.01)

  # Create figure and axes
  fig = Figure( resolution = (900, 600), backgroundcolor = RGBf(0.99, 0.99, 0.99) )
  axM = Axis(fig[1,1])
  xlims!(axM, [-0.05, 1.05])
  ylims!(axM, [-0.2, 1.2])
  axL = Axis(fig[1,2])
  xlims!(axL, [-0.05, 1.05])
  ylims!(axL, [-0.2, 1.2])

  s1 = labelslidergrid!(
      fig,
      ["It"],
      [0:1:max_nepochs];
      formats = [x -> (@sprintf "%6d RError: %.2e" x history_loss[x+1])],
      width = 350,
      tellheight = false)

  fig[2, 1] = s1.layout

  x=collect(0.0:1.0/(ncells*10):1.0)

  # ξ = collect(0:1:max_nepochs)
  # s1 = Slider(fig,range=0:length(ξ),startvalue=0,
  #             color_inactive=RGBf(1.0,1.0,1.0))

  dataMbx = lift(s1.sliders[1].value) do n
    x
  end

  dataMby = lift(s1.sliders[1].value) do n
    uh.free_values .= dofs[:,min(n+1,nepochs)]
    [uh(xi) for xi in Gridap.Fields.Point.(x)]
  end

  lines!(axM,x,[u(xi) for xi in Gridap.Fields.Point.(x) ],color=cols[2],linestyle=lins[2],linewidth=1)
  lines!(axM,dataMbx,dataMby,color=cols[1],linestyle=lins[1],linewidth=2)

  axM.xticks = 0.0:0.1:1.0
  axM.yticks = 0.0:0.1:1.1
  axM.xlabel="x"
  axM.ylabel="u(x)"
  axM.title="Loss(θ)=∫((u-uh(θ))^2)dΩ. |Ω|=$(ncells). FE Order k=$(k)."

  ncells=2
  num_hidden_layers=2
  neurons_x_layer=[10,10,1]
  max_nepochs=3000
  activation_x_layer=[tanh,tanh,identity]
  nn_dofs,nn_history_loss,nn_nepochs,nn_uh=run_nn_optimization(ncells,
                                                              num_hidden_layers,
                                                              neurons_x_layer,
                                                              activation_x_layer,
                                                              max_nepochs;
                                                              α=0.005,
                                                              rtol=1.0e-6,
                                                              print_convergence_on_screen=true,
                                                              degree=20)

  axL.xticks = 0.0:0.1:1.0
  axL.yticks = 0.0:0.1:1.1
  axL.xlabel="x"
  axL.ylabel="u(x)"
  axL.title="Loss(θ)=∫((u-uh(θ))^2)dΩ. |Ω|=$(ncells).
            NN. Layers: $(num_hidden_layers). Neurons: $(neurons_x_layer).
            Activation: $(activation_x_layer)."

  s2 = labelslidergrid!(
              fig,
              ["It"],
              [0:1:nn_nepochs];
              formats = [x -> (@sprintf "%6d RError: %.2e" x nn_history_loss[min(x+1,nn_nepochs)])],
              width = 350,
              tellheight = false)

  fig[2, 2] = s2.layout

  dataLbx = lift(s2.sliders[1].value) do n
    x
  end
  dataLby = lift(s2.sliders[1].value) do n
    Mabla.update_models!(nn_uh,nn_dofs[:,min(n+1,nn_nepochs)])
    [nn_uh(xi) for xi in Gridap.Fields.Point.(x)]
  end

  lines!(axL,x,[u(xi) for xi in Gridap.Fields.Point.(x) ],color=cols[2],linestyle=lins[2],linewidth=1)
  lines!(axL,dataLbx,dataLby,color=cols[1],linestyle=lins[1],linewidth=2)

  fig

# Trigger events when sliders or menu value are updated
#on(s1.value) do s
#  autolimits!(axM)
#  autolimits!(axL)
#end

# Plot legend, labels, etc.
#line1 = lines!(axM,(0,0),color=cols[1],linestyle=lins[1],linewidth=2)
#line2 = lines!(axM,(0,0),color=cols[2],linestyle=lins[2],linewidth=2)
