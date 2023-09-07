module GridapPINNsTrials
  using Mabla
  using Gridap
  using Flux
  using Distributions
  using StaticArrays
  using Plots
  using Optim
  using LinearAlgebra
  using LineSearches
  using DiffResults
  using ForwardDiff
  using ReverseDiff
  using Zygote


  function run_mc()
      model = CartesianDiscreteModel((0, 1), (1,))
      Ω = get_triangulation(model)
      Γ = BoundaryTriangulation(model)

      num_rand_points = 50
      qΩ = Gridap.ReferenceFEs.Quadrature(SEGMENT, montecarlo, num_rand_points, dist_type = Uniform)
      qΓ = Gridap.ReferenceFEs.Quadrature(VERTEX, montecarlo, num_rand_points, dist_type = Uniform)
      cqΩ = CellQuadrature(Ω, qΩ)
      cqΓ = CellQuadrature(Γ, qΓ)
      dΩ = Measure(cqΩ)
      dΓ = Measure(cqΓ)

      function poly(x)
        [1, x[1], x[1]^2 ]
      end
      # this also works for Point{D,T}
      num_poly_features = length(poly(Point{2,Float64}(0.0, 0.0)))
      NNmodel = Chain(poly, Dense(num_poly_features, 1, identity, bias = false))
      #NNmodel = Chain(Dense(2, 10, tanh), Dense(10, 1, identity))
      # NNfunc(x) = sum(NNmodel(x)) # works for Point on when there are poly features
      NNfunc(x) = sum(NNmodel(collect(x.data))) # now works for Point
      # can also use SVector(Tuple(Point(0.1,0.2)))
      # or SVector(Point(0.1,0.2).data)

      # Zygote/Flux graident works with Gridap+Flux model
      # TO DO: also test Gridap+Flux AD with Flux.destructure
      θ, dsNNmodel = Flux.destructure(NNmodel) # destructured NN model
      # dsNNfunc(θ, x) = dsNNmodel(θ)(x)[1]
      # dsNNfunc(θ, x) = dsNNmodel(θ)(collect(x.data))[1] # works

      dsNNfunc(θ, x) = dsNNmodel(θ)(SVector(x.data))[1]
      # TO DO: Conversion from Vector{Point} to an array for batch usage in Flux

      # Let's suppose we are solving the strong form of PDE
      # Lu = f in Ω and u = g on ∂Ω. A Dirichlet boundary value problem
      # Let L = -Δ, Laplacian, making the PDE Poisson problem.

      function u_exact(x)
        -2-2*x[1]-x[1]*x[1]
        #sin(πx)sin(πy)
      end

      function f(x)
        -Δ(u_exact)(x)
      end

      function g(x)
        u_exact(x)
      end

      # pderes(x) = (f(x) + Δ(NNfunc)(x))*(f(x) + Δ(NNfunc)(x))
      # bcres(x) = (NNfunc(x) - g(x))*(NNfunc(x) - g(x))

      # strong_res() = ∑(∫(pderes) * dΩ + ∫(bcres) * dΓ)
      # as NNfunc is an implicit function of NN parameters, so is strong_res
      # strong residual is our loss function, we can also take sqrt of it

      function pderes_ds(θ,x)
        k=(f(x) + Δ(t->dsNNfunc(θ,t), x))
        return k*k
      end
      function bcres_ds(θ,x)
        k=(dsNNfunc(θ, x) - g(x))
        return k*k
      end
      strong_res_ds(θ) = sqrt( ∑(∫(x->pderes_ds(θ,x))*dΩ + ∫(x->bcres_ds(θ,x))*dΓ) )

      # TO DO: do everything, even integrations in Float32
      # check if there is speedup and reduced memory usage
      # Parameters for optimization

      num_epochs = 10_000
      par = Flux.params(NNmodel)
      opt = ADAM(0.0005)

      history_strong_res = zeros(Float64, num_epochs + 1)
      grad_result = DiffResults.GradientResult(θ)

      for i in 1:num_epochs
        grad_result = ForwardDiff.gradient!(grad_result, p -> strong_res_ds(p), θ)
        history_strong_res[i] = DiffResults.value(grad_result)
        println("Strong residual at epoch (", i-1, "): ", history_strong_res[i])
        Flux.Optimise.update!(opt, θ, DiffResults.gradient(grad_result))
      end
      history_strong_res[num_epochs+1] = strong_res_ds(θ)
      println("Strong residual at epoch (", num_epochs, "): ", history_strong_res[num_epochs+1])

      return θ, history_strong_res
  end

  θ_mc_opt, history_mc_opt = run_mc()

  function run_gauss() # to be exact for polynomials
    model = CartesianDiscreteModel((0, 1), (1,))
    Ω = get_triangulation(model)
    Γ = BoundaryTriangulation(model)

    degree_gauss = 5
    dΩ = Measure(Ω, degree_gauss)
    dΓ = Measure(Γ, degree_gauss)

    function poly(x)
      [ 1, x[1], x[1]^2 ]
    end
    # this also works for Point{D,T}
    num_poly_features = length(poly(Point{2,Float64}(0.0, 0.0)))
    NNmodel = Chain(poly, Dense(num_poly_features, 1, identity, bias = false))
    #NNmodel = Chain(Dense(2, 10, tanh), Dense(10, 1, identity))
    # NNfunc(x) = sum(NNmodel(x)) # works for Point on when there are poly features
    NNfunc(x) = sum(NNmodel(collect(x.data))) # now works for Point
    # can also use SVector(Tuple(Point(0.1,0.2)))
    # or SVector(Point(0.1,0.2).data)

    # Zygote/Flux graident works with Gridap+Flux model
    # TO DO: also test Gridap+Flux AD with Flux.destructure
    θ, dsNNmodel = Flux.destructure(NNmodel) # destructured NN model
    # dsNNfunc(θ, x) = dsNNmodel(θ)(x)[1]
    # dsNNfunc(θ, x) = dsNNmodel(θ)(collect(x.data))[1] # works

    dsNNfunc(θ, x) = dsNNmodel(θ)(SVector(x.data))[1]
    # TO DO: Conversion from Vector{Point} to an array for batch usage in Flux

    # Let's suppose we are solving the strong form of PDE
    # Lu = f in Ω and u = g on ∂Ω. A Dirichlet boundary value problem
    # Let L = -Δ, Laplacian, making the PDE Poisson problem.

    function u_exact(x)
      -2-2*x[1]-x[1]*x[1]
      #sin(πx)sin(πy)
    end

    function f(x)
      -Δ(u_exact)(x)
    end

    function g(x)
      u_exact(x)
    end

    # pderes(x) = (f(x) + Δ(NNfunc)(x))*(f(x) + Δ(NNfunc)(x))
    # bcres(x) = (NNfunc(x) - g(x))*(NNfunc(x) - g(x))

    # strong_res() = ∑(∫(pderes) * dΩ + ∫(bcres) * dΓ)
    # as NNfunc is an implicit function of NN parameters, so is strong_res
    # strong residual is our loss function, we can also take sqrt of it

    function pderes_ds(θ,x)
      k=(f(x) + Δ(t->dsNNfunc(θ,t), x))
      return k*k
    end
    function bcres_ds(θ,x)
      k=(dsNNfunc(θ, x) - g(x))
      return k*k
    end

    strong_res_ds(θ) = sqrt( ∑(∫(x->pderes_ds(θ,x))*dΩ + ∫(x->bcres_ds(θ,x))*dΓ) )
    # having sqrt would only lead "happy breakdowns"
    # TO DO: do everything, even integrations in Float32
    # check if there is speedup and reduced memory usage
    # Parameters for optimization

    num_epochs = 100_000
    par = Flux.params(NNmodel)
    # opt = Descent(0.00002)
    opt = ADAM(0.0001)

    history_strong_res = zeros(Float64, num_epochs + 1)
    grad_result = DiffResults.GradientResult(θ)

    for i in 1:num_epochs
      grad_result = ForwardDiff.gradient!(grad_result, p -> strong_res_ds(p), θ)
      history_strong_res[i] = DiffResults.value(grad_result)
      println("Strong residual at epoch (", i-1, "): ", history_strong_res[i])
      Flux.Optimise.update!(opt, θ, DiffResults.gradient(grad_result))
    end
    history_strong_res[num_epochs+1] = strong_res_ds(θ)
    println("Strong residual at epoch (", num_epochs, "): ", history_strong_res[num_epochs+1])

    return θ, history_strong_res
  end

  θ_gauss_opt, history_gauss_opt = run_gauss()

  # TO DO: Implementing LBFGS for destructured Flux model
  # For a destructured model we can directly use the Optim.jl package
  # we wouldn't need FluxOptTools.jl for the conversion ever single time
  # For this we need a loss function, gradient function
  # understand how vairables and functions "Captured"

  function run_LBFGS()

    # Gridap model of the domain, boundary and trinagulations
    model = CartesianDiscreteModel((0, 1), (1,))
    Ω = get_triangulation(model)
    Γ = BoundaryTriangulation(model)

    # Quadrature  rules
    degree_gauss = 20
    dΩ = Measure(Ω, degree_gauss)
    dΓ = Measure(Γ, degree_gauss)

    # Flux NN model
    function poly(x)
      [ 1, x[1], x[1]^2 ]
    end
    num_poly_features = length(poly(Point{2,Float64}(0.0, 0.0)))

    NNmodel = Chain(poly, Dense(num_poly_features, 1, identity, bias=false))

    # NNmodel = Flux.f64(Chain(poly, Dense(num_poly_features, 1, identity, bias=false)))

    # NNmodel = Chain(Dense(1,5,tanh), Dense(5,1,identity))
    # NNmodel = Flux.f64(Chain(Dense(1,5,tanh), Dense(5,1,identity)))
    # Having f64, the error reaches much lower value
    par = Flux.params(model)

    θ, dsNNmodel = Flux.destructure(NNmodel) # destructured NN model
    dsNNfunc(θ, x) = dsNNmodel(θ)(SVector(x.data))[1] # for Point evaluation

    # Manufactured solution and compatible RHS and Dirichlet BC
    # -∇u = f in Ω
    #   u = g on ∂Ω

    function u_exact(x)
      -2.0-2.0*x[1]-x[1]*x[1]
      # x[1]^2 - x[1] + 2
    end

    # function u_exact(x)
    #   sin(cos(5.0*x[1]))
    # end

    function f(x)
      -Δ(u_exact)(x)
    end

    function g(x)
      u_exact(x)
    end

    function pderes_ds(θ,x)
      tmp = f(x) + Δ(t->dsNNfunc(θ,t), x)
      return tmp*tmp
    end

    function bcres_ds(θ,x)
      tmp = dsNNfunc(θ, x) - g(x)
      return tmp*tmp
    end

    strong_res_ds(θ) = sqrt( ∑(∫(x->pderes_ds(θ,x))*dΩ + ∫(x->bcres_ds(θ,x))*dΓ) )

    # Optimizer and Training

    num_epochs = 20_000
    history_loss = zeros(Float64, num_epochs+1)

    res = Optim.optimize(strong_res_ds, θ, LBFGS(linesearch = LineSearches.BackTracking()), autodiff = :forward, Optim.Options(iterations = 5000, show_trace = true, store_trace = true))

    # TO DO: provide gradient function (just a small change)

    return res, [iteration.value for iteration in Optim.trace(res)], NNmodel
  end

  result, history, NNmodel = run_LBFGS()
  copy!(Flux.params(NNmodel), result.minimizer)
  NNfunc(x) = NNmodel([x])[1]

  # ERROR: AssertionError: isfinite(phi_c) && isfinite(dphi_c) sometimes with
  # LBFGS() from Optim.jl

  # We can have two strategies:
  # 1. Learn the solution on all the cells using single NN
  # 2. Learn the solution on each cell using a separate Neural Network Basically
  # our idea to is learn a coarse solution and let the NN or cellwise NNs to learn
  # this coarse solution, so that this can be used as the initial condition for
  # learning a more accurate PDE solution. This idea of building on a coarse
  # solution is usually used in hp-adaptive FEM, where, using the aposteriori
  # error estimates one tried to partition the cell or start to introduce higher
  # order basis functions (subject to the regularity of the solution)

end
