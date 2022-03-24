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

  function learn_gridap_fe_sol()

    # FE model, triangulation and measures
    n = 1
    model = CartesianDiscreteModel((0.,1.,0.,1.), (n,n))
    Ω = Triangulation(model)
    Γ = BoundaryTriangulation(model)
    D = num_dims(model)

    # Default Gauss integration
    # degree = 10
    # ∂Ω = Measure(Ω, degree)
    # ∂Γ = Measure(Γ, degree)

    # Monte Carlo Integration but fixed random points in ref cell mapped to all
    # cells. Having different ones on each cell can increase the storage
    # requirements
    num_rand_points = 2500
    qΩ = Gridap.ReferenceFEs.Quadrature(QUAD, montecarlo, num_rand_points, dist_type = Uniform)
    qΓ = Gridap.ReferenceFEs.Quadrature(SEGMENT, montecarlo, num_rand_points, dist_type = Uniform)
    cqΩ = CellQuadrature(Ω, qΩ)
    cqΓ = CellQuadrature(Γ, qΓ)
    ∂Ω = Measure(cqΩ)
    ∂Γ = Measure(cqΓ)

    # Manufactured solutions
    function u_exact(x)
      # sin(cos(5.0*x[1])*x[2]^2)
      x[1]^2 + x[2]^2 + x[1]*x[2]
    end

    function f(x)
      -Δ(u_exact)(x)
    end

    function g(x)
      u_exact(x)
    end

    # FE approximation spaces - trial and test function spaces
    order = 2
    reffe = ReferenceFE(lagrangian,Float64,order) # can also try Float32
    # but remember quadrature is in Float64
    Vₕ = TestFESpace(model,reffe,conformity=:H1,dirichlet_tags="boundary")
    Uₕ = TrialFESpace(Vₕ,g)

    # Weak form and FE problem
    a(u,v) = ∫( ∇(v)⊙∇(u) )*∂Ω
    b(v) = ∫( v*f )*∂Ω
    op = AffineFEOperator(a,b,Uₕ,Vₕ)

    # FE solution
    uₕ = solve(op)
    eₕ = u_exact - uₕ

    # Having one Flux Neural Network (Float64) over the whole domain
    NNmodel = Flux.f64(Chain(Dense(D,10,tanh), Dense(10,10,tanh), Dense(10,1,identity)))
    θ, dsNNmodel = Flux.destructure(NNmodel)
    dsNNfunc(θ, x) = dsNNmodel(θ)(SVector(x.data))[1] # x isa Point

    function domain_loss(θ, x)
      tmp = u_exact(x) - dsNNfunc(θ, x) # testing with u_exact instead of uₕ
      tmp*tmp
    end

    function bc_loss(θ, x)
      tmp = g(x) - dsNNfunc(θ, x)
      tmp*tmp
    end

    # loss(θ) = sqrt( ∑(∫(x->domain_loss(θ,x))*∂Ω + ∫(x->bc_loss(θ,x))*∂Γ) )
    loss(θ) = sqrt( ∑(∫(x->domain_loss(θ,x))*∂Ω) )

    # Optimizer and Training the NN on FE solution -- uₕ
    # num_epochs = 20_000
    # # opt = Descent(0.00002)
    # opt = ADAM(0.01)

    # history_loss = zeros(Float64, num_epochs + 1)
    # history_grad = zeros(Float64, num_epochs + 1)
    # grad_result = DiffResults.GradientResult(θ)

    # for i in 1:num_epochs
    #   grad_result = ForwardDiff.gradient!(grad_result, p -> loss(p), θ)
    #   history_loss[i] = DiffResults.value(grad_result)
    #   history_grad[i] = norm( DiffResults.gradient(grad_result) )
    #   println("Strong residual at epoch (", i-1, "): ", history_loss[i])
    #   Flux.Optimise.update!(opt, θ, DiffResults.gradient(grad_result))
    # end

    # grad_result = ForwardDiff.gradient!(grad_result, p -> loss(p), θ)
    # history_loss[num_epochs+1] = DiffResults.value(grad_result)
    # history_grad[num_epochs+1] = norm( DiffResults.gradient(grad_result) )

    # println("Strong residual at epoch (", num_epochs, "): ", history_loss[num_epochs+1])

    res = Optim.optimize(loss, θ, LBFGS(linesearch = LineSearches.BackTracking()), autodiff = :forward, Optim.Options(iterations = 5000, show_trace = true, store_trace = true))

    return res
  end

  result = learn_gridap_fe_sol()
  # uₕ isa CellField
  # eₕ isa CellField
  # Understand the properties of a CellField We wish to approximate uₕ in a cell
  # with a NN using ust L² norm error loss So we need to access the cell field
  # from a particular cell uₕ(Point(0.1,0.2)) accesses a particular cell, it calls
  # evaluate - dig deeper. Later when we have CellField of NNs we can
  # automatically do it using ∫. Choosing to do on a particular cell is useful if
  # we want to refine the solution only on selected/marked cells based on
  # aposteriori estimate. Accessing or restricting the cell field to a cell, will
  # help in reducing the check time on to which cell the point belongs to.
  # Gridap is surely doing this, Cellwise so we have to dig deeper

  # Our goal is to extract quad and the CellField corresponding to a cell, given
  # the cell number or a vector of cell numbers. We can even cluster a number of
  # cells to have an NN on this cluster. Does Gridap have cell numbering

  # TO DO: In case of 2D and also when we have 2 hidden layers ForwardDiff becomes
  # very slow! The best would be to have Zygote or ReverseDiff working with Gridap
  # integration. I think this should be highest priority

  # TO DO: It would be good print out the norm of gradient as well with ADAM
  # Optim stops the oprtimization once the gradient is too small as well
  # basically infering that it is local minima.

  # TO DO: have a Polynomial model outside Flux
  # And use Optim with Gridap and check if the error goes to Machine precision
  # This can help us confirm that Float32 operations are affecting or not
  # as `julia> eps(Float32) == 1.1920929f-7`
  # Also an other validation could be that Flux is run Float64 format
  # we can also see difference in timings between Float64 and Float32
  # we can use m = Flux.f64(m) to change the params to Float64

  # p0 = zeros(sum(length, ps.params))
  # copy!(p0, ps)

  # function gradfun(g, w)
  #   copy!(ps, w)
  #   grads = Zygote.gradient(() -> loss(model), ps)
  #   copy!(g, grads)
  # end

  # function lossfun(w)
  #   copy!(ps, w)
  #   loss(model)
  # end

  # Zygote.refresh()
  # res = Optim.optimize(lossfun, gradfun, p0, Optim.Options(iterations = 1000, store_trace = true))
  # history = [history..., [iteration.value for iteration in Optim.trace(res)]...]

  # julia> pderes(Point(0.1,0.2))
  # 15.791073260216223

  # julia> Flux.gradient(() -> pderes(Point(0.1,0.2)), par)
  # ERROR: Need an adjoint for constructor StaticArrays.SVector{2, Float64}. Gradient is of type SparseArrays.SparseVector{Float64, Int64}

  # num_epochs = 20_000
  # par = Flux.params(NNmodel)
  # opt = ADAM(0.001)

  # println("Strong PDE residual at the start of optimization: ", strong_res())

  # history_strong_res = zeros(Float64, num_epochs + 1)
  # history_strong_res[1] = strong_res()

  # for i in 1:num_epochs
  #   grad_loss = Flux.gradient(() -> strong_res(), par)
  #   Flux.Optimise.update!(opt, par, grad_loss)
  #   println("Strong residual after epoch (", i, "): ", strong_res())
  #   history_strong_res[i+1] = strong_res()
  # end

  # display(plot(collect(1:(num_epochs+1)), history_strong_res, yaxis = :log, markershape = :auto, label = false))

  #=
  strong_res() = ∑(∫(pderes)*dΩ  + ∫(bcres)*dΓ)

  Flux.gradient(() -> strong_res(), par) doesn't work out of the box

  - either we might have add ChainRules for something related to cell fields
  - or an easier solution might be to employ ReverseDiff on destructured NNmodel

  even the simple case below results in an error

  ```julia
  Flux.gradient(() -> pderes(Point(0.1,0.2)), par)
  ERROR: Need an adjoint for constructor StaticArrays.SVector{2, Float64}. Gradient is of type SparseArrays.SparseVector{Float64, Int64}
  ```

  so Flux.gradient doesn't go well out of the box with Δ from gridap.

  point.data check gridap gradient

  MWE of the above error:

  using Gridap
  using Flux
  function f(x)
    sin(x[1])*cos(x[2])
  end

  lf=laplacian(f)
  lf(Point(1.4,1.2))

  glf=Gridap.gradient(lf)
  glf(Point(1.4,1.2))

  lff(x)=laplacian(f)(x)
  Flux.gradient(lff,Point(1.4,1.2)) # doesn't work
  Gridap.gradient(lff, Point(0.1, 0.2)) # works
  ForwardDiff.gradient(lff, SVector(Point(0.1, 0.2).data)) # equiv to above under the hood. can also use the splat operator instead of .data, making it more general

  But doesn't work out of the box with ReverseDiff, with the same syntax
  although for simple function it works for ReverseDiff too

  Related issue: https://github.com/FluxML/Zygote.jl/issues/742

  TO DO: Explore Fields/AutoDiff.jl to see how Gridap handles Point in derivative
  @which Tuple(Point(0.1, 0.2))
  @which get_array(Point(0.1, 0.2))
  Remember that Tuple is not an AbstractArray and AD don't accept it as an arg
  ForwardDiff works faster for small input dimensions, like in the case of PDEs in ambient space-time. Especially when the input is of the form of SVector

  But when mixing Flux and Gridap, since Flux has lots of parameters it might not be feasible to use ForwardDiff. So we need to check compativility between ForwardDiff and Flux/Zygote and also ReverseDiff. Even StaticArrays might not be efficient (seems to put pressure on the compiler) the length is large
  =#

  # import Gridap: gradient, laplacian
  # using Gridap.TensorValues: tr

  # Point <: AbstractVector is false, Vector is
  # Point <: Number

  # function Gridap.gradient(f::Function, x::Type{<:AbstractVector})
  #   gradient(f,x,Gridap.Arrays.return_value(f,x))
  # end

  # function Gridap.gradient(f::Function,x::Type{<:AbstractVector},fx::Number)
  #   ForwardDiff.gradient(f,x)
  # end

  # function Gridap.gradient(f::Function,x::Type{<:AbstractVector},fx::VectorValue)
  #   transpose(ForwardDiff.jacobian(y->get_array(f(y)),x))
  # end

  # function Gridap.laplacian(f::Function, x::T) where {T<:AbstractVector}
  #   laplacian(f, x, Gridap.Arrays.return_value(f, x))
  # end

  # function Gridap.laplacian(f::Function, x::T, fx::Number) where {T<:AbstractVector}
  #   Gridap.TensorValues.tr(ForwardDiff.jacobian(y -> ForwardDiff.gradient(f, y), x))
  # end

  # function Gridap.laplacian(f::Function, x::Vector)
  #   laplacian(f, x, Gridap.Arrays.return_value(f, x))
  # end

  # function Gridap.laplacian(f::Function, x::Vector, fx::Number)
  #   tr(ForwardDiff.jacobian(y -> ForwardDiff.gradient(f, y), x))
  # end

  # function Gridap.laplacian(f::Function, x::SVector)
  #   vector_x = Vector(x) # can also use collect
  #   laplacian(f, vector_x)
  # end

  # function Gridap.laplacian(f::Function, x::SVector, fx::Number)
  #   vector_x = Vector(x)
  #   tr(ForwardDiff.jacobian(y -> ForwardDiff.gradient(f, y), vector_x))
  # end

  # overwriting the definition when we take point
  # now Flux.gradient(h, Point(0.1, 0.2)) works
  # where h(x) = laplacian(h, x)

  # function Gridap.laplacian(f::Function, x::Point)
  #   vector_x = collect(x.data) # can also use collect
  #   laplacian(f, vector_x)
  # end

  # function Gridap.laplacian(f::Function, x::Point, fx::Number)
  #   vector_x = collect(x.data)
  #   tr(ForwardDiff.jacobian(y -> ForwardDiff.gradient(f, y), vector_x))
  # end

  # adding the above can make Flux.gradient(h, SVector(0.1, 0.5)) work
  # passing SVector to laplacian and taking derivative with Flux caused problem

  # h(SVector(Point(0.1, 0.2)...) works so we need to convert Point to SVector and
  # call the AbstractVector version of laplacian The thing now would be take
  # derivative of SVector with respect to Point which is causing all the problem
  # supposedly, giving the SparseArrays error. May be we have to write an rrule
  # and frule for that. In general converting to SVector makes it much faster or
  # may be its better to overload the gradient and jacobain in AD which specialize
  # well for SVector to also specialize for Point with an rrule and frule But
  # anyway having an SVector doesn't create any advantage for Flux.params as the
  # length is huge

  #@time laplacian(f, [0.1,0.2])

  # julia> g(x) = Gridap.TensorValues.tr(ForwardDiff.jacobian(y->ForwardDiff.gradient(f,y), x))
  # g (generic function with 1 method)

  # julia> g([0.1, 0.2])
  # 2.6

  #=

  julia> laplacian(f, [0.1, 0.2])
  -70.77184725054846

  julia> g(x) = Gridap.TensorValues.tr(ForwardDiff.jacobian(y->ForwardDiff.gradient(f,y), x))
  g (generic function with 1 method)

  julia> g([0.1, 0.2])
  -70.77184725054846

  julia> Flux.gradient(g, [0.1,0.2])
  (  [1]  =  -684.281
    [2]  =  -306.02,)

  julia> @time Flux.gradient(g, [0.1,0.2])
    0.000096 seconds (54 allocations: 3.969 KiB)
  (  [1]  =  -684.281
    [2]  =  -306.02,)

  julia> @time ForwardDiff.gradient(g, [0.1,0.2])
    4.922733 seconds (17.30 M allocations: 1.188 GiB, 4.82% gc time, 99.98% compilation time)
  2-element Vector{Float64}:
  -684.2808176329473
  -306.0196847852814

  julia> dl = @time Flux.gradient(g, SVector(Point(0.1, 0.2)...))
    0.000046 seconds (37 allocations: 2.062 KiB)
  ([-684.2808176329473, -306.0196847852814],)

  julia> dl = @time Flux.gradient(g, SVector(Point(0.1, 0.4)...))
    0.000049 seconds (37 allocations: 2.062 KiB)
  ([-1107.189620779677, -116.88911836144842],)

  dl = @time ForwardDiff.gradient(g, SVector(Point(0.1, 0.2)...))
    0.144896 seconds (838.80 k allocations: 40.235 MiB, 99.98% compilation time)
  2-element SVector{2, Float64} with indices SOneTo(2):
  -684.2808176329473
  -306.0196847852814

  julia> dl = @time ForwardDiff.gradient(g, SVector(Point(0.1, 0.2)...))
    0.000013 seconds (4 allocations: 704 bytes)
  2-element SVector{2, Float64} with indices SOneTo(2):
  -684.2808176329473
  -306.0196847852814

  Althrough ForwardDiff is faster, as input size is very small in our Dimension, in case of NNmodel we would have many parameters and using Zygote or ReverseDiff would be more beneficial

  julia> dl = @time ReverseDiff.gradient(g, [0.1, 0.2])
    3.335937 seconds (11.95 M allocations: 748.368 MiB, 4.78% gc time, 99.97% compilation time)
  2-element Vector{Float64}:
  -684.2808176329473
  -306.0196847852814

  julia> dl = @time ReverseDiff.gradient(g, [0.1, 0.2])
    0.000098 seconds (571 allocations: 22.984 KiB)
  2-element Vector{Float64}:
  -684.2808176329473
  -306.0196847852814

  In case of ReverseDiff having SVector doesn't work

  julia> @time Flux.gradient(h, [0.2,0.3])
    0.000123 seconds (92 allocations: 8.344 KiB)
  (  [1]  =  -801.17
    [2]  =  -422.909,)

  julia> @time Flux.gradient(h, SVector(0.1, 0,2))
  ERROR: Need an adjoint for constructor SVector{3, Float64}. Gradient is of type SparseArrays.SparseVector{Float64, Int64}

  h(x) = laplacian(f, x)

  function lap(f::Function, x::SVector)
            Gridap.TensorValues.tr(ForwardDiff.jacobian(y -> ForwardDiff.gradient(f, y), x))
        end
  lap (generic function with 1 method)

  julia> lap(f, SVector(0.1, 0.2))
  0.0

  julia> f(x::SVector) = sum(x.^3)
  f (generic function with 2 methods)

  julia> lap(f, SVector(0.1, 0.2))
  1.8000000000000003

  julia>

  julia> lf(x) = lap(f, x)
  lf (generic function with 1 method)

  julia> lf(SVector(0.1, 0.2))
  1.8000000000000003

  julia> Flux.gradient(lf, SVector(0.1, 0.2))
  ([6.0, 6.0],)

  =#

end
