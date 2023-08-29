module InverseDarcyTests

using Gridap, GridapDistributed, PartitionedArrays, Flux, Test
using Mabla.InverseProblemsTools

import Optimisers: destructure
import Random, Zygote, MPI
import LinearAlgebra: norm1, norm2

include("../helpers.jl")


with_mpi() do distribute
  p̂(x) = atan(x[1]) * exp(cospi(x[2])) + 2cospi(x[1]) * sinpi(x[2]) + 3
  κa(x) = 1 + x[1]^2 + 5x[2]^2
  κb(x) = 1 + x[1] + 2x[2] + 3atan(x[1]x[2])
  κc(x) = exp(x[1] + 0.2x[2]) + 2exp(x[1] + 0.25x[2])
  invκ(x) = TensorValue(κa(x), κb(x), κb(x), κc(x))
  κ(x) = inv(invκ(x))
  û(x) = -κ(x) ⋅ (∇(p̂)(x))
  f(x) = (∇ ⋅ û)(x)

  order = 1
  degree = 2 * order + 1
  rt_reffe = ReferenceFE(raviart_thomas, Float64, order)
  lg_reffe = ReferenceFE(lagrangian, Float64, order)

  Random.seed!(10)
  u_nobs = 16
  uobs_xs, uobs_ys = rand(u_nobs), rand(u_nobs)
  uobs_points = [Point(uobs_xs[i], uobs_ys[i]) for i in 1:u_nobs]
  uobs_values = [û(pt) for pt in uobs_points]

  p_nobs = 10
  pobs_xs, pobs_ys = rand(p_nobs), rand(p_nobs)
  pobs_points = [Point(pobs_xs[i], pobs_ys[i]) for i in 1:p_nobs]
  pobs_values = [p̂(pt) for pt in pobs_points]

  Random.seed!(100)
  θm0, mnn = destructure(f64(Chain(Dense(2 => 3, tanh), Dense(3 => 2))))
  θn0, nnn = destructure(f64(Chain(Dense(2 => 3, tanh), Dense(3 => 1))))
  θu0, unn = destructure(f64(Chain(Dense(2 => 3, tanh), Dense(3 => 2))))
  θp0, pnn = destructure(f64(Chain(Dense(2 => 3, tanh), Dense(3 => 1))))

  θ0 = vcat(θm0, θn0, θu0, θp0)
  θk_idx, θx_idx = 1:length(θm0)+length(θn0), length(θm0)+length(θn0)+1:length(θ0)

  domain, ncells = (0, 1.5, 0, 1.5), (8, 8)
  parts = (1, 2)
  ranks = distribute(LinearIndices((prod(parts),)))

  function construct_inverse_darcy_loss_function(model)
    V = TestFESpace(model, rt_reffe, conformity=:HDiv, dirichlet_tags=[5, 6, 7])
    Q = TestFESpace(model, lg_reffe, conformity=:L2)
    U = TrialFESpace(V, û)
    P = TrialFESpace(Q, p̂)
    Y = MultiFieldFESpace([V, Q])
    X = MultiFieldFESpace([U, P])
    Ω = Triangulation(model)
    Γ = BoundaryTriangulation(model, tags=[8])
    nΓ = get_normal_vector(Γ)

    dΩ, dΓ = Measure(Ω, degree), Measure(Γ, degree)

    M = TestFESpace(model, ReferenceFE(lagrangian, VectorValue{2,Float64}, 1))
    N = TestFESpace(model, ReferenceFE(lagrangian, Float64, 1))
    K = MultiFieldFESpace([M, N])

    κ0 = TensorValue(0.0, 1.0, 1.0, 0.0)
    a((m, n), (u, p), (v, q)) = ∫(v ⋅ (m .* u + n * (κ0 ⋅ u)) - (∇ ⋅ v) * p + q * (∇ ⋅ u))dΩ
    l((v, q)) = ∫(q * f)dΩ - ∫((v ⋅ nΓ) * p̂)dΓ

    m_interpolator = ParamFuncFEInterpolator(M, mnn, θm0)
    n_interpolator = ParamFuncFEInterpolator(N, nnn, θn0)
    k_interpolator = MultiFieldParamFuncFEInterpolator(K, [m_interpolator, n_interpolator])

    u_interpolator = ParamFuncFEInterpolator(U, unn, θu0)
    p_interpolator = ParamFuncFEInterpolator(P, pnn, θp0)
    x_interpolator = MultiFieldParamFuncFEInterpolator(X, [u_interpolator, p_interpolator])

    uobs_operator = FEObservationOperator(uobs_points, U, model)
    pobs_operator = FEObservationOperator(pobs_points, P, model)
    uobs_vals = filter_observation_values(uobs_operator, uobs_values)
    pobs_vals = filter_observation_values(pobs_operator, pobs_values)

    residual_form(ws, y) = a(ws..., y) - l(y)
    kgrad(ws, (m, n), (v, _)) = ∫(v ⋅ (m .* ws[end][1] + n * (κ0 ⋅ ws[end][1])))dΩ
    xgrad(ws, x, y) = a(ws[1], x, y)
    res_calculator = ResidualCalculator(Y, (K, X), residual_form, (kgrad, xgrad), [1.0, 2.0])

    misfit_calculator = MultiFieldDataMisfitCalculator(
      X,
      [uobs_operator, pobs_operator],
      [uobs_vals, pobs_vals];
      weights=[1.0, 2.0])

    function total_error(θ)
      θx, θk = θ[θx_idx], θ[θk_idx]
      x, k = x_interpolator(θx), k_interpolator(θk)
      r = res_calculator(k, x)
      misfit_calculator(x) + 1e-2 * norm1(r)
    end
    total_error
  end

  model_mpi = CartesianDiscreteModel(ranks, parts, domain, ncells)
  total_error_mpi = construct_inverse_darcy_loss_function(model_mpi)
  jmpi, (gmpi,) = Zygote.withgradient(total_error_mpi, θ0)

  if MPI.Comm_rank(MPI.COMM_WORLD) == 0
    @testset "forward/backward computations for distributed structs should be correct" begin
      model_seq = CartesianDiscreteModel(domain, ncells)
      total_error_seq = construct_inverse_darcy_loss_function(model_seq)
      jseq, (gseq,) = Zygote.withgradient(total_error_seq, θ0)
      jman, gman = total_error_seq(θ0), cdf_gradient(total_error_seq, θ0)

      @test jmpi ≈ jseq ≈ jman
      @test norm(gseq - gmpi, Inf) < 1e-12
      @test norm(gseq - gman, Inf) < 1e-6
    end
  end
end

end  # module
