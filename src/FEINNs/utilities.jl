import MPI, Zygote, Optim
import Gridap: ∫, ∇, ∑, ⋅
import Gridap.CellData: CellField, Measure
import GridapDistributed: DistributedCellField, DistributedMeasure


@enum ComputeFlag begin
  lossonly = 0
  gradonly = 1
  both = 2
  stop = -1
end

function mpi_optimise!(
  θ0::AbstractVector,
  loss::Function,
  optimiser::Optim.AbstractOptimizer,
  options::Optim.Options; root=0)
  comm, rank = MPI.COMM_WORLD, MPI.Comm_rank(MPI.COMM_WORLD)
  θ1 = Vector{eltype(θ0)}(undef, length(θ0) + 1)
  if rank == root
    function fg!(F, G, θ)
      copyto!(θ1, 1, θ, 1, length(θ))
      θ1[end] = _determine_compute_flag(F, G)
      MPI.Bcast!(θ1, comm; root=root)
      j, g = _compute_loss_or_grad_or_both(θ1[end], loss, θ)
      if G !== nothing
        copy!(G, g)
      end
      if F !== nothing
        return j
      end
    end

    results = Optim.optimize(Optim.only_fg!(fg!), θ0, optimiser, options)
    θ1[end] = Int(stop)
    copyto!(θ1, 1, results.minimizer, 1, length(results.minimizer))
    MPI.Bcast!(θ1, comm; root=root)
  else
    results = nothing
    while true
      MPI.Bcast!(θ1, comm; root=root)
      if θ1[end] == Int(stop)
        break
      end
      _compute_loss_or_grad_or_both(θ1[end], loss, θ1[1:length(θ0)])
    end
  end
  copyto!(θ0, 1, θ1, 1, length(θ0))
  results
end

function compute_l2_norm(u, dΩ::Measure)
  uh = isa(u, CellField) ? u : CellField(u, dΩ.quad.trian)
  sqrt(∑(∫(uh * uh)dΩ))
end

function compute_l2_norm(u, dΩ::DistributedMeasure)
  uh = u
  if !isa(u, DistributedCellField)
    uh = DistributedCellField(map(m -> CellField(u, m.quad.trian), dΩ.measures))
  end
  sqrt(∑(∫(uh * uh)dΩ))
end

function compute_l2_h1_norms(u, dΩ::Measure)
  uh = isa(u, CellField) ? u : CellField(u, dΩ.quad.trian)
  ∇uh = ∇(uh)
  l2normsq, h1seminormsq = ∑(∫(uh * uh)dΩ), ∑(∫(∇uh ⋅ ∇uh)dΩ)
  sqrt(l2normsq), sqrt(l2normsq + h1seminormsq)
end

function compute_l2_h1_norms(u, dΩ::DistributedMeasure)
  uh = u
  if !isa(u, DistributedCellField)
    uh = DistributedCellField(map(m -> CellField(u, m.quad.trian), dΩ.measures))
  end
  ∇uh = ∇(uh)
  l2normsq, h1seminormsq = ∑(∫(uh * uh)dΩ), ∑(∫(∇uh ⋅ ∇uh)dΩ)
  sqrt(l2normsq), sqrt(l2normsq + h1seminormsq)
end

function compute_relative_l2_error(e, dΩ, ul2norm)
  compute_l2_norm(e, dΩ) / ul2norm
end

function compute_relative_l2_h1_errors(e, dΩ, ul2norm, uh1norm)
  compute_l2_h1_norms(e, dΩ) ./ (ul2norm, uh1norm)
end

function cdf_gradient(f, x, h=1e-4)
  manu_grad = zeros(length(x))
  x⁺, x⁻ = x[:], x[:]
  for i in eachindex(manu_grad)
    x⁺[i] += h
    x⁻[i] -= h

    manu_grad[i] = (f(x⁺) - f(x⁻)) / (2 * h)

    x⁺[i] -= h
    x⁻[i] += h
  end
  manu_grad
end

function _determine_compute_flag(F, G)
  if G === nothing
    return Int(lossonly)
  end
  if F === nothing
    return Int(gradonly)
  end
  return Int(both)
end

function _compute_loss_or_grad_or_both(flag, loss, θ)
  if flag == Int(lossonly)
    j, g = loss(θ), nothing
  elseif flag == Int(gradonly)
    j, (g,) = nothing, Zygote.gradient(loss, θ)
  else
    j, (g,) = Zygote.withgradient(loss, θ)
  end
  j, g
end