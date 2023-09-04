import MPI, Zygote, Optim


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