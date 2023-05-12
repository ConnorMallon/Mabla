module PostprocUtils

"""
This should bundle all the required results from NN approximation via
optimization, so we that we can analyze the results and plot the variables
of interest.
"""
struct NNApproxOptTrace{
  F<:AbstractFloat, U<:CellField, T<:Triangulation}

  uh::U
  Ω::T
  cb_freq::Int # callback probe frequency
  Θ::Matrix{F} # Matrix with each column as θ collected over epochs
  loss_optimal::Float64
  history_loss::Vector{Float64}
  history_g_norm::Vector{Float64}
  history_loss_validation::Vector{Float64}
  history_L2error::Vector{Float64}
  history_H1error::Vector{Float64}
  final_loss_test::Float64
  final_L2err_test::Float64
  final_H1err_test::Float64
  history_ADAM_epochs::Vector{NTuple{2,Int}}
  history_QNOptim_epochs::Vector{NTuple{2,Int}}
  total_num_epochs::Int
end

end # module
