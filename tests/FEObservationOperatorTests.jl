module FEObservationOperatorSecondOrderTests

using Test, Gridap, Mabla, Mabla.FEINNs
using FiniteDifferences
using Zygote
using ForwardDiff
using ChainRulesCore

# FE setup
order = 1
xmax = ymax = 1.0
dom = (0, xmax, 0, ymax)
el_size = (4, 4)
model = CartesianDiscreteModel(dom, el_size)
Ω = Triangulation(model)
dΩ = Measure(Ω, 2 * order)
reffe_scalar = ReferenceFE(lagrangian, Float64, order)
V = TestFESpace(model, reffe_scalar; dirichlet_tags = [1, 2, 3, 4, 5, 6])
U = TrialFESpace(V, 0.0)

# Observation operator setup
np = 8
pts = [Point(rand(2)...) for _ in 1:np]  # random observation points in [0,1]²
obsop = FEObservationOperator(pts, U)

#####################################################################
# Dual pushforward test: free_vals_dual -> obs_vals_dual
#####################################################################

free_vals = rand(num_free_dofs(U))
ṗ = rand(num_free_dofs(U))

# Manual dual construction

T = ForwardDiff.Tag((),typeof(free_vals))
free_valsᵋ = map(free_vals, ṗ) do v, p
    ForwardDiff.Dual{T}(v, p)
end

# Forward pass with duals
obs_valsᵋ = obsop(free_valsᵋ)

# Extract primal and tangent
obs_vals_primal = ForwardDiff.value.(obs_valsᵋ)
obs_vals_tangent = ForwardDiff.partials.(obs_valsᵋ, 1)

# Reference: primal forward pass
obs_vals_ref = obsop(free_vals)
@test obs_vals_primal ≈ obs_vals_ref

# Reference: tangent forward pass via finite differences
∂obs_∂u_FD = FiniteDifferences.jacobian(central_fdm(5, 1), obsop, free_vals)[1]
obs_vals_tangent_FD = ∂obs_∂u_FD * ṗ
@test obs_vals_tangent ≈ obs_vals_tangent_FD rtol = 1e-7

#####################################################################
# Dual pullback test: adjoint_parent_dual -> free_vals_dual
#####################################################################

# Test through Zygote first to get a reference adjoints
function obs_sum(u)
    sum(obsop(u))
end

# Compute primal adjoint via Zygote
_, pb_zygote = Zygote.pullback(obs_sum, free_vals)
free_vals_bar_ref = pb_zygote(1.0)[1]

# Now test via the rrule directly with Zygote
free_vals_bar_rrule = Zygote.gradient(obs_sum, free_vals)[1]
@test free_vals_bar_rrule ≈ free_vals_bar_ref

# Test forward-over-reverse: construct Dual cotangent
adjoint_parent = ones(np)
adjoint_parent_tangent = rand(np)

T = ForwardDiff.Tag((), typeof(adjoint_parent))
adjoint_parentᵋ = map(adjoint_parent, adjoint_parent_tangent) do v, p
    ForwardDiff.Dual{T}(v, p)
end

# Compute via pullback: pull through rrule
obs_vals, pb = ChainRulesCore.rrule(obsop, free_valsᵋ)
_, cotangent_dual = pb(adjoint_parentᵋ)

# Extract primal and tangent from cotangent
cotangent_primal = ForwardDiff.value.(cotangent_dual)
cotangent_tangent = ForwardDiff.partials.(cotangent_dual, 1)

# Reference: primal reverse pass
_, pb_primal = ChainRulesCore.rrule(obsop, free_vals)
cotangent_primal_ref = pb_primal(adjoint_parent)[2]
@test cotangent_primal ≈ cotangent_primal_ref

# Reference: tangent reverse pass via finite differences.
# The forward-over-reverse dual seeds perturb BOTH the primal input (free_vals, by ṗ,
# via free_valsᵋ) and the cotangent seed (adjoint_parent, by adjoint_parent_tangent, via
# adjoint_parentᵋ), so the FD reference must perturb both simultaneously along a single
# scalar α to match.
function pullback_result(α)
    u = free_vals + α * ṗ
    seed = adjoint_parent + α * adjoint_parent_tangent
    return ChainRulesCore.rrule(obsop, u)[2](seed)[2]
end

cotangent_tangent_FD = central_fdm(5, 1)(pullback_result, 0.0)
@test cotangent_tangent ≈ cotangent_tangent_FD rtol = 1e-6

#####################################################################
# Hessian-vector product via forward-over-reverse
#####################################################################

function loss_fn(u)
    obs_vals = obsop(u)
    return sum(obs_vals .* obs_vals)  # squared sum
end

# Gradient function
function grad_loss(u)
    return Zygote.gradient(loss_fn, u)[1]
end

# HVP via forward-over-reverse (ForwardDiff on top of Zygote)
hvp_for = ForwardDiff.derivative(α -> grad_loss(free_vals + α * ṗ), 0.0)

# HVP via finite differences
grad_fd = u -> FiniteDifferences.jacobian(central_fdm(5, 1), loss_fn, u)[1]
hvp_fd = FiniteDifferences.jacobian(central_fdm(5, 1), grad_fd, free_vals)[1] * ṗ

@test hvp_for ≈ hvp_fd rtol = 1e-5

#####################################################################
# Two-argument operator (with dirichlet values)
#####################################################################

diri_vals = rand(num_dirichlet_dofs(U))
dṗ_diri = rand(num_dirichlet_dofs(U))

T = ForwardDiff.Tag((), typeof(free_vals))
free_valsᵋ_2arg = map(free_vals, ṗ) do v, p
    ForwardDiff.Dual{T}(v, p)
end
diri_valsᵋ_2arg = map(diri_vals, dṗ_diri) do v, p
    ForwardDiff.Dual{T}(v, p)
end

# Forward pass with duals (two arguments)
obs_valsᵋ_2arg = obsop(free_valsᵋ_2arg, diri_valsᵋ_2arg)

# Extract primal and tangent
obs_vals_primal_2arg = ForwardDiff.value.(obs_valsᵋ_2arg)
obs_vals_tangent_2arg = ForwardDiff.partials.(obs_valsᵋ_2arg, 1)

# Reference: primal forward pass
obs_vals_ref_2arg = obsop(free_vals, diri_vals)
@test obs_vals_primal_2arg ≈ obs_vals_ref_2arg

# Reference: tangent forward pass via finite differences
obsop_2arg = (u_diri) -> begin
    u = u_diri[1:length(free_vals)]
    di = u_diri[length(free_vals)+1:end]
    obsop(u, di)
end
u_diri = vcat(free_vals, diri_vals)
ṗ_diri = vcat(ṗ, dṗ_diri)
∂obs_∂ud_FD = FiniteDifferences.jacobian(central_fdm(5, 1), obsop_2arg, u_diri)[1]
obs_vals_tangent_2arg_FD = ∂obs_∂ud_FD * ṗ_diri
@test obs_vals_tangent_2arg ≈ obs_vals_tangent_2arg_FD rtol = 1e-7

end  # module
