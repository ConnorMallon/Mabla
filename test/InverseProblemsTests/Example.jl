module ExampleInverseProblem

# Parameter indepdendent part of the problem

order = 2
reffe = ReferenceFE(lagrangian, Float64, order)
model = GmshDiscreteModel(file)
residual_cal = ResidualCalculator(uh_ph_to_rh, V0)V0 = TestFESpace(model, reffe, dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
Ω = Triangulation(model)
dΩ = Measure(Ω, 2 * order)
Γ = BoundaryTriangulation(Ω, tags=["neumann_surface"])
dΓ = Measure(Γ, 2 * order)
n_Γ = get_normal_vector(Γ)
dv = get_fe_basis(V0)
p_x_to_v(p, x) = p[1] + p[2] * x[1] + p[3] * x[2]
Ug = TrialFESpace(V0, 0.0)
g(x) = 2x[1] + 3x[2]
uh_ph_to_rh(uh, ph) = ∫(∇(dv) ⋅ (ph * ∇(uh)))dΩ - ∫(g * dv)dΓ
Ph = TestFESpace(model, reffe, dirichlet_tags=["dirichlet_points", "dirichlet_surfaces"])
# Initialise r⃗

res(uh,ph) = ∫(∇(dv) ⋅ (ph * ∇(uh)))dΩ - ∫(g * dv)dΓ

function res(p⃗,u⃗)
  p⃗_to_ph = # ...
  u⃗_to_uh = # ...
  res(uh,ph) = ∫(∇(dv) ⋅ (ph * ∇(uh)))dΩ - ∫(g * dv)dΓ
end


p⃗_to_Ug = TrialFESpace(V0, uD(p⃗))
ResidualCalculator{DirichletParam}(V0,res,p⃗_to_Ug)

res(uh,ph) = ∫(∇(dv) ⋅ (ph * ∇(uh)))dΩ - ∫(g * dv)dΓ
p⃗_to_Ug = TrialFESpace(V0, uD(p⃗))

ResidualCalculator(; test_space=V0, residual=uh_ph_to_rh,
p⃗_to_ph=p⃗_to_ph, p⃗_to_trial_space=p⃗_to_Ug )
# ResidualCalculator{DirichletResidual}

ResidualCalculator(; test_space=V0, residual=uh_ph_to_rh,
p⃗_to_ph=p⃗_to_ph, trial_space=Ug )
# ResidualCalculator{ConstantResidual}

res(uh,p⃗) = ∫(∇(dv) ⋅ (p⃗ * ∇(uh)))dΩ - ∫(g * dv)dΓ
ResidualCalculator(; test_space=V0, residual=uh_ph_to_rh,
trial_space=Ug )
# ResidualCalculator{ConstantResidual}

# ResidualCalculator{Type of test, trial, params}

struct ResidualCalculator{U,V,P}
  trial_space::U
  test_space::V
  param_space::P
  residual # (p::P,u::U,v::V) -> R
end

R(U,P)


# R(P) = R(U,P)
struct ParamToResidual{R}
  r::ResidualCalculator
end

# R(U) = R(U,P)
struct DOFsToResidual{R}
  r::ResidualCalculator
end


# R(p⃗,u⃗)
# DiffParams     # Connor, rrule over ParamToResidual
# DiffParamsDOFs # Wei, rrule over ResidualCalculator
# DiffDOFs       # Wei, rrule over DOFsToResidual

# Constructor with different options
# res does / does not depend on p⃗ (ph is / is not needed)
# Ug depends / does not depend on p⃗
# Traits for ResidualCalculator "DirichletParam", "ResidualParam", ...

# ResidualCalculator{FormResidual} (uh(UF),ph(P))
# ResidualCalculator{FormDirichletResidual} (uh(UF,UD(P)),P)

# Linear, Nonlinear

# abstract type ResidualType
# struct FormResidual <: ResidualType
# struct FormDirichletResidual <: ResidualType
#
# struct ResidualCalculator{T} where T <: ResidualType

# Reverse rule of Residual Calculator

# ResidualCalculator{DirichletConstant}(V0,p⃗_to_ph,Ug)


function update_residual!(ResidualCalculator{FormResidual},p⃗,u⃗) # ph, Dirichlet not parameterised
  ph = interpolate_everywhere(Ph,p⃗)
  uh = FEFunction(Ug,u⃗) # ParamFunctionInterpolator
  r⃗ = ResidualVector(uh_ph_to_rh,Ug,Ph,uh,ph) # ...
  return r⃗
end

function update_residual!(ResidualCalculator{FormDirichletResidual},p⃗,u⃗) # ph, Dirichlet not parameterised
  p⃗_to_ph(p⃗)
  uD = uD(p⃗)
  uh = FEFunction(Ug,u,uD) # ParamFunctionInterpolator
  r⃗ = ResidualVector(uh_ph_to_rh,Ug,Ph,uh,ph) # ...
  return r⃗
end

# Implement reverse rules for each case from p⃗,u⃗ to r⃗
# ...

# Similar for MeasureOperator{MeasureType}
# PointEvaluation <: MeasureType


end



module ExampleAdjoint

using Gridap
using Gridap.FESpaces

# Manufactured solution
q̂(x) = 1.0 + x[1] + x[2]
û(x) = x[1] + 3*x[2]
σ̂(x) = q̂(x)*∇(û)(x)
f(x) = -(∇⋅σ̂)(x)

# Polynomial prior
q(p,x) = 1.0 + p[1] + p[2]*x[1] + p[3]*x[2]
dqdp(p,x) = ∇(k->q(k,x))(p)

# Target params
const p̂ = VectorValue(0,1,1)

function main(;cells=(10,10))

  # Geometry
  domain = (0,1,0,1); cells = (10,10)
  model = CartesianDiscreteModel(domain,cells)

  #FESpaces
  order_u = 1
  reffe_u = ReferenceFE(lagrangian,Float64,order_u)
  V = TestFESpace(model,reffe_u,dirichlet_tags="boundary")
  U = TrialFESpace(V,û)
  order_q = 1
  reffe_q = ReferenceFE(lagrangian,Float64,order_q)
  reffe_dqdp = ReferenceFE(lagrangian,typeof(p̂),order_q)
  Q = FESpace(model,reffe_q)

  # Integration
  Ω = Triangulation(model)
  dΩ = Measure(Ω,2*order_u)

  # Objective function.
  # I.e. the l2 error wrt the "target" u.
  # It returns a cell-wise value.
  # The actual objective is computed as sum(f(u))
  j(u) = ∫( abs2(u-û) )dΩ

  # Conductivity-dependent weak form
  a(q,u,v) =  ∫( ∇(v)⋅(q*∇(u)) )dΩ
  l(v) = ∫( v*f )dΩ

  function uh_to_j(uh)
    sum(j(uh))
  end

  function uh_to_j_rrule(uh)
    function uh_to_j_pullback(dj)
      dfdu = ∇(j)(uh)
      b = assemble_vector(dfdu,V)
      dj*b
    end
    uh_to_j(uh), uh_to_j_pullback
  end

  function qh_to_uh(qh)
    op = AffineFEOperator((u,v)->a(qh,u,v),l,U,V)
    uh = solve(op)
    uh
  end

  function qh_to_uh_rrule(qh)
    # Direct problem
    op = AffineFEOperator((u,v)->a(qh,u,v),l,U,V)
    uh = solve(op)
    function qh_to_uh_pullback(duh)
      # Adjoint solve (assuming A self-adjoint)
      A = get_matrix(op)
      λh = FEFunction(V,A\duh)
      # Sensitivity wrt qh
      dadqh = ∇(q->a(q,uh,λh))(qh)
      vals = -1*assemble_vector(dadqh,Q)
      FEFunction(Q,vals)
    end
    uh, qh_to_uh_pullback
  end

  function p_to_qh(p)
    qh = interpolate(x->q(p,x),Q)
  end

  function p_to_qh_rrule(p)
    function p_to_qh_pullback(dqh)
      cell_dqh = get_cell_dof_values(dqh)
      cf = CellField(x->dqdp(p,x),Ω)
      x = get_cell_points(get_cell_dof_basis(Q))
      cell_dqhdp = cf(x)
      cell_dq = lazy_map(cell_dqh,cell_dqhdp) do dqh, dqhdp
        m = zero(p̂)
        for i in 1:length(dqh)
          m += dqhdp[i]*dqh[i]
        end
        m
      end
      dp = sum(cell_dq)
      dp
    end
    p_to_qh(p), p_to_qh_pullback
  end

  function p_to_j(p)
    qh = p_to_qh(p)
    uh = qh_to_uh(qh)
    uh_to_j(uh)
  end

  function j_and_djdp(p)
    qh, qh_pullback = p_to_qh_rrule(p)
    uh, uh_pullback = qh_to_uh_rrule(qh)
    jp, j_pullback = uh_to_j_rrule(uh)
    dj = 1.0
    duh = j_pullback(dj)
    dqh = uh_pullback(duh)
    dp = qh_pullback(dqh)
    jp, dp
  end

  @show p_to_j(p̂)
  @show j_and_djdp(p̂)

  #writevtk(Ω,"results",cellfields=["û"=>û,"q̂"=>q̂])

end

end # module
