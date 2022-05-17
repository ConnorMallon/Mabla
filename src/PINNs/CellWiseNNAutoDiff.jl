# f(uh)=∫(u-uh)*(u-uh)dΩ
function Gridap.gradient(f::Function,uh::TrainableModelCellField)
    fuh=f(uh)
    _gradient(f,uh,fuh)
end

function _gradient(f,uh::TrainableModelCellField,fuh::Gridap.CellData.DomainContribution)
  terms = Gridap.CellData.DomainContribution()
  for trian in Gridap.CellData.get_domains(fuh)
    g = _change_argument(Gridap.gradient,f,trian,uh)
    cell_u = get_cell_params_values(uh)
    cell_id = Gridap.FESpaces._compute_cell_ids(uh,trian)
    # cell_grad = Gridap.Arrays.autodiff_array_gradient(g,cell_u,cell_id)
    cell_grad = Mabla.autodiff_array_gradient_tag(g,cell_u,cell_id)
    Gridap.CellData.add_contribution!(terms,trian,cell_grad)
  end
  terms
end

function _change_argument(::typeof(Gridap.gradient),
                          f,
                          trian,
                          uh::TrainableModelCellField{DS,<:FluxModel}) where {DS}
  function g(cell_u)
    cell_field=collect(lazy_map(FluxModel, lazy_map( (x,y)->x.ds_nn_model(y),
                                  uh.cell_field, cell_u)))
    tmcf=TrainableModelCellField(cell_field,trian,DS())
    cell_grad = f(tmcf)
    Gridap.CellData.get_contribution(cell_grad,trian)
  end
  g
end

# Have to also write Hessian for 2nd order optimization if required
#= currently the following doesn't work which is crucial for usage

function test_loss(uh)
  ∫(Gridap.laplacian(uh))*dΩ
end

Gridap.gradient(test_loss, uh) # error with huge stack trace

may be we can see the through which it goes when uh is an FEFunction

where uh is TrainableModelCellField

one of the problems is
julia> which(Gridap.laplacian, (TrainableModelCellField,))
laplacian(f) in Gridap.Fields at /home/kishore/.julia/packages/Gridap/kce3i/src/Fields/DiffOperators.jl:72

It doesn't hit the method we wrote for FluxModel

julia> VSCodeServer.@enter Gridap.laplacian(uh)


julia> VSCodeServer.@enter Gridap.gradient(uh)

Gradient goes through the path we have written but not laplacian

julia> which(Gridap.CellData.laplacian, (TrainableModelCellField,))
laplacian(a::CellField) in Gridap.CellData at /home/kishore/.julia/packages/Gridap/kce3i/src/CellData/CellFields.jl:428

∇∇(tmcf)(Point(0.1)) gives Internal Error: Cannot determine ordering of Dual tags

julia> testfunc(uh) = ∫((gradient(uh)⋅gradient(uh)))*dΩ
testfunc (generic function with 1 method)

julia> testfunc(uh)
DomainContribution()

julia> gradient(uh)⋅gradient(uh)
OperationCellField():
 num_cells: 5
 DomainStyle: ReferenceDomain()
 Triangulation: BodyFittedTriangulation()
 Triangulation id: 3111865093500407020

julia> @which gradient(uh)⋅gradient(uh)
dot(a::CellField, b::CellField) in Gridap.CellData at /home/kishore/.julia/packages/Gridap/kce3i/src/CellData/CellFields.jl:628

julia> Gridap.gradient(testfunc,uh)
ERROR:

It is not possible to perform the operation "dot" on the given cell fields.

See the caught error for more information. (If you are using the Visual
Studio Code REPL you might not see the caught error, please use the
command-line REPL instead).

caused by: Cannot determine ordering of Dual tags ForwardDiff.Tag{Mabla.var"#8#11"{FluxModel{ForwardDiff.Dual{Nothing, Float32, 141}, Chain{Tuple{Dense{typeof(tanh), Matrix{ForwardDiff.Dual{Nothing, Float32, 141}}, Vector{ForwardDiff.Dual{Nothing, Float32, 141}}}, Dense{typeof(tanh), Matrix{ForwardDiff.Dual{Nothing, Float32, 141}}, Vector{ForwardDiff.Dual{Nothing, Float32, 141}}}, Dense{typeof(identity), Matrix{ForwardDiff.Dual{Nothing, Float32, 141}}, Vector{ForwardDiff.Dual{Nothing, Float32, 141}}}}}, Flux.var"#66#68"{Chain{Tuple{Dense{typeof(tanh), Matrix{ForwardDiff.Dual{Nothing, Float32, 141}}, Vector{ForwardDiff.Dual{Nothing, Float32, 141}}}, Dense{typeof(tanh), Matrix{ForwardDiff.Dual{Nothing, Float32, 141}}, Vector{ForwardDiff.Dual{Nothing, Float32, 141}}}, Dense{typeof(identity), Matrix{ForwardDiff.Dual{Nothing, Float32, 141}}, Vector{ForwardDiff.Dual{Nothing, Float32, 141}}}}}}, Int64}}, Float64} and Nothing

I guess this is because Gridap autodiff_array_xxx  doesn't seem to use any tags
11:04
ForwardDiff.Tag to differentiate between derivatives

=#
