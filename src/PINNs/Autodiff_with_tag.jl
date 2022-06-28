#=
An other thing as well, when computing the gradient(f,uh)  for there case where
f involves gradients or higher-order derivatives with uh  formed by basis
which are not linear combination of polynomials, I have come across an issue
relating to the order of the tags ERROR: Cannot determine ordering of Dual tags
ForwardDiff.Tag . I have a temporary fix for it, which works well - I have
tested by changing the ForwardDiff.Tag  to be a dummy function instead of
nothing  in src\Arrays\Autodiff.jl

Ofcourse introducing a tag introduces tag checking and which is absent when
the there no tag (having nothing) which might make things very very slightly slower but is absolutely essential in case of basis were the spatial derivatives need to done in ForwardDiff way and cannot be done directly as in
the case of FE basis. This is the case with TrainbleModelCellField

https://juliadiff.org/ForwardDiff.jl/latest/user/advanced.html#Custom-tags-and-tag-checking-1
=#

function special_unique()
  nothing
end

function autodiff_array_gradient_tag(a,i_to_x)
  i_to_cfg = lazy_map(Mabla.ConfigMapTag(ForwardDiff.gradient),i_to_x)
  i_to_xdual = lazy_map(Mabla.DualizeMapTag(ForwardDiff.gradient),i_to_x)
  i_to_ydual = a(i_to_xdual)
  i_to_result = lazy_map(Mabla.AutoDiffMapTag(ForwardDiff.gradient),i_to_ydual,i_to_x,i_to_cfg)
  i_to_result
end

function autodiff_array_jacobian_tag(a,i_to_x)
  i_to_cfg = lazy_map(Mabla.ConfigMapTag(ForwardDiff.jacobian),i_to_x)
  i_to_xdual = lazy_map(Mabla.DualizeMapTag(ForwardDiff.jacobian),i_to_x)
  i_to_ydual = a(i_to_xdual)
  i_to_result = lazy_map(Mabla.AutoDiffMapTag(ForwardDiff.jacobian),i_to_ydual,i_to_x,i_to_cfg)
  i_to_result
end

function autodiff_array_hessian_tag(a,i_to_x)
  agrad = i_to_y -> autodiff_array_gradient_tag(a,i_to_y)
  autodiff_array_jacobian_tag(agrad,i_to_x)
end

function autodiff_array_gradient_tag(a,i_to_x,j_to_i)
  i_to_xdual = lazy_map(Mabla.DualizeMapTag(ForwardDiff.gradient),i_to_x)
  j_to_ydual = a(i_to_xdual)
  j_to_x = lazy_map(Reindex(i_to_x),j_to_i)
  j_to_cfg = lazy_map(Mabla.ConfigMapTag(ForwardDiff.gradient),j_to_x)
  j_to_result = lazy_map(Mabla.AutoDiffMapTag(ForwardDiff.gradient),j_to_ydual,j_to_x,j_to_cfg)
  j_to_result
end

function autodiff_array_jacobian_tag(a,i_to_x,j_to_i)
  i_to_xdual = lazy_map(Mabla.DualizeMapTag(ForwardDiff.jacobian),i_to_x)
  j_to_ydual = a(i_to_xdual)
  j_to_x = lazy_map(Reindex(i_to_x),j_to_i)
  j_to_cfg = lazy_map(Mabla.ConfigMapTag(ForwardDiff.jacobian),j_to_x)
  j_to_result = lazy_map(Mabla.AutoDiffMapTag(ForwardDiff.jacobian),j_to_ydual,j_to_x,j_to_cfg)
  j_to_result
end

function autodiff_array_hessian_tag(a,i_to_x,i_to_j)
  agrad = i_to_y -> autodiff_array_gradient_tag(a,i_to_y,i_to_j)
  autodiff_array_jacobian_tag(agrad,i_to_x,i_to_j)
end

struct ConfigMapTag{F} <: Gridap.Arrays.Map
 f::F
end

# TODO Prescribing long chunk size can lead to slow compilation times!
function Gridap.Arrays.return_cache(k::ConfigMapTag{typeof(ForwardDiff.gradient)},x)
  cfg = ForwardDiff.GradientConfig(special_unique,x,ForwardDiff.Chunk{length(x)}())
  cfg
end

function Gridap.Arrays.return_cache(k::ConfigMapTag{typeof(ForwardDiff.jacobian)},x)
  cfg = ForwardDiff.JacobianConfig(special_unique,x,ForwardDiff.Chunk{length(x)}())
  cfg
end

function Gridap.Arrays.evaluate!(cfg,k::ConfigMapTag,x)
  cfg
end

struct DualizeMapTag{F} <: Gridap.Arrays.Map
 f::F
end

function Gridap.Arrays.return_cache(k::DualizeMapTag,x)
  Gridap.Arrays.return_cache(ConfigMapTag(k.f),x)
end

function Gridap.Arrays.evaluate!(cfg,k::DualizeMapTag,x)
  xdual = cfg.duals
  ForwardDiff.seed!(xdual, x, cfg.seeds)
  xdual
end

struct AutoDiffMapTag{F} <: Gridap.Arrays.Map
  f::F
end

function Gridap.Arrays.return_cache(k::AutoDiffMapTag,ydual,x,cfg::ForwardDiff.GradientConfig{T}) where T
  ydual isa Real || throw(ForwardDiff.GRAD_ERROR)
  result = similar(x, ForwardDiff.valtype(ydual))
  result
end

function Gridap.Arrays.evaluate!(result,k::AutoDiffMapTag,ydual,x,cfg::ForwardDiff.GradientConfig{T}) where T
  Gridap.Helpers.@notimplementedif ForwardDiff.chunksize(cfg) != length(x)
  Gridap.Helpers.@notimplementedif length(result) != length(x)
  result = ForwardDiff.extract_gradient!(T, result, ydual)
  return result
end

function Gridap.Arrays.return_cache(k::AutoDiffMapTag,ydual,x,cfg::ForwardDiff.JacobianConfig{T,V,N}) where {F,T,V,N}
  ydual isa AbstractArray || throw(ForwardDiff.JACOBIAN_ERROR)
  result = similar(ydual, ForwardDiff.valtype(eltype(ydual)), length(ydual), N)
  result
end

function Gridap.Arrays.evaluate!(result,k::AutoDiffMapTag,ydual,x,cfg::ForwardDiff.JacobianConfig{T,V,N}) where {F,T,V,N}
  Gridap.Helpers.@notimplementedif ForwardDiff.chunksize(cfg) != length(x)
  Gridap.Helpers.@notimplementedif size(result,2) != length(x)
  ForwardDiff.extract_jacobian!(T, result, ydual, N)
  ForwardDiff.extract_value!(T, result, ydual)
  return result
end
