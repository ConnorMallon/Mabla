# module ManualDFNNDerivatives
  using Flux
  using .NNlib
  using Gridap
  using LinearAlgebra
  using Test
  using ForwardDiff
  using ReverseDiff
  using BenchmarkTools
  using Mabla
  using Zygote

  # The code in this module is based on the mathematical expressions derived in
  # https://doi.org/10.1007/s00291-022-00672-1

  function build_flux_dfnn(input_size,
                           output_size,
                           num_hidden_layers,
                           neurons_x_layer::Integer)
    neurons_x_layers = [neurons_x_layer for i=1:num_hidden_layers]
    push!(neurons_x_layers,output_size)
    activation_x_layers=Vector{Function}([tanh_fast for i=1:num_hidden_layers])
    push!(activation_x_layers,identity)
    build_flux_dfnn(input_size,
                    num_hidden_layers,
                    neurons_x_layers,
                    activation_x_layers)
  end


  function build_flux_dfnn(input_size,
                          num_hidden_layers,
                          neurons_x_layer::Vector,
                          activation_x_layer::Vector)
    arch=[]
    arch=push!(arch,Dense(input_size,
                          neurons_x_layer[1],
                          activation_x_layer[1]))
    for j=2:num_hidden_layers+1
      push!(arch,Dense(neurons_x_layer[j-1],
                        neurons_x_layer[j],
                        activation_x_layer[j]))
    end
    f64(Chain(arch...))
  end

  # Required because instructions like dfnn.layers[i].weight
  # involve dynamic memory allocation, with the higher the i
  # the higher the memory allocation (as of today v0.13.11)
  function _allocate_dfnn_pointers(dfnn)
    T = eltype(dfnn.layers[1].bias)
    nls=length(dfnn.layers)
    ws = Vector{Matrix{T}}(undef,nls)
    bs = Vector{Vector{T}}(undef,nls)
    σs = Vector{Function}(undef,nls)
    for i=1:nls
      li=dfnn.layers[i]
      ws[i] = li.weight
      bs[i] = li.bias
      σs[i] = li.σ
    end
    (ws,bs,σs)
  end

  # Required for the application of the forward pass to several inputs at once
  function _allocate_fwd_pass_cache(pointers,dfnn,x0::Matrix)
    num_inputs=size(x0,2)
    T = eltype(dfnn.layers[1].bias)
    (ws,_,_)=pointers
    xi = Vector{Matrix{T}}(undef,length(dfnn.layers))
    for i=1:length(dfnn.layers)
     xi[i] = Matrix{T}(undef,size(ws[i],1),num_inputs)
    end
    xi
  end

  function _allocate_fwd_pass_cache(pointers,dfnn,x0::Vector)
    # Optimization (???): Replace array of arrays by Gridap.Arrays.Table
    # Might this help us to increase data locality?
    T = eltype(dfnn.layers[1].bias)
    (ws,_,_)=pointers
    xi = Vector{Vector{T}}(undef,length(dfnn.layers))
    for i=1:length(dfnn.layers)
      xi[i] = Vector{T}(undef,size(ws[i],1))
    end
    xi
  end

  function _fwd_pass(dfnn, x0)
      _fwd_pass!(nothing,dfnn,x0)
  end

  function _fwd_pass!(cache::Nothing, dfnn, x0::Array{T,N}) where {T,N}
    @assert N==1 || N==2
    pointers=_allocate_dfnn_pointers(dfnn)
    cache1 = _allocate_fwd_pass_cache(pointers,dfnn,x0)
    cache2 = _allocate_fwd_pass_cache(pointers,dfnn,x0)
    _fwd_pass!((cache1,cache2,pointers),dfnn,x0)
  end

  @inline function _fwd_pass_step!(xout1,
                                  xout2,
                                  weight,
                                  bias,
                                  activation,
                                  xin)
    mul!(xout1, weight, xin)
    @. xout1 = xout1 + bias
    @. xout2 = activation(xout1)
  end

  function _fwd_pass!(cache, dfnn, x0::Array{TX}) where TX
    # T = eltype(dfnn.layers[1].bias)
    # @assert T == TX
    cache1,cache2,pointers=cache
    (ws,bs,σs) = pointers
    _fwd_pass_step!(cache1[1],
                    cache2[1],
                    ws[1],
                    bs[1],
                    σs[1],
                    x0)
    for i=2:length(dfnn.layers)
      _fwd_pass_step!(cache1[i],
                      cache2[i],
                      ws[i],
                      bs[i],
                      σs[i],
                      cache2[i-1])
    end
    last(cache[2]), cache
  end

  function _allocate_bck_pass_cache(pointers,dfnn,x0::Vector)
    # Optimization (???): Replace array of arrays by Gridap.Arrays.Table
    # Might this help us to increase data locality?
    T = eltype(dfnn.layers[1].bias)
    (ws,_,_) = pointers
    adjoints   = Vector{Matrix{T}}(undef,length(dfnn.layers))
    new_chains = Vector{Matrix{T}}(undef,length(dfnn.layers))
    for i=length(dfnn.layers):-1:1
      # adjoints[i] stores dxL/dx_{i-1}, with L the number of layers
      adjoints[i] = Matrix{T}(undef,
                              size(ws[end],1),
                              size(ws[i],2))
      # new_chain[i] stores dx_{i}/dx_{i-1}
      new_chains[i] = Matrix{T}(undef,
                                size(ws[i],1),
                                size(ws[i],2))
    end
    adjoints, new_chains
  end

  # Required for the application of the backward pass to several inputs at once
  function _allocate_bck_pass_cache(pointers,dfnn,x0::Matrix)
    T = eltype(dfnn.layers[1].bias)
    num_inputs=size(x0,2)
    (ws,_,_) = pointers
    adjoints   = Vector{Array{T,3}}(undef,length(dfnn.layers))
    new_chains = Vector{Array{T,3}}(undef,length(dfnn.layers))
    for i=length(dfnn.layers):-1:1
      # adjoints[i] stores dxL/dx_{i-1}, with L the number of layers
      adjoints[i] = Array{T,3}(undef,
                              size(ws[end],1),
                              size(ws[i],2),
                              num_inputs)
      # new_chain[i] stores dx_{i}/dx_{i-1}
      new_chains[i] = Array{T,3}(undef,
                                size(ws[i],1),
                                size(ws[i],2),
                                num_inputs)
    end
    adjoints, new_chains
  end

  function _bck_pass!(fwd_pass_cache, dfnn, x0)
    _bck_pass!(nothing, fwd_pass_cache, dfnn, x0)
  end

  function _bck_pass!(cache::Nothing, fwd_pass_cache, dfnn, x0::Array{T,N}) where {T,N}
    @assert N==1 || N==2
    _,_,pointers=fwd_pass_cache
    bck_pass_cache=_allocate_bck_pass_cache(pointers,dfnn,x0)
    _bck_pass!(bck_pass_cache,fwd_pass_cache,dfnn,x0)
  end

  # From my observations, does not actually represent great improvements versus
  # @. a = b*c
  @inline function _low_level_bcast!(a::Matrix{T},b::Vector{T},c::Matrix{T}) where {T}
     n=size(a,2)
     m=size(a,1)
     for j=1:n
      @inbounds @simd for i=1:m
           a[i,j] = b[i]*c[i,j]
         end
     end
  end

  # Is there a more efficient way of doing this?
  @inline function _low_level_bcast!(a::Array{T,3},b::Matrix{T},c::Matrix{T}) where {T}
    n=size(a,2)
    m=size(a,1)
    s=size(a,3)
    for k=1:s
        for j=1:n
           @inbounds @simd for i=1:m
              a[i,j,k] = b[i,k]*c[i,j]
           end
        end
    end
 end

 function mymul!(a::Matrix{T},b::Matrix{T},c::Matrix{T}) where {T}
    mul!(a,b,c)
 end

 # Is this the fastest option to performn this operation?
 # I dont have much idea. There seems to be one in MKL ...
 function mymul!(a::Array{T,3},b::Array{T,3},c::Array{T,3}) where {T}
   NNlib.batched_mul!(a,b,c)
 end

function _bck_pass!(cache, fwd_pass_cache, dfnn, x0)
    cache1,cache2,pointers=fwd_pass_cache
    (ws,bs,σs) = pointers
    adjoints, new_chains=cache
    for i=length(dfnn.layers):-1:1
      # Concern1: Not sure whether rhs involves memory allocation. I think so. To confirm.
      #           How can we minimize memory consumption here?
      # Concern2: We are calling ForwardDiff to compute the ordinary derivative of the activation
      #           function, entry-wise. Is this efficient? Can be done more efficiently?
      # Comments: I tried to use ForwardDiff.DerivativeConfig and ForwardDiff.derivative! without success. as far as I understood
      #           these methods require the output to be a vector, even in the degenerated case in which
      #           the function to be derived actually returns an scalar!
      @. cache1[i] = ForwardDiff.derivative(σs[i],cache1[i])
      if (i==length(dfnn.layers))
        #@. adjoints[i] = cache1[i] * ws[i]
        _low_level_bcast!(adjoints[i],cache1[i],ws[i])
      else
        #@. new_chains[i] = cache1[i] * ws[i]
        _low_level_bcast!(new_chains[i],cache1[i],ws[i])
        mymul!(adjoints[i],adjoints[i+1],new_chains[i])
      end
    end
    first(adjoints), cache
  end

  function fast_jacobian(dfnn,x0)
     _,fwd_pass_cache=_fwd_pass(dfnn,x0)
     result,bck_pass_cache=_bck_pass!(fwd_pass_cache,dfnn,x0)
     result,(fwd_pass_cache,bck_pass_cache)
  end

  function fast_jacobian!(cache,dfnn,x0)
    (fwd_pass_cache,bck_pass_cache) = cache
    _,fwd_pass_cache=_fwd_pass!(fwd_pass_cache,dfnn,x0)
    result,bck_pass_cache=_bck_pass!(bck_pass_cache,fwd_pass_cache,dfnn,x0)
    result,(fwd_pass_cache,bck_pass_cache)
  end

  function time_and_test_jacobians(input_size,output_size,num_hidden_layers,neurons_x_layer)
    dfnn=build_flux_dfnn(input_size,output_size,num_hidden_layers,neurons_x_layer)

    x=rand(input_size)
    jout,jcache=fast_jacobian(dfnn,x)
    @btime jout,jcache=fast_jacobian!($jcache,$dfnn,$x)

    jauto=ForwardDiff.jacobian(dfnn,x)
    @btime jauto=ForwardDiff.jacobian($dfnn,$x)
    @assert norm(jout-jauto) < 1.0e-12

    jauto=ReverseDiff.jacobian(dfnn,x)
    @btime jauto=ReverseDiff.jacobian($dfnn,$x)
    @assert norm(jout-jauto) < 1.0e-12
  end

  function time_and_test_jacobians(input_size,output_size,num_hidden_layers,neurons_x_layer, num_collocation_points)
    dfnn=build_flux_dfnn(input_size,output_size,num_hidden_layers,neurons_x_layer)
    x0=rand(input_size,num_collocation_points)
    output_batch,batch_fwd_pass_cache=_fwd_pass(dfnn,x0)
    test_selected_input=rand(1:size(x0,2))

    output_selected_input,fwd_pass_cache_selected_input=_fwd_pass(dfnn,x0[:,test_selected_input])
    tol=1.0e-12
    @test norm(output_batch[:,test_selected_input]-output_selected_input) < tol

    output_batch,batch_bck_pass_cache=
        _bck_pass!(batch_fwd_pass_cache, dfnn, x0)

    output_selected_input,bck_pass_cache_selected_input=
        _bck_pass!(fwd_pass_cache_selected_input, dfnn, x0[:,test_selected_input])

    @test norm(output_selected_input-output_batch[:,:,test_selected_input]) < tol
  end

  num_collocation_points  = 4 # 4 quad points
  input_size  = 3 # 3D space
  output_size = 3 # tensor-valued field
  num_hidden_layers = 5
  neurons_x_layer = 50
  time_and_test_jacobians(input_size,output_size,num_hidden_layers,neurons_x_layer,num_collocation_points)

  # input_size  = 3 # 3D space
  # output_size = 1 # scalar-valued field
  # num_hidden_layers=1
  # neurons_x_layer=2
  # dfnn=build_flux_dfnn(input_size,output_size,num_hidden_layers,neurons_x_layer)

  # params=Flux.params(dfnn)
  # θ, _ = Flux.destructure(dfnn) # destructured NN model
  # println(θ)
  # num_collocation_points=1
  # x=rand(input_size)#,num_collocation_points)

  # jout,jcache=fast_jacobian(dfnn,x)
  # function loss_manual_spatial_derivs(θ)
  #   Mabla.θtoParamscopy!(params,θ)
  #   jout, _ = fast_jacobian!(jcache,dfnn,x)
  #   sum(jout'⋅jout)
  # end

  # function loss_auto_spatial_derivs(θ::Vector{Float64})
  #   Mabla.θtoParamscopy!(params,θ) # Update NN params
  #   jauto=ForwardDiff.jacobian(dfnn,x)
  #   sum(jauto'⋅jauto)
  # end

  # # Tried to pursue this approach ... but abandoned it
  # # It is quite dirty ... as it involves the definition of
  # # another variant of the loss function to work with
  # # dual numbers
  # # function loss_auto_spatial_derivs(θ::Vector{<:ForwardDiff.Dual})
  # #  Gridap.Helpers.@notimplemented
  # # end

  # # Tried to pursue this approach ... but abandoned it
  # # The same as above but with ForwardDiff. Not the way to go.
  # #function loss_auto_spatial_derivs(θ::ReverseDiff.TrackedArray)
  # #  Gridap.Helpers.@notimplemented
  # #end

  # @assert loss_auto_spatial_derivs(θ)        ≈ loss_manual_spatial_derivs(θ)
  # @assert loss_auto_spatial_derivs(θ .+ 0.1) ≈ loss_manual_spatial_derivs(θ .+ 0.1)
  # @assert loss_auto_spatial_derivs(θ .+ 0.2) ≈ loss_manual_spatial_derivs(θ .+ 0.2)
  # @assert loss_auto_spatial_derivs(θ .+ 0.3) ≈ loss_manual_spatial_derivs(θ .+ 0.3)

  # Zygote.gradient(loss_auto_spatial_derivs,θ)      # Fails! (mutating arrays!!!)
  # ForwardDiff.gradient(loss_auto_spatial_derivs,θ) # Fails!
  # ReverseDiff.gradient(loss_auto_spatial_derivs,θ) # Fails!
# end
