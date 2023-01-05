module ManualDFNNDerivatives
  using Flux
  using Gridap
  using LinearAlgebra
  using Test 
  using ForwardDiff
  using ReverseDiff
  using BenchmarkTools

  # The code in this module is based on the mathematical expressions derived in 
  # https://doi.org/10.1007/s00291-022-00672-1

  function build_flux_dfnn(input_size,
                          num_hidden_layers,
                          neurons_x_layer,
                          activation_x_layer)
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

  # Required for the application of the forward pass to several inputs at once
  function _allocate_fwd_pass_cache(dfnn,x0::Matrix)
      Gridap.Helpers.@notimplemented
  end 

  function _allocate_fwd_pass_cache(dfnn,x0::Vector,T=Float64)
    # Optimization (???): Replace array of arrays by Gridap.Arrays.Table
    # Might this help us to increase data locality?
    xi = Vector{Vector{T}}(undef,length(dfnn.layers))
    for i=1:length(dfnn.layers)
      xi[i] = Vector{T}(undef,size(dfnn.layers[i].weight,1))
    end 
    xi
  end 

  function _fwd_pass(dfnn, x0)
      _fwd_pass!(nothing,dfnn,x0)
  end 

  function _fwd_pass!(cache::Nothing, dfnn, x0::Vector{TX}) where TX
    cache1 = _allocate_fwd_pass_cache(dfnn,x0)
    cache2 = _allocate_fwd_pass_cache(dfnn,x0)
    _fwd_pass!((cache1,cache2),dfnn,x0)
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

  function _fwd_pass!(cache, dfnn, x0::Vector{TX}) where TX
    T  = Float64
    @assert T == TX
    cache1,cache2=cache  
    _fwd_pass_step!(cache1[1],
                    cache2[1],
                    dfnn.layers[1].weight,
                    dfnn.layers[1].bias,
                    dfnn.layers[1].σ,
                    x0)
    for i=2:length(dfnn.layers)
      _fwd_pass_step!(cache1[i],
                      cache2[i],
                      dfnn.layers[i].weight,
                      dfnn.layers[i].bias,
                      dfnn.layers[i].σ,
                      cache2[i-1])
    end
    last(cache[2]), cache
  end 

  function _allocate_bck_pass_cache(dfnn,x0::Vector,T=Float64)
    # Optimization (???): Replace array of arrays by Gridap.Arrays.Table
    # Might this help us to increase data locality?
    adjoints   = Vector{Matrix{T}}(undef,length(dfnn.layers))
    new_chains = Vector{Matrix{T}}(undef,length(dfnn.layers))
    for i=length(dfnn.layers):-1:1
      # adjoints[i] stores dxL/dx_{i-1}, with L the number of layers
      adjoints[i] = Matrix{T}(undef,
                              size(dfnn.layers[end].weight,1),
                              size(dfnn.layers[i].weight,2))
      # new_chain[i] stores dx_{i}/dx_{i-1}
      new_chains[i] = Matrix{T}(undef,
                                size(dfnn.layers[i].weight,1),
                                size(dfnn.layers[i].weight,2))
    end
    adjoints, new_chains
  end 

  # Required for the application of the forward pass to several inputs at once
  function _allocate_bck_pass_cache(dfnn,x0::Matrix,T=Float64)
    Gridap.Helpers.@notimplemented
  end 

  function _bck_pass!(fwd_pass_cache, dfnn, x0)
    _bck_pass!(nothing, fwd_pass_cache, dfnn, x0)
  end

  function _bck_pass!(cache::Nothing, fwd_pass_cache, dfnn, x0::Vector)
    bck_pass_cache=_allocate_bck_pass_cache(dfnn,x0)
    _bck_pass!(bck_pass_cache,fwd_pass_cache,dfnn,x0)
  end 

  function _bck_pass!(cache, fwd_pass_cache, dfnn, x0::Vector)
    cache1,cache2=fwd_pass_cache
    adjoints, new_chains=cache 
    for i=length(dfnn.layers):-1:1
      # Concern1: Not sure whether rhs involves memory allocation. I think so. To confirm.
      #           How can we minimize memory consumption here?
      # Concern2: We are calling ForwardDiff to compute the ordinary derivative of the activation
      #           function, entry-wise. Is this efficient? Can be done more efficiently?
      # Comments: I tried to use ForwardDiff.DerivativeConfig and ForwardDiff.derivative! without success. as far as I understood
      #           these methods require the output to be a vector, even in the degenerated case in which 
      #           the function to be derived actually returns an scalar!
      @. cache1[i] = ForwardDiff.derivative(dfnn.layers[i].σ,cache1[i])
      if (i==length(dfnn.layers))
        # In this line, 224 bytes are @allocated regardless of the length of the vectors. Why?
        @. adjoints[i] = cache1[i] * dfnn.layers[i].weight
      else
        # In this line, 224 bytes are @allocated regardless of the length of the vectors. Why?
        @. new_chains[i] = cache1[i] * dfnn.layers[i].weight
        mul!(adjoints[i],adjoints[i+1],new_chains[i])
      end 
    end
    first(adjoints), cache
  end

  function _bck_pass!(cache, fwd_pass_cache, dfnn, x0::Matrix)
    Gridap.Helpers.@notimplemented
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
    neurons_x_layers = [neurons_x_layer for i=1:num_hidden_layers]
    push!(neurons_x_layers,output_size)
    activation_x_layers=Vector{Function}([tanh_fast for i=1:num_hidden_layers])
    push!(activation_x_layers,identity)
    dfnn=build_flux_dfnn(input_size,num_hidden_layers,neurons_x_layers,activation_x_layers)
    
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
  
  input_size  = 3 # 3D space
  output_size = 3 # vector-valued field
  num_hidden_layers=100
  neurons_x_layer=1000
  time_and_test_jacobians(input_size,output_size,num_hidden_layers,neurons_x_layer);
  
end 