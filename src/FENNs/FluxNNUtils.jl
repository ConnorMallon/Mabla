module FluxNNUtils

using Flux

# we want a function in return and not an object
function ScalarValuedNNFunction(nn::Union{Flux.Chain,Flux.Parallel})
  nnfunc(x) = nn(get_array(x))[1]
  nnfunc
end

export ScalarValuedNNFunction

end # module
