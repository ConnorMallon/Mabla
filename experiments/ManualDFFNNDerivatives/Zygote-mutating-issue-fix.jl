using Zygote

struct simple_cache{T}
  y::Vector{T}
end

function (s::simple_cache)(x)
  s.y .= 2 .* x
  sum(s.y) # has one allocation
  # sum(x)
  # suprisingly even the above results in mutating arrays error, unreasonable
end

y = rand(10)
s = simple_cache(y)
x = ones(10)

s(x)

grad = gradient(z -> s(z), x)
# even the above simple_cache results in an error under mutating arrays category

# Trying a work around from the link suggested by the above error
# https://fluxml.ai/Zygote.jl/latest/limitations/

struct simple_zy_cache{Z}
  z::Z
end

simple_zy_cache(y::Vector{T}) where T = simple_zy_cache(Zygote.Buffer(y))

s = simple_zy_cache(y)

function (s::simple_zy_cache)(x)
  s.z .= x .* x
  sum(s.z)
end

x = rand(10)

grad = gradient(z -> s(z), x) # removes the error :)

grad[1] ≈ 2*x # works!

# so from the above, all our caches would need to be a Zygote.Buffer type
# unfortunately the Zygote.Buffer is a subtype of Any1 

# Note: Buffer is not an AbstractArray and can't be used for linear algebra
# operations like matrix multiplication. This prevents it from being captured by
# pullbacks.
