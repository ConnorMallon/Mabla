# Here we write a family of saturating schedulers

"""
    SaturatingExp{T}(start, saturation, limit)
    SaturatingExp(;Aₒ, κ, A)

A saturating exponential schedule with a saturation rate of negative `κ`. A
scheduler for gradual saturated increase of parameter for curriculum learning.

The output conforms to
```text
A - (A - Aₒ) * e^(-κ*(t-1))
```
# Arguments:
- `start`/`Aₒ`: the start value
- `saturation`/`κ`: the exponential saturation rate
- `limit`/`A`: the asymptotic limit value of the saturated increase
"""
struct SaturatingExp{T} <: ParameterSchedulers.AbstractSchedule{false}
    start::T
    saturation::T
    limit::T
end

function SaturatingExp(;Aₒ, κ, A)
  if Aₒ > A
    throw(ArgumentError("Aₒ must be less than A"))
  elseif κ < 0
    throw(ArgumentError("κ must be postive"))
  end

  if (Aₒ == A) || (κ == 0)
    println("Better use a `Constant` schedule with value being `A`, for computational efficiency!")
  end

  SaturatingExp(Aₒ, κ, A)
end

Base.eltype(::Type{<:SaturatingExp{T}}) where T = T

function (s::SaturatingExp)(t)
  s.limit - (s.limit - s.start) * exp(-s.saturation*(t-1))
end

"""
    Tanh{T}(start, scale, limit)
    Tanh(;Aₒ, w, A)

A tanh schedule with a coefficient of w.

The output conforms to
```text
Aₒ + (A - Aₒ) * tanh(w*(t-1))
```
# Arguments:
- `start`/`Aₒ`: the start value
- `scale`/`w`: the scaling factor or coefficient of tanh
- `limit`/`A`: the asymptotic limit value
"""
struct Tanh{T} <: ParameterSchedulers.AbstractSchedule{false}
    start::T
    scale::T
    limit::T
end

function Tanh(;Aₒ, w, A)
  if (Aₒ == A) || (w == 0)
    println("Better use a `Constant` schedule with value being `Aₒ`, for computational efficiency!")
  end

  Tanh(Aₒ, κ, A)
end

Base.eltype(::Type{<:Tanh{T}}) where T = T

function (s::Tanh)(t)
  s.start +  (s.limit - s.start) * tanh(s.scale*(t-1))
end
