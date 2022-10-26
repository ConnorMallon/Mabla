module FENNsTests
  @time include("MonteCarloQuadraturesTests.jl")
  # @time include("GridapPINNsTrials.jl")
  # @time include("TrainableModelsTests.jl")
  # @time include("TrainableModelCellFieldsTests.jl")
  @time include("WeakResidualOperatorsTests.jl")

end
