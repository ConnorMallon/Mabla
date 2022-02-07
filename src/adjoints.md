Some comments about how to solve inverse problems and adjoint methods. In the notes below I am not focused on how to implement the PDE model. 

# Implementation using BackwardDiff

I think that we want to implement at this stage does not require anything special. Just an operator that given a set of parameters, return the result of the function. In the case of FE computations in `Gridap`, we need to define a method such that:

`residual(uvals::AbstractVector,params::AbstractVector)`

The derivative of the residual in term of params can readily be computed using AD. The part with respect to the dofs of the state variable can also be computed efficiently in this case, e.g., if the 

The FEM part is a standard `Gridap` ,driver, e.g., put uvals in a FEFunction and evaluate the residual, which can depend on a set of other parameters. Now, using AD (ChainRule.jl, ForwardDiff.jl, ReverseDiff.jl), we should be able to compute all we need.

At the end of the day, the problem we have is to min a cost functional `L(p,uv)`  in terms of params p and state vars uv.

**Very important, here we are breaking the constraint uv(p) determined by the PDE. We assume that the PDE will be enforced through a penalty of the PDE residual in the cost function. Alternative approach below**

# Adjoints for comparison

I would also like to use adjoint solvers in order to be able to explicitly enforce the constraint `uv(p)` determined by the PDE. It requires a backward propagation (a.k.a. reverse diff), in order to use an adjoint solver to derive across a complex PDE solver (which requires a (non)linear iterative solver, direct solver, etc. **In order to integrate adjoint solvers in a backward propagation, we must use our customised derivative. AD of a (non)linear PDE solver is not efficient. We must check whether this is possible.**

Info about reverse diff can be found e.g. [here](https://en.wikipedia.org/wiki/Automatic_differentiation). The package doing that in `Flux` is `ReverseDiff` [here](https://github.com/JuliaDiff/ReverseDiff.jl). This [note](https://math.mit.edu/~stevenj/18.336/adjoint.pdf) is pretty good too. 

Let me put an example we can use as mock test. Our function is
$$
f(p,x) = p^2+10x.
$$
On the other hand, $x$ is implicitly defined as the root of $A(x,p) \doteq 10x-p = 0$. We can easily create an operation tree with these ingredients.

W0 = p 

N1: ^2. Input w0. Return w1

N2: Inverse function that computes x solution of $A(x,p)=0$. Input w0. Return w2 = N1(w0) = N1(p). In this silly example, it is just 1/10*w0.

N3: +. Input w1, w2. Returns w3.

Let us assume that one can compute everything using `BackwardDiff` but the derivative of node 2 is inefficient because it involves an implicit function.

We want to define such derivative using an adjoint solver. This example is very silly, just to check everything.

In this case, the adjoint to be computed is
$$
\bar{w}_2 = \bar{w}_4 \frac{\mathrm{d} w_2}{\mathrm{d} w_0} = \bar{w}_4\frac{\mathrm{d} x}{\mathrm{d} p}.
$$
Next, we have 
$$
\frac{\mathrm{d} A}{\mathrm{d} p} = \frac{\mathrm{d} A}{\mathrm{d} p} + \frac{\mathrm{d} A}{\mathrm{d} x} \frac{\mathrm{d} x}{\mathrm{d} p} = 0, \qquad \frac{\mathrm{d} x}{\mathrm{d} p} = - \frac{\mathrm{d} A}{\mathrm{d} x}^{-1} \frac{\mathrm{d} A}{\mathrm{d} p}, \qquad \bar{w}_2 = - \bar{w}_4 \frac{\mathrm{d} A}{\mathrm{d} x}^{-1} \frac{\mathrm{d} A}{\mathrm{d} p} = - \frac{\mathrm{d} A}{\mathrm{d} p}^T \frac{\mathrm{d} A}{\mathrm{d} x}^{-T} \bar{w}_4^T 
$$
We want to compute it using an adjoint solver as
$$
\lambda = - \frac{\mathrm{d} A}{\mathrm{d} x}^{-T} \bar{w}_4^T, \qquad \bar{w}_2 = \lambda^T \frac{\mathrm{d} A}{\mathrm{d} p}
$$
In this very simple case, 
$$
\frac{\mathrm{d} A}{\mathrm{d} p} = -1, \qquad \frac{\mathrm{d} A}{\mathrm{d} x} = 10.  
$$
Using all this machinery we can recover the expected derivative:
$$
\bar{p} = \bar{w}_0 = \frac{\mathrm{d} f}{\mathrm{d} p} = 2p+1. 
$$
If we are able to implement this using our customised derivative for the node defined via an implicit function, we can apply it to far more complicated situations, e.g., FE discretisation of nonlinear PDEs.