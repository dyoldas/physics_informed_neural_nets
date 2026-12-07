
# Physics-Informed Neural Networks

**Forward and inverse PDE problems, optimization pathologies, and quantum dynamics**

A computational investigation of physics-informed neural networks (PINNs) in PyTorch. The project studies how neural networks can approximate solutions of differential equations, infer unknown physical parameters from noisy observations, and incorporate physical constraints into their representation and optimization.

Developed as part of **MA 561: Applied Mathematics, Boston University (Fall 2026)**.

**Technical report:** [Physics-Informed Neural Networks: Forward and Inverse Problems, Optimization Pathologies, and Quantum Dynamics](MA561_PINN_Case_Study.pdf) — Aliza Monaldo and Deniz Yoldas, December 2026.

## Mathematical Framework

A PINN represents the solution of a PDE by a differentiable neural network $u_\theta(x,t)$. Instead of relying on labeled interior solution data, the network is trained by minimizing the governing PDE residual together with initial and boundary condition errors.

For the one-dimensional heat equation,

$$
\partial_t u = D\,\partial_x^2 u,
\qquad (x,t)\in[0,1]\times[0,1],
$$

with homogeneous Dirichlet boundary conditions, the forward objective is

$$
\mathcal{L}(\theta)=\lambda_f\mathcal{L}_{\mathrm{PDE}}+\lambda_0\mathcal{L}_{\mathrm{IC}}+\lambda_b\mathcal{L}_{\mathrm{BC}},
$$

where

$$
\mathcal{L}_{\mathrm{PDE}}=\frac{1}{N_f}\sum_{i=1}^{N_f}\left[\partial_t u_\theta(x_i,t_i)-D\,\partial_x^2 u_\theta(x_i,t_i)\right]^2.
$$

Spatial and temporal derivatives are evaluated using PyTorch automatic differentiation. The main heat-equation model uses four hidden layers of 64 neurons, smooth `tanh` activations, collocation sampling, and Adam optimization.

## Experiments and Results

### 1. Forward Problem — Heat Equation

Recover the space-time solution for a three-mode initial condition:

$$
u(x,0)=\sin(2\pi x)-0.7\sin(5\pi x)-0.4\sin(9\pi x).
$$

The PINN learns the diffusion dynamics without interior solution labels. Predictions are validated against the exact Fourier solution and a backward Euler finite-difference solver at $D=0.01$.

![PINN, exact Fourier and backward Euler solutions](figures/forward_diffusion.png)

| Method | Relative L² Error |
| --- | ---: |
| PINN | 1.4002% |
| Backward Euler | 0.1776% |

The PINN captures the decay of high-frequency modes, while the classical solver is more accurate at the tested settings.

### 2. Inverse Problem — Learning Diffusivity

Infer the unknown diffusion coefficient jointly with the solution from 1,000 noisy, numerically generated observations. A data-fitting term is added to the objective, and diffusivity is parameterized as $D=e^\alpha$ to enforce positivity:

$$
(\theta^{\star},\alpha^{\star})=\arg\min_{\theta,\alpha}\left[\mathcal{L}_{\mathrm{PDE}}+\mathcal{L}_{\mathrm{IC}}+\mathcal{L}_{\mathrm{BC}}+\mathcal{L}_{\mathrm{data}}\right].
$$

![Convergence of the learned diffusion coefficient](figures/inverse_diffusion.png)

With true diffusivity $D=0.01$ and Gaussian observation noise of standard deviation $0.1$:

| Initial D | Learned D | Relative Error |
| ---: | ---: | ---: |
| 0.003 | 0.009893 | 1.07% |
| 0.006 | 0.009917 | 0.83% |
| 0.020 | 0.009842 | 1.58% |
| 0.030 | 0.009967 | 0.33% |

All four initializations recover the unknown coefficient within 1.6% on the same synthetic dataset.

### 3. Optimization Pathologies and Curriculum Training

Increasing diffusivity from $D=0.01$ to $D=1$ introduces rapid initial transients and potential imbalance between the PDE and initial/boundary condition gradients.

A curriculum gradually increasing $D$ reduces the final total training loss from 0.2450 to 0.1857, but does not establish an accurate solution. The curriculum also uses a larger training budget, and gradient imbalance is a proposed mechanism rather than a directly measured quantity.

### 4. Quantum Dynamics — Double-Well Tunneling

Extend the framework to the time-dependent Schrödinger equation in natural units:

$$
i\partial_t\psi=\left[-\frac{1}{2}\partial_x^2+2(x^2-1)^2\right]\psi.
$$

The network represents the real and imaginary components of the wavefunction. A rotating-frame representation, exact boundary conditions, time curriculum, and modified training schedule improve the approximation of coherent tunneling.

![Probability-density evolution over a tunneling period](figures/quantum_tunneling.png)

| Method | Relative Wavefunction L² Error |
| --- | ---: |
| Baseline PINN | 95.92% |
| Stabilized PINN | 3.964% |
| Backward Euler | 1.992% |

The stabilization reduces the PINN error by approximately **24×** and recovers periodic probability transfer between the wells, although probability conservation remains approximate.

## Computational Notebooks

| Notebook | Description |
| --- | --- |
| [`pinn_diffusion.ipynb`](pinn_diffusion.ipynb) | Forward heat equation, Fourier solutions, and finite-difference benchmarks |
| [`pinn_inverse.ipynb`](pinn_inverse.ipynb) | Joint solution and parameter inference from noisy measurements |
| [`pinn_gradient_pathologies.ipynb`](pinn_gradient_pathologies.ipynb) | High-diffusivity training failures and curriculum learning |
| [`pinn_schrodinger.ipynb`](pinn_schrodinger.ipynb) | Complex-valued PINNs, quantum tunneling, and physical stabilization |

## Reproducibility

All main results are reproducible using the provided computational notebooks. No external datasets are required; observations and reference solutions are generated computationally. The main reported runs use random seed 42.

Install the required Python libraries in your environment:

```bash
pip install numpy scipy matplotlib torch jupyter
jupyter notebook
```

Open a notebook and execute its cells in order. The original experiments use Apple MPS acceleration. Exact numerical results and runtimes can vary across hardware and software versions.

## Conclusions

PINNs provide a flexible framework for forward and inverse physical inference, but are not automatically superior to conventional numerical methods. Their accuracy depends on the choice of representation, physical constraints, collocation sampling, and optimization strategy. In particular, a low PDE residual alone does not guarantee an accurate physical solution.

## Selected References

- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). [Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations](https://doi.org/10.1016/j.jcp.2018.10.045). *Journal of Computational Physics*.
- Karniadakis, G. E., et al. (2021). [Physics-informed machine learning](https://doi.org/10.1038/s42254-021-00314-5). *Nature Reviews Physics*.
- Wang, S., Teng, Y., & Perdikaris, P. (2021). [Understanding and mitigating gradient flow pathologies in physics-informed neural networks](https://doi.org/10.1137/20M1318043). *SIAM Journal on Scientific Computing*.
- Krishnapriyan, A., et al. (2021). [Characterizing possible failure modes in physics-informed neural networks](https://arxiv.org/abs/2109.01050). *NeurIPS*.

See the technical report for the complete bibliography, preliminary single-mode investigations, mathematical derivations, and experimental limitations.