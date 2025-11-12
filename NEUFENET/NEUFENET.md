# NEUFENET: NEURAL FINITE ELEMENT SOLUTIONS WITH THEORETICAL BOUNDS FOR PARAMETRIC PDEs

**Source**: NEUFENET.pdf
**Extraction Date**: 2025-11-09
**Pages**: 20 (single-page document with comprehensive appendices)
**arxiv**: 2110.01601v2 [cs.LG] 13 Oct 2021

---

## Document Metadata

**Authors**:
- Biswajit Khara (Iowa State University)
- Aditya Balu (Iowa State University)
- Ameya Joshi (New York University)
- Soumik Sarkar (Iowa State University)
- Chinmay Hegde (New York University)
- Adarsh Krishnamurthy (Iowa State University)
- Baskar Ganapathysubramanian (Iowa State University) - Corresponding author: barkarg@iastate.edu

**Keywords**: Neural solvers, Deep learning, Physics informed learning, Parametric PDE, Data-free modeling

---

## Abstract

We consider a mesh-based approach for training a neural network to produce field predictions of solutions to parametric partial differential equations (PDEs). This approach contrasts current approaches for "neural PDE solvers" that employ collocation-based methods to make point-wise predictions of solutions to PDEs. This approach has the advantage of naturally enforcing different boundary conditions as well as ease of invoking well-developed PDE theory–including analysis of numerical stability and convergence– to obtain capacity bounds for our proposed neural networks in discretized domains. We explore our mesh-based strategy, called NEUFENET, using a weighted Galerkin loss function based on the Finite Element Method (FEM) on a parametric elliptic PDE. The weighted Galerkin loss (FEM loss) is similar to an energy functional that produces improved solutions, satisfies a priori mesh convergence, and can model Dirichlet and Neumann boundary conditions. We prove theoretically, and illustrate with experiments, convergence results analogous to mesh convergence analysis deployed in finite element solutions to PDEs. These results suggest that a mesh-based neural network approach serves as a promising approach for solving parametric PDEs with theoretical bounds.

---

## 1 Introduction

Scientific machine learning is an emerging field that combines developments in machine learning with scientific computation methods. This field has witnessed a variety of approaches that deploy neural networks to solve partial differential equations (PDE). Such neural PDE solvers provide a very different strategy of solving differential equations as compared to the traditional numerical methods; they primarily rely on optimization techniques rather than the exact solution of systems of equations. This recent explosion in this line of work was initiated by the seminal paper on Physics Informed Neural Networks (PINNs) [1].

In terms of the amount of data usage, neural PDE solvers span a wide spectrum. Some methods are "data-driven" [2–5], where the solution to a given PDE is constructed from available experimental data or the underlying PDE is inferred from available data (commonly termed as the discovery of hidden physics). In contrast, at the other end of the spectrum are the so-called "data-free" methods that do not rely on input-output pairs but solely use the PDE and the boundary conditions to obtain the solution. In the past few years, many such methods have been proposed [5–15]. Our work in this paper follows the latter data-free approach.

### 1.1 Core Concepts of Neural PDE Solvers

The core of neural PDE solvers are deep neural networks, which can represent arbitrarily complicated functions from the input to the output domain and, therefore, can approximate the PDE solution. Most neural methods use a pointwise prediction framework (also known as implicit neural networks [16]). These pointwise prediction frameworks take $x \in D$ (the spatial coordinates of the field) as input and produce an output solution value of $u(x)$ (the solution field value at $x$). Thus, the neural PDE solvers create a mapping between the input domain $D$ to the range of the solution. Due to a pointwise prediction framework, these methods do not require a mesh and thus rely on collocating points from the domain. To take advantage of the modern stochastic gradient descent (SGD) based methods, this set of collocation points are often selected in a random or quasi-random manner [17]. The trained network approximates the discrete solution via a complicated and nonlinear mapping. This is in contrast to classical numerical PDE approaches which usually rely on a linear combination of local functions with limited differentiability (even when the exact solution may be analytic).

However, such pointwise prediction neural methods do not naturally account for the domain topology. In particular, the "local" nature of the solution and sparsity of matrices that emerges naturally in classical methods are missing in these neural methods. Some researchers have explored the idea of using classical methods such as finite difference methods (FDM) and finite volume methods (FVM) to construct neural architectures for solving PDEs [18–20].

### 1.2 NEUFENET Approach: Finite Element Based Neural Architecture

Inspired by traditional numerical techniques, these frameworks construct a mapping between an input field and the solution field while using the discretization techniques associated with conventional numerical methods. These methods take advantage of the "local" nature of the solution and sparsity of matrices, similar to traditional numerical methods.

In this paper, we develop a finite element (FEM) based neural architecture for solving PDEs. The mapping is obtained with the use of convolutional neural networks, a specific class of network architectures specialized in learning from discrete domains. To the best of the knowledge of the authors, no efforts have been made to develop FEM-based neural architectures. There are several benefits in developing a finite element method (FEM) based neural architecture:

1. FEM based numerical methods are often backed by a well developed and elegant theory that connects the discretization of the domain (in terms of element/cell dimension, $h$) and the properties of the basis functions used to approximate the field (in terms of polynomial order, $\alpha$) with the quality of the ensuing numerical solution to the PDE.
2. Numerical stability arguments and a priori error estimates allow users to judiciously reason about the accuracy, robustness, and convergence [21, 22].
3. Such theoretical arguments rely on the spatial discretization of the domain and properties of the basis functions in finite elements.

### 1.3 Loss Functions

Having decided on borrowing the discretization scheme from FEM, there are multiple avenues to define the loss function. First, we need to define the spatial derivatives at each quadrature point. In FEM, this is done by directly differentiating the basis functions. Pointwise prediction methods perform this by differentiating the neural network with respect to the input variable. The differentiation process in the numerical method is straightforward and interpretable, while that is not necessarily the case in pointwise neural methods.

Once the spatial derivatives are defined via the basis functions, we can either compare the weak form against the predefined basis functions from the test function space and perform a residual minimization or use an energy minimization approach. In the present work, we choose the latter, also known as the Rayleigh-Ritz (RR) method [26, 27]. The RR method states that the solution to a PDE must be the stationary point of some functional (i.e., "energy") under certain conditions. We note that the RR method has been used in a neural network for solving PDEs before [28]. However, the approach used there closely matches the pointwise prediction approach, in contrast to our proposed approach.

### 1.4 Boundary Conditions

The imposition of boundary conditions can also be challenging in neural methods. Very few neural methods satisfy/apply the boundary conditions exactly [29–32], with most methods relying on approximate approaches [1, 7, 33] usually by including an additional loss function corresponding to the imposed boundary conditions. It has been shown by Van der Meer et al. [34] and Wang et al. [35] that these losses have to be carefully weighed, making this a non-trivial exercise in hyperparameter tuning. This hyperparameter sensitivity underlines the difficulty of applying the boundary conditions in a neural network-based method. Also, note that the method in [28] (using RR method) is unable to apply the Dirichlet boundary conditions precisely and consequently make use of a penalty-based approach for imposing a Dirichlet boundary condition, which we avoid altogether.

### 1.5 Parametric PDEs

Going beyond a single PDEs, there is growing interest in neural approaches that solve parametric PDEs (i.e., PDEs defined by a family of parametrized boundary conditions or coefficient fields). Most neural PDE methods have so far been limited to solving for a single instance of the PDE than a class of parametric solutions. Extending a instance PDE solver into a parametric PDE solver can greatly augment rapid design exploration, as alluded to in SimNet [36] and Wang and Perdikaris [37].

### 1.6 Main Contributions

In this paper, we build upon recent efforts that train networks to predict the full-field solution [15, 18, 38] on parametric PDEs. Our contributions are as follows:

1. We present an algorithm that bridges traditional numerical methods with neural methods. The neural network is designed to map inputs to the discretized field solution $u$. However, the neural network is not responsible for ensuring the spatial differentiability of the solution. Rather, the discrete field solution relies on traditional numerical methods (and associated numerical differentiation and quadrature) to construct the loss function. Such an approach allows the natural incorporation of different boundary conditions and allows a priori error estimates.

2. We define the loss functions based on the Rayleigh-Ritz method coupled with the approximation scheme provided by a continuous Galerkin FEM. By defining such loss functions, we utilize function spaces with appropriate differentiability. This also account for the "local" nature of the solution resulting in computationally efficient loss evaluations.

3. We prove error convergence (similar to conventional mesh convergence) for a particular class of PDEs.

4. We demonstrate NEUFENET's performance on linear Poisson equation in 2D and 3D with both Dirichlet and Neumann boundary conditions. Further, we test the parametric capability of this method on Poisson's equation, by considering a case involving stochastic diffusivity which requires access to a parametric PDE solver.

---

## 2 Mathematical Preliminaries

Consider a bounded open (spatial) domain $D \in \mathbb{R}^n$, $n \geq 2$ with a Lipschitz continuous boundary $\Gamma = \partial D$. We will denote the domain variable as $\mathbf{x}$, where the boldface denotes a vector or tuple of real numbers. In $\mathbb{R}^n$, we have $\mathbf{x} = (x_1, x_2, \ldots, x_n)$; but for 2D and 3D domains, we will frequently use the notation $\mathbf{x} = (x, y)$ and $\mathbf{x} = (x, y, z)$ respectively.

Consider also a probability space $(\Omega, \mathcal{F}, P)$, where $\Omega$ is the sample space, $\mathcal{F}$ is the $\sigma$-algebra of the subsets of $\Omega$ and $P$, a probability measure. We consider an abstract PDE on the function $u : D \times \Omega \to \mathbb{R}$ as:

$$\mathcal{N}[u; s(\mathbf{x}, \omega)] = f(\mathbf{x}), \quad \mathbf{x} \in D, \omega \in \Omega \quad (1a)$$

$$\mathcal{B}[u] = g(\mathbf{x}), \quad \mathbf{x} \in \Gamma. \quad (1b)$$

Here, $\mathcal{N}$ is a differential operator (possibly nonlinear) operating on a function $u$. The differential equation depends on the input-data (e.g., material property) $s$ which in turn is a function of the domain variable $\mathbf{x}$ and parameter $\omega \in \Omega$. Thus $\mathcal{N}$ is essentially a family of PDE's parameterized by $\omega$. $\mathcal{B}$ is a boundary operator on $u$. In general, there can be multiple boundary operators for different part of the boundary $\Gamma$.

### 2.1 Poisson's Equation in Heterogeneous Media

We are mostly interested in the problem of a steady state mass (or heat) transfer through an inhomogeneous medium (material). This essentially means that the material has different properties at different points. The only material property appearing in the Poisson's equation is $\nu(\mathbf{x})$, thus the inhomogeneity can be modeled by a spatially varying $\nu$, i.e., $\nu = \nu(\mathbf{x})$. The equation and the boundary conditions (BC's) are given by:

$$-\nabla \cdot (\tilde{\nu}(\mathbf{x})\nabla u) = 0 \quad \text{in } D \quad (5a)$$

$$u(0, y) = 1 \quad (5b)$$

$$u(1, y) = 0 \quad (5c)$$

$$\frac{\partial u}{\partial y}(x, 0) = 0 \quad (5d)$$

$$\frac{\partial u}{\partial y}(x, 1) = 0 \quad (5e)$$

where $D$ is a hypercube domain in $\mathbb{R}^n$, $n = 2, 3$. The diffusivity/permeability $\tilde{\nu}$ is heterogeneous with respect to $\mathbf{x}$ and is also parameterized by $\omega \in \Omega$.

---

## 3 Formulations

### 3.1 Neural Approximation of the Solution

Instead of seeking a mapping between the domain and an interval on the real line, we seek a mapping between the input $s$ and the full field solution $u$ in the discrete spaces. $S^d$ denotes the discrete representation of the known quantity $s$. $S^d$ could be either available only at discrete points (perhaps from some experimental data); or in many cases, $s$ might be known in a functional form and thus $S^d$ will be simply the values of $s$ evaluated on the discrete points.

Therefore, if we denote a NEUFENET network by $G_{nn}$, then $G_{nn}$ takes as input a discrete or functional representation of $s$ and outputs a discrete solution field $U_\theta^d$ as:

$$U_\theta^d = G_{nn}(S^d; \theta), \quad (6)$$

where $\theta$ denote the network parameters. The mathematical formulations presented in this section only assumes a suitable neural network that provides the aforementioned mapping between $S^d$ and $U^d$.

### 3.2 Loss Functions Inspired by Variational Methods

The design of the loss function, along with the choice of the neural mapping, forms the central part of our approach. The finite element based loss function is inspired by the Galerkin formulation of an elliptic PDE as well as the Rayleigh-Ritz method. In this case, we actually construct a function of certain regularity in the domain variable $\mathbf{x}$, as opposed to just assuming a function of certain differentiability at the collocation points.

Suppose $H^1(D) = W^{1,2}(D)$ denotes the Sobolev space of functions whose first derivatives are square integrable. Define the space $V$ as:

$$V = \{v \in H^1(D) : v(0, y) = 1, v(1, y) = 0, \|v\|_V < \infty\}, \quad (7)$$

where $\|v\|_V$ is defined as:

$$\|v\|_V = \sqrt{\int_D \nu(\mathbf{x})|\nabla v|^2 d\mathbf{x}}. \quad (8)$$

Then the Galerkin formulation for the Poisson's equation is to find $u \in V$ such that:

$$B(u, w) = L(w) \quad \forall w \in V, \quad (9)$$

where:

$$B(u, w) = \int_D \nu(\nabla w \cdot \nabla u) d\mathbf{x} \quad (10a)$$

$$L(w) = \int_D wf \, d\mathbf{x}. \quad (10b)$$

Equation 9 actually represents a number of equations each for a different test function $w$ taken from the space $V$. Thus, if $V$ is discretized such that it can be represented by a finite basis, then the Galerkin formulation (Equation 9) yields a finite system of algebraic equations.

From the theory of variational calculus [26, 41], it is also known that Equation 9 is the Euler-Lagrange equation of the following functional $J(u)$ of $u \in V$:

$$J(u) = \frac{1}{2}B(u, u) - L(u). \quad (11)$$

Therefore, the solution $u$ can also be written as the minimizer of the cost function $J$:

$$u = \arg\min_{u \in V} J(u). \quad (12)$$

### 3.3 Discretization and Finite Element Formulation

In NEUFENET, we make use of this functional $J$, but instead of minimizing it against the solution $u$, we minimize it against the network parameters $\theta$. Since $V$ is an infinite dimensional space, we need to discretize it to a finite subspace where we can evaluate $J$. For this, let $K^h$ be a discretization of $D$ into $n_{el}$ finite elements $K_i$ such that $\cup_{n_{el}} K_i = D$. Then the discrete function space $V^h$ is defined as:

$$V^h = \{v^h \in V : v^h|_K \in P_m(K), K \in K^h\}, \quad (13)$$

where $P_m(K)$ denotes the set of polynomial functions of degree $m$ defined on $K$. Let the dimension of $V^h$ be $N$, which essentially means that the number of unknowns in the domain is also $N$. Suppose $\{\phi_i(\mathbf{x})\}_{i=1}^N$ is a suitable basis that spans $V^h$. Then any function $u^h \in V^h$ can be written as:

$$u^h(\mathbf{x}) = \sum_{i=1}^N \phi_i(\mathbf{x})U_i, \quad (14)$$

where $U_i$ are the function values at the nodal points in the mesh $K^h$.

Then Equation 12 can be rewritten for $u^h$ as:

$$u^h = \arg\min_{u^h \in V^h} J(u^h). \quad (15)$$

This minimization of the energy functional in a finite dimensional space is commonly known as the Rayleigh-Ritz method.

### 3.4 Neural Network Parameterization

But in the presence of a neural network, we minimize $J$ with respect to the network parameter $\theta$ instead of $u^h$. For this, we need to first explicitly state the $\theta$ dependence of $u^h$. This can be done by a slight modification to Equation 14 as:

$$u^h(\mathbf{x}; \theta) = \sum_{i=1}^N \phi_i(\mathbf{x})U_i(\theta), \quad (16)$$

along with a generalization of the function space $V^h$ as:

$$V^h_{\theta'} = \{v(\theta) \in V^h : v(x = 0, y; \theta) = 1, v(x = 1, y; \theta) = 0\}. \quad (17)$$

Then we can finally write down the NEUFENET solution $u^h_{\theta^*}$ in two steps:

$$\theta^* = \arg\min_{\theta \in \Theta} J(u^h(\mathbf{x}; \theta)) \quad (18a)$$

$$u^h_{\theta^*} = u^h(\mathbf{x}; \theta^*), \quad (18b)$$

where $u^h_{\theta^*} \in V^h_{\theta'}$.

### 3.5 Extension to Parametric PDEs

The discussion leading to Equation 18 is based on a non-parametric diffusivity, i.e., $\tilde{\nu} = \nu(\mathbf{x})$. Extension of this formulation to the parametric PDE case is straightforward. Specifically, for a parameterized $\omega$, i.e., $\tilde{\nu} = \nu(\mathbf{x}, \omega)$, the function space $V^h_{\theta'}$ is modified as:

$$V^h_\theta = \{v : \|v(\mathbf{x}, \omega; \theta)\|_{V^h_\theta} < \infty, v(x = 0, y, \omega; \theta) = 1, v(x = 1, y, \omega; \theta) = 0\} \quad (19)$$

where $\|\cdot\|_{V^h_\theta}$ is the energy norm:

$$\|v\|^2_{V^h_\theta} = \mathbb{E}_{\omega \sim \Omega}\left[\int_D \nu(\mathbf{x}, \omega; \theta)|\nabla v|^2 d\mathbf{x}\right]. \quad (20)$$

With this choice of function space, the NEUFENET loss function can be written as:

$$L_{NEUFENET}(\theta) = \mathbb{E}_{\omega \in \Omega} J(u^h(\mathbf{x}, \omega; \theta)) \quad (21)$$

The right hand side of Equation 21 involves two integrations: one over the spatial domain $D$ and the other an expectation over $\Omega$. The integration over $D$ is evaluated numerically using Gaussian quadratures rules. And the expectation over $\Omega$ is evaluated approximately by a summation over a finite number of samples:

$$\hat{L}_{NEUFENET}(\theta) = \frac{1}{N_s} \sum_{i=1}^{N_s} J(s(\omega_i), u^h(\mathbf{x}, \omega_i); \theta). \quad (22)$$

The loss function $\hat{L}_{NEUFENET}(\theta)$ is now just a function of $\theta$ and we can minimize it with respect to $\theta$:

$$\theta^* = \arg\min_{\theta \in \Theta} \hat{L}_{NEUFENET}(\theta) \quad (23a)$$

$$u^h_{\theta^*} = u^h(\mathbf{x}, \omega; \theta^*). \quad (23b)$$

---

## 4 Implementation

### 4.1 Model Architecture for NEUFENET

Due to the structured grid representation of $S^d$ and similar structured representation of $U^d_\theta$, deep convolutional neural networks are a natural choice of network architecture. The spatial localization of convolutional neural networks helps in learning the interaction between the discrete points locally. Since the network takes an input of a discrete grid representation (similar to an image, possibly with multiple channels) and predicts an output of the solution field of a discrete grid representation (similar to an image, possibly with multiple channels), this is considered to be similar to an image segmentation or image-to-image translation task in computer vision.

U-Nets [43, 44] have been known to be effective for applications such as semantic segmentation and image reconstruction. Due to its success in diverse applications, we choose U-Net architecture for NEUFENET.

#### Architecture Details:

1. First, a block of convolution and instance normalization is applied.
2. Then, the output is saved for later use via skip-connection.
3. This intermediate output is then down-sampled to a lower resolution for a subsequent block of convolution, instance normalization layers.
4. This process is continued for two more times.
5. Now, the upsampling starts where the saved outputs of similar dimensions are concatenated with the output of upsampling for creating the skip-connections followed by a convolution layer.
6. LeakyReLU activation was used for all the intermediate layers.
7. The final layer has a Sigmoid activation.

### 4.2 Applying Boundary Conditions

In NEUFENET, the Dirichlet boundary conditions are applied exactly. The output $U^d_\theta$ does not contain the boundary conditions. Thus, a small post-processing step is done to the network output to force the Dirichlet boundary conditions onto the respective boundaries. This can be done in a differentiable manner in modern machine learning software libraries such as PyTorch [45]. This exact imposition of Dirichlet boundary conditions allow the training process to be much smoother and interpretable, because there is no penalty term involved in the loss function. Thus the loss function retains its convex nature with respect to the solution $u^h$.

On the other hand, Neumann conditions are included in the variational form of the PDE right at the continuous level. Especially zero-Neumann conditions are exactly satisfied at the discrete level without requiring us to do anything ("do-nothing" conditions).

### 4.3 Calculation of Derivatives and Integration

The full domain integration (i.e., $\int_D$) is nothing but the simple sum of the integration over the individual elements (i.e., $\sum_{i=1}^{n_{el}} \int_{D_i}$). This integration over an individual element is in turn the simple weighted sum of the integrand evaluated at the Gauss quadrature points. This evaluation at a single Gauss point can be represented as convolution. Thus, if there are 4 Gauss points in each element, then 4 convolution operations will evaluate the integrand at those points for each element. After that, we only need to sum across Gauss points first, then followed by a sum across elements.

---

## 5 Error Analysis

### 5.1 Error Analysis for the Instance Case

We provide estimates on the errors incurred by NEUFENET in approximating the solution. Suppose the exact solution of Equation 5 is $u$ and the solution obtained at the end of the training process is given by $u_\theta$. Let us also define $u_{\tilde{\theta}}$ as the best possible function in $V_\theta$. Note that this function may or may not be able to match $u^h$, but it represents the best possible function that the neural network function class can produce. Note also that $u_{\tilde{\theta}}$ might be different than $u_\theta$, especially if the optimization algorithm is not able to reach the optimum $\tilde{\theta}$. We try to bound the error $u_\theta - u$ by first breaking down the total error into errors from different sources.

#### Lemma 5.1 (Optimization Error):

Let $u_\theta$ be the solution of Equation 11 when it is optimized by Algorithm 1. Then the optimization error $\|e_\theta\|_{V^h} = \sqrt{2\|E_J\|_1}$, where $e_\theta = u_\theta - u_{\tilde{\theta}}$ and $E_J = J(u_\theta) - J(u_{\tilde{\theta}})$.

**Proof**:

$$J(u_\theta) = \int_D \left[\frac{1}{2}\nu|\nabla u_\theta|^2 - fu_\theta\right] d\mathbf{x}$$

$$= \int_D \left[\frac{1}{2}\nu|\nabla u_{\tilde{\theta}} + \nabla e_\theta|^2 - f(u_{\tilde{\theta}} + e_\theta)\right] d\mathbf{x} \quad \text{(using } e_\theta = u_\theta - u_{\tilde{\theta}})$$

$$= \int_D \left[\frac{1}{2}\nu|\nabla u_{\tilde{\theta}}|^2 + \frac{1}{2}\nu|\nabla e_\theta|^2 + \nu\nabla u_{\tilde{\theta}} \cdot \nabla e_\theta - f(u_{\tilde{\theta}} + e_\theta)\right] d\mathbf{x}$$

$$= \int_D \left[\frac{1}{2}\nu|\nabla u_{\tilde{\theta}}|^2 - fu_{\tilde{\theta}}\right] d\mathbf{x} + \frac{1}{2}\int_D \nu|\nabla e_\theta|^2 d\mathbf{x} + \int_D \left[\nu\nabla e_\theta \cdot \nabla u_{\tilde{\theta}} - fe_\theta\right] d\mathbf{x}$$

$$= J(u_{\tilde{\theta}}) + \frac{1}{2}\|e_\theta\|^2_{V^h}$$

where in the final step, we have used the definitions of $J$ and $\|e_\theta\|_{V^h}$ along with the fact that $\int_D [\nu\nabla e_\theta \cdot \nabla u_{\tilde{\theta}} - fe_\theta] d\mathbf{x} = 0$ since $e_\theta \in V^h$.

Therefore, we have:

$$\|e_\theta\|^2_{V^h} = 2[J(u_\theta) - J(u_{\tilde{\theta}})] = 2E_J = 2\|E_J\|_1, \quad (25)$$

since $E_J = J(u_\theta) - J(u_{\tilde{\theta}}) > 0$.

#### Theorem 5.2 (Network Capacity):

Fix $p \in \Omega$ and consider a PDE as defined in Equation 1 over a compact domain $D$ which is uniformly discretized with resolution $h$. Let $u^*_h$ be the true solution evaluated at the grid points. Consider the hypothesis class:

$$\mathcal{H} := \{u_\Theta : p \mapsto \sum_{l=1}^k a_l ReLU(\langle w_l, p \rangle + b_l), i = 1, \ldots, n.\} \quad (26)$$

defined as the set of all two-layer neural networks with $k$ hidden neurons equipped with ReLU activation. Then, as long as $k = \Omega(1/h)$, there exists a network in $\mathcal{H}$ for which $Err_H = 0$.

#### Lemma 5.4 (Regularity of Exact Solution):

The exact solution to Equation 9, $u \in H^2(D)$.

#### Lemma 5.5 (FEM Error Bound):

Let Assumption 5.3 hold. Further assume that the basis functions $\phi_i(\mathbf{x})$ in Equation 14 are chosen such that $\phi_i(\mathbf{x}) \in C^\alpha(K)$ ($\alpha \geq 1$) locally within each element $K \in K^h$. Then:

$$\|u^h - u\|_{L^2(D)} \leq C_d h^{\alpha+1}, \quad (28)$$

where $C_d = C_d(D, |u|_{H^2})$ is a constant.

#### Theorem 5.6 (Main Result - Instance Case):

Consider any NEUFENET architecture producing fields with grid spacing $h$. Let $\mathcal{H}$ denote the hypothesis class of all networks obeying that architecture. Suppose that $\Theta \in \mathcal{H}$ is a NEUFENET trained using the loss function $J$ defined in Equation 12. Then, its generalization error obeys:

$$\|e_G\|_{V_\theta} \leq Err_\Theta + Err_H + O(h^{\alpha+1}) \quad (29)$$

where $Err_\Theta$ is a term that only depends on the NEUFENET optimization procedure and $Err_H$ only depends on the choice of hypothesis class $\mathcal{H}$. The $\alpha$ in the third term is the local degree of the basis functions as in Lemma 5.5.

### 5.2 Extending the Error Analysis for the Parametric Version

The above theorem is for a single parameter choice $p \in \Omega$. An identical argument can be extended to the loss constructed by sampling a finite number (say $m$) of parameters from a distribution over $\Omega$.

#### Corollary 1 (Parametric Hypothesis Class):

Consider a finite-sample version of the loss $\hat{L}_{NEUFENET}$ constructed by taking the average over $m$ parameter choices sampled from $\Omega$. Consider the hypothesis class:

$$\mathcal{H} := \{u_\Theta : p \mapsto \sum_{l=1}^k a_l ReLU(\langle w_l, p \rangle + b_l), i = 1, \ldots, n.\} \quad (31)$$

defined as the set of all two-layer neural networks with $k$ hidden neurons equipped with ReLU activation. Then, as long as $k = \Omega(m/h)$, there exists a network in $\mathcal{H}$ for which $Err_H = 0$.

#### Lemma 5.7 (Parametric Optimization Error):

Let $u_\theta$ be the solution of the optimization problem in Equation 23 when it is optimized by Algorithm 2. Then the optimization error $\|e_\theta\|_{V^h_\theta} = \sqrt{2\|E_{\hat{L}}\|_1}$, where $e_\theta = u_\theta - u_{\tilde{\theta}}$, $E_{\hat{L}} = \hat{L}_{NEUFENET}(\theta) - \hat{L}_{NEUFENET}(\tilde{\theta})$.

#### Theorem 5.8 (Main Result - Parametric Case):

Consider any NEUFENET architecture producing fields with grid spacing $h$. Let $\mathcal{H}$ denote the hypothesis class of all networks obeying that architecture. Suppose that $\Theta \in \mathcal{H}$ is a NEUFENET trained using the loss function $\hat{L}_{NEUFENET}$ defined in Equation 22. Then, its generalization error obeys:

$$\|e_G\|_{V^h_\theta} \leq Err_\Theta + Err_H + O(h^{\alpha+1}) \quad (33)$$

where $Err_\Theta$ is a term that only depends on the NEUFENET optimization procedure; $Err_H$ only depends on the choice of hypothesis class $\mathcal{H}$ and $\alpha$ is the local degree of the basis function as in Lemma 5.5.

---

## 6 Results and Experiments

### 6.1 Error Convergence for a Poisson Problem

At the outset, we would like to validate the error bounds stated in Section 5. To this end, we solve the following non-parametric Poisson's equation:

$$-\Delta u = f \quad \text{in } D \subset \mathbb{R}^2 \quad (35a)$$

$$u = 0 \quad \text{on } \partial D, \quad (35b)$$

where $D = [0, 1]^2$ is a two-dimensional square domain. The forcing is chosen as:

$$f = f(\mathbf{x}) = f(x, y) = 2\pi^2 \sin(\pi x) \sin(\pi y). \quad (36)$$

The exact solution to Equation 35 with the forcing function shown in Equation 36 is given by $u_{ex}(x, y) = \sin(\pi x) \sin(\pi y)$.

For solving this problem, we seek to train a NEUFENET that can predict the solution $u$ given the forcing $f$. At the discrete level, the network takes input $F^d$ and outputs $U^d$. The loss function Equation 11 takes the concrete form:

$$J(u) = \frac{1}{2}\int |\nabla u|^2 d\mathbf{x} - \int uf \, d\mathbf{x}. \quad (37)$$

#### Convergence Study:

To study convergence behavior, we repeat this procedure with varying mesh length $h$, starting from $h = 1/8$ and gradually decreasing $h$ till $h = 1/256$. The calculated errors for each resolution are reported with two sets of NEUFENET simulations:

1. **NEUFENET (No network)**: We completely remove the neural network and optimize the loss directly with respect to the function $u^h$, which is nothing but a classic Rayleigh-Ritz optimization. The absence of a neural network eliminates the error $e_H$. So the total error is a combination of only $e_h$ and $e_\theta$. The error plot has a slope of 2.

2. **NEUFENET (With network)**: We use a neural network and gradually increase network depth at different $h$ levels to keep $e_H$ negligible. The slope of 2 of the error curve once again confirms that both $e_H \approx 0$ and $e_\theta \approx 0$. Interestingly, if we do not keep $e_H$ negligible by increasing the depth of the network for smaller $h$, both $e_H$ and $e_\theta$ can dominate.

### 6.2 Poisson's Equation with Parametric Log Permeability

Our second illustration is the solution of the PDE defined in Section 2.1 (Equation 5), which is frequently used for simulating practical problems such as heat or mass transfer through an inhomogeneous media. We solve this problem in both 2D and 3D domains, i.e., $D = [0, 1]^2$ as well as $D = [0, 1]^3$; $\tilde{\nu}$ is now a function of $\mathbf{x} = (x, y)$ and is also parametric.

We seek a mapping of the form $u = G_{nn}(\nu)$, where $G_{nn}$ denotes the neural network. So $S^d$ refers to the discrete version of $\nu$. Following the principle of Karhunen-Loeve expansion as described in Appendix A, the infinite dimensional random space is truncated into a finite dimensional space. Thereafter, a finite set of samples are prepared from this space for the training process.

Suppose the number of samples is $N_s$. Then the loss function takes the concrete form:

$$J = \frac{1}{N_s} \sum_{i=1}^{N_s} \int_D \tilde{\nu}_i(\mathbf{x})|\nabla u_i(\mathbf{x})|^2 d\mathbf{x}, \quad (39)$$

where $u_i = G_{nn}(\nu_i, \theta)$.

Both Dirichlet and Neumann conditions are present in this equation. In NEUFENET, the Dirichlet conditions are applied exactly. The zero-Neumann condition is also applied exactly at the continuous level, since the boundary integrals vanish at the continuous level.

By optimizing the loss (Equation 39), we attempt to learn the distribution of the stochastic solution, given that the coefficients in the log permeability K-L sum come from a known range of values that depends on the parameter space $\omega$. We truncate the K-L sum after 6 terms. These six coefficients form a six-dimensional space from which the coefficient tuples $\{a_i\}_{i=1}^6$ can be drawn.

The NEUFENET is trained by selecting a finite number ($N_s$) of pseudo-random samples from this 6-dimensional space, specifically $a \in [-\sqrt{3}, \sqrt{3}]^6$. For the results shown below, we have taken $N_s = 65536$. We used the Adam optimization algorithm, with a learning rate of $10^{-4}$. Once the network is trained, we can perform inference by evaluating the solution for any diffusivity $\nu$ taken from the sample space.

### 6.2.1 Statistical Distribution of Solution

Since Equation 5 is parametric, we can compare the quality of solution from NEUFENET with a reference numerical solution in a statistical manner. We choose some points on the domain $D$ and evaluate the solution values at those query points for 16,384 samples of $\nu$, where the $\{a_i\}_{i=1}^6$ tuples are taken from a smaller subset of the full sample space, namely, $a \in [-1/4, 1/4]^6$. Therefore, at a particular query point, those 16,384 solution values approximately represent a distribution of the solution values at that point. This sample of solution values at each of those query points then allow us to create histograms of the solution values at each query point.

The histograms show a very close match between the histograms obtained from NEUFENET and a conventional FEM solver. This once again confirms that NEUFENET is effective in providing the correct statistics of the parametric Poisson equation.

### 6.3 3-D Poisson's Equation

So far, we have focused on two-dimensional problems. Although 2D problems are useful in demonstrating the key features and properties of NEUFENET method, a real test of neural PDE solvers lies in their ability to solve three-dimensional problems. NEUFENET can solve both 2D and 3D problems without much changes to the architecture.

To provide an example of this, we solve the 3D counterpart of the PDE defined in Equation 5, which is:

$$-\nabla \cdot (\tilde{\nu}(\mathbf{x})\nabla u) = 0 \quad \text{in } D = [0, 1]^3, \quad (40a)$$

$$u(x = 0, y, z) = 1, \quad (40b)$$

$$u(x = 1, y, z) = 0, \quad (40c)$$

$$\hat{\mathbf{n}} \cdot \nabla u = 0 \quad \text{on all other boundaries}, \quad (40d)$$

where $\hat{\mathbf{n}}$ denotes the outward normal to the boundary. Once again, the functional form of $\tilde{\nu}(\mathbf{x})$ is described in Appendix A. The loss function is a direct analogue of Equation 39:

$$J = \int_D \tilde{\nu}(\mathbf{x})|\nabla u(\mathbf{x})|^2 d\mathbf{x}. \quad (41)$$

---

## 7 Training Algorithms

### Algorithm 1: Instance PDE Solver

```
Require: S^d, α, TOL and max_epoch                    [α = learning rate]
1: Initialize G_nn
2: for epoch ← 1 to max_epoch do
3:    U^d_θ ← G_nn(S^d)
4:    Apply Dirichlet boundary conditions to U^d_θ
5:    loss = L_NEUFENET(S^d, U^d_θ)
6:    θ ← optimizer(θ, α, ∇_θ(loss))
7:    if loss < TOL then
8:        break
9:    end if
10: end for
```

### Algorithm 2: Parametric PDE Solver

```
Require: {S^d_i}^{N_s}_{i=1}, α, TOL and max_epoch    [α = learning rate]
1: Initialize G_nn
2: for epoch ← 1 to max_epoch do
3:    for mb ← 1 to max_mini_batches do
4:        Sample (S^d)_mb from the set {S^d_i}^{N_s}_{i=1}
5:        (U^d_θ)_mb ← G_nn((S^d)_mb)
6:        Apply Dirichlet boundary conditions on (U^d_θ)_mb
7:        loss_mb = L_NEUFENET((S^d_θ)_mb, (U^d_θ)_mb)
8:        θ ← optimizer(θ, α, ∇_θ(loss_mb))
9:    end for
10: end for
```

---

## 8 Conclusions and Future Directions

In this paper we develop a neural method NEUFENET for solving parametric PDEs where the discretization and the loss functions are inspired by the continuous Galerkin (cG) method and the Rayleigh-Ritz method respectively. Due to the choice of discretization scheme, NEUFENET inherits the approximation properties of the cG method. This allows us to:

1. Calculate spatial derivatives in the same way as in finite element methods
2. Perform spatial integration using simple Gaussian quadrature schemes
3. Apply Dirichlet and (zero) Neumann boundary conditions exactly
4. Derive a priori error estimates

The optimization problem is defined in terms of an energy functional derived from variational principles. This is in contrast to residual based minimization which is the more widely followed process across the current neural methods.

### Key Advantages of NEUFENET:

- **Theoretical bounds**: Unlike most neural PDE solvers, NEUFENET comes with theoretical convergence guarantees analogous to mesh convergence in traditional FEM
- **Exact boundary conditions**: Dirichlet conditions are applied exactly without penalty terms
- **Parametric capability**: Can handle families of PDEs with parametrized coefficients
- **Field-based approach**: Produces full-field solutions rather than point-wise predictions

### Identified Limitations and Future Work:

1. **Steady-state equations**: NEUFENET as described in this paper suits "steady-state" equations such as the Poisson's equation or other similar equations. It may require additional features for solving parabolic equations because the full space-time functional is not convex.

2. **Mesh requirement**: Since NEUFENET uses discretization provided by a finite element method, it is mesh-based. For an arbitrary geometry, such a mesh will need to be saved to memory. This can be memory-intensive, especially for 3D or higher dimensional problems. However, this issue can be alleviated by considering distributed frameworks.

3. **Future directions**: We anticipate that approaches that tightly integrate neural architectures with well developed scientific computing approaches will prove successful towards the goal of (near) real-time neural PDE inference.

---

## Figures and Diagrams

### Figure 1: Domain-to-Range vs Field-to-Field Mapping

**Description**:
- **(a) Conventional neural view (domain-to-range mapping)**: Shows how traditional neural methods take spatial coordinates $x_i$ as input and produce scalar outputs $u_i \in \mathbb{R}$ through a neural network $G_{nn}$. This represents point-wise prediction where the network learns a mapping $G_{nn}: D \to \mathbb{R}$.

- **(b) NEUFENET approach (field-to-field mapping)**: Illustrates how NEUFENET takes a discrete input field $S^d$ and produces a discretized field solution $U^d$ through the network $G_{nn}$. This is a field-to-field mapping that directly links powerful PDE analysis techniques. The terms $S^d$ and $U^d$ can be considered the discrete version of any meaningful pair of input and output relevant to the PDE.

**Key Distinction**: The shift from point-wise prediction to field-based prediction allows NEUFENET to leverage finite element theory and benefit from established numerical analysis techniques.

### Figure 2: FEM Elements and Quadrature Points

**Description**:
- **(Left)**: A single 2D element in FEM with black dots denoting "nodes" and red dots denoting 2x2 Gauss quadrature points.
- **(Right)**: A finite element mesh with 4x3 linear elements and 5x4 nodes. Each of these elements contains Gauss points for integration to be performed within that element. Within each element, the "first" quadrature point (marked "1" on left) is marked green, and others red.

### Figure 3: Quadrature Quantity Evaluation in FEM Context

**Description**: Shows how discrete field values $(U^d_\theta)_M$ are convolved with basis function kernels $K_{GP1}$ (containing basis function values at specific Gauss points) to evaluate the field at quadrature points. The resulting function values at Gauss points $((U^d_\theta)_{GP1})_M$ can then be used in integral evaluation through the FEM quadrature rule.

### Figure 4: U-Net Architecture for NEUFENET

**Description**: Diagram showing the U-Net architecture used in NEUFENET training. The network consists of:
- Input: Coefficient/forcing field
- Convolutional blocks with LeakyReLU and Batch Normalization
- Downsampling and upsampling paths
- Skip connections
- Output: Solution field
- Final layer: Sigmoid activation

The architecture efficiently processes structured grid data through progressively lower and higher resolutions.

### Figure 5: Solution to Poisson Equation on 256x256 Grid

**Description**: Contour plots showing:
- **(Left)**: The discrete forcing field $F^d$
- **(Middle-left)**: The solution $U^d$ obtained from NEUFENET with U-net architecture
- **(Middle-right)**: The exact solution $u_{ex} = \sin(\pi x)\sin(\pi y)$ evaluated on the mesh
- **(Right)**: The error $(U^d - U^d_{ex})$

Quantitative results: $\|u_\theta\| = 0.499979$, $\|u\| = 0.5$, $\|u_\theta - u\| = 2.4 \times 10^{-5}$

### Figure 6: Convergence of Error in L2 Norm

**Description**: Log-log plot showing error convergence behavior as mesh resolution $h$ decreases from $2^{-8}$ to $2^{-3}$. The plot compares three approaches:

1. **NEUFENET (No network)**: Classic Rayleigh-Ritz without neural network - shows error slope of 2, confirming theoretical convergence rate
2. **NEUFENET (With network)**: Neural network solution with gradually increased depth at finer resolutions - also shows slope of 2
3. **Conventional FEM**: Reference solution using numerical linear algebra (GMRES solver)

The consistent slope of 2 validates the theoretical error bounds and confirms that mesh discretization error dominates when optimization and model approximation errors are kept small.

### Figure 7: Parametric Poisson Solution with Log Permeability

**Description**: Shows results for a randomly selected parametric case with $a = (-0.24, -0.17, 0.13, 0.07, -0.07, 0.14)$:

- **(Left)**: Contours of $\ln(\nu)$ showing the heterogeneous diffusivity field
- **(Middle-left)**: NEUFENET prediction $(u_\theta)$
- **(Middle-right)**: Reference numerical solution using FEM $(u^h)$
- **(Right)**: Contours of the difference $(u_\theta - u^h)$

The close match between NEUFENET and FEM solutions demonstrates the method's effectiveness for parametric PDEs.

### Figure 8: Line Cuts for Parametric Solution

**Description**: 1D line cuts extracted from the 2D solution contours shown in Figure 7:
- **(Top row)**: x-parallel line cuts at $y = 0.2, 0.5, 0.8$
- **(Bottom row)**: y-parallel line cuts at $x = 0.2, 0.5, 0.8$

Plots show excellent agreement between NEUFENET (solid line) and numerical FEM (dashed line) solutions across all tested locations.

### Figure 9: Query Points for Histogram Analysis

**Description**: Spatial locations of 9 query points distributed across the domain $D$ at positions:
$(1/4, 1/4)$, $(1/2, 1/4)$, $(3/4, 1/4)$
$(1/4, 1/2)$, $(1/2, 1/2)$, $(3/4, 1/2)$
$(1/4, 3/4)$, $(1/2, 3/4)$, $(3/4, 3/4)$

These points are used to evaluate the statistical distribution of solutions across different random samples of the diffusivity field.

### Figure 10: Normalized Histograms at Query Points

**Description**: Probability density functions of solution values at each of the 9 query points, computed from 16,384 samples of the diffusivity parameter. Each subplot compares:
- **NEUFENET**: Solution distribution from the trained neural network (blue line)
- **Numerical**: Reference FEM solution distribution (red dashed line)

The excellent overlap of histograms across all query points confirms that NEUFENET accurately captures the statistical properties of parametric PDE solutions.

### Figure 11: 3D Poisson Problem Solution

**Description**: 3D visualization of the solution to the 3D Poisson equation (Equation 40) on a 64x64x64 mesh for $a = (-1, 1.4, 1.5, -1.3, -1.6, 0.3)$:

- **(Top left)**: 3D contours of $\ln(\nu(x,y,z))$ showing the heterogeneous diffusivity field
- **(Top right)**: 3D contours of the solution $u_\theta(x,y,z)$ from NEUFENET
- **(Bottom left)**: 3D contours of $\ln(\nu)$ with cross-sections
- **(Bottom right)**: 3D contours of the solution with cross-sections

The 3D visualization demonstrates NEUFENET's capability to handle three-dimensional problems without significant architectural modifications.

### Figure 12: Convergence Study with Variable Network Capacity

**Description**: Log-log plot comparing convergence behavior when network capacity is held fixed versus when it is adaptively increased:

1. **NEUFENET + Network (capacity unchanged)**: Fixed network architecture across all $h$ levels - error increases at coarser resolutions due to insufficient network capacity
2. **NEUFENET + Network (capacity enhanced)**: Network depth gradually increased at finer $h$ levels - achieves theoretical convergence slope of 2

This figure illustrates the importance of balancing discretization fineness with neural network capacity to maintain convergence properties.

### Figure 13: Randomly Selected Parametric Examples

**Description**: Contours for 5 randomly selected parametric examples showing:
- **(Left)**: Natural logarithm of diffusivity $\ln(\nu)$
- **(Mid-left)**: NEUFENET prediction $u_\theta$
- **(Mid-right)**: Conventional FEM reference solution $u^h$
- **(Right)**: Point-wise difference $(u_\theta - u^h)$

Associated Table 1 provides error metrics for each case, with relative errors ranging from 0.004 to 0.0069.

### Figure 14: Mean and Standard Deviation Fields

**Description**: Statistical fields computed over 65,536 parametric samples:
- **(Top row - Mean fields)**:
  - Left: NEUFENET mean solution
  - Middle: FEM reference mean solution
  - Right: Difference in mean fields
- **(Bottom row - Standard deviation fields)**:
  - Left: Standard deviation from NEUFENET
  - Middle: Standard deviation from FEM
  - Right: Difference in standard deviations

Associated Table 2 provides quantitative measures of mean and standard deviation field norms.

---

## Key Equations Reference

### Core PDE Formulation:

$$\mathcal{N}[u; s(\mathbf{x}, \omega)] = f(\mathbf{x}), \quad \mathbf{x} \in D, \omega \in \Omega \quad (1a)$$

$$\mathcal{B}[u] = g(\mathbf{x}), \quad \mathbf{x} \in \Gamma \quad (1b)$$

### Galerkin Weak Form:

$$B(u, w) = L(w) \quad \forall w \in V \quad (9)$$

### Energy Functional (Rayleigh-Ritz):

$$J(u) = \frac{1}{2}B(u, u) - L(u) \quad (11)$$

### Neural Network Parameterization:

$$u^h(\mathbf{x}; \theta) = \sum_{i=1}^N \phi_i(\mathbf{x})U_i(\theta) \quad (16)$$

### Loss Function for Instance PDE:

$$\theta^* = \arg\min_{\theta \in \Theta} J(u^h(\mathbf{x}; \theta)) \quad (18a)$$

### Loss Function for Parametric PDE:

$$\hat{L}_{NEUFENET}(\theta) = \frac{1}{N_s} \sum_{i=1}^{N_s} J(s(\omega_i), u^h(\mathbf{x}, \omega_i); \theta) \quad (22)$$

### Error Bound Theorem (Instance):

$$\|e_G\|_{V_\theta} \leq Err_\Theta + Err_H + O(h^{\alpha+1}) \quad (29)$$

### Error Bound Theorem (Parametric):

$$\|e_G\|_{V^h_\theta} \leq Err_\Theta + Err_H + O(h^{\alpha+1}) \quad (33)$$

---

## References

[1] Raissi, M, Perdikaris, P, Karniadakis, GE. Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. Journal of Computational Physics 2019;378:686–707.

[2] Rudy, S, Alla, A, Brunton, SL, Kutz, JN. Data-driven identification of parametric partial differential equations. SIAM Journal on Applied Dynamical Systems 2019;18(2):643–660.

[3] Tompson, J, Schlachter, K, Sprechmann, P, Perlin, K. Accelerating eulerian fluid simulation with convolutional networks. In: International Conference on Machine Learning. PMLR; 2017, p. 3424–3433.

[4] Raissi, M, Karniadakis, GE. Hidden physics models: Machine learning of nonlinear partial differential equations. Journal of Computational Physics 2018;357:125–141.

[5] Lu, L, Jin, P, Karniadakis, GE. Deeponet: Learning nonlinear operators for identifying differential equations based on the universal approximation theorem of operators. arXiv preprint arXiv:191003193 2019.

[6] Kharazmi, E, Zhang, Z, Karniadakis, GE. Variational physics-informed neural networks for solving partial differential equations. arXiv preprint arXiv:191200873 2019.

[7] Sirignano, J, Spiliopoulos, K. Dgm: A deep learning algorithm for solving partial differential equations. Journal of computational physics 2018;375:1339–1364.

[8-50] [Additional references as provided in original document...]

---

## Appendices

### A Representation of Random Diffusivity

With $\omega$ taken from the sample space $\Omega$, the diffusivity/permeability $\nu$ can be written as an exponential of a random quantity $Z$:

$$\nu = \exp(Z(\mathbf{x}; \omega)). \quad (42)$$

We assume that $Z$ is square integrable, i.e., $\mathbb{E}[|Z(\mathbf{x}; \omega)|^2] < \infty$. Then we can write $Z$ using the Karhunen-Loeve expansion [50], as:

$$Z(\mathbf{x}; \omega) = \bar{Z}(\mathbf{x}) + \sum_{i=1}^\infty \sqrt{\lambda_i}\phi_i(\mathbf{x})\psi_i(\omega), \quad (43)$$

where $\bar{Z}(\mathbf{x}) = \mathbb{E}(Z(\mathbf{x}, \omega))$, and $\psi_i(\omega)$ are independent random variables with zero mean and unit variance. $\lambda_i$ and $\phi_i(\mathbf{x})$ are the eigenvalues and eigenvectors corresponding to the Fredholm equation:

$$\int_D C_Z(s, t)\phi(s) ds = \lambda\phi(t), \quad (44)$$

where $C_Z(s, t)$ is the covariance kernel given by:

$$C_Z(\mathbf{s}, \mathbf{t}) = \sigma_z^2 \exp\left(-\left[\frac{s_1 - t_1}{\eta_1} + \frac{s_2 - t_2}{\eta_2} + \frac{s_3 - t_3}{\eta_3}\right]\right), \quad (45)$$

where $\eta_i$ is the correlation length in the $x_i$ coordinate.

For practical implementation, the infinite dimensional space is truncated to a finite dimensional space with $m = 6$ terms. The coefficients $a_i$ are uniformly distributed in $[-\sqrt{3}, \sqrt{3}]$, thus $a \in [-\sqrt{3}, \sqrt{3}]^6$.

### B Convergence Study Details

The convergence study demonstrates the interplay between discretization error $e_h$, modeling error $e_H$, and optimization error $e_\theta$. When network capacity is not sufficient (fixed network), the modeling error dominates at finer mesh resolutions, preventing convergence. When network capacity is adaptively increased, the method achieves theoretical convergence rates, confirming the validity of error bounds in Theorem 5.6 and Theorem 5.8.

### C Parametric Solutions Details

Extensive testing on parametric Poisson equations demonstrates:
- Solution accuracy across 65,536 random parameter samples
- Correct statistical properties (means and standard deviations match FEM)
- Computational efficiency compared to solving individual PDEs
- Scalability to 3D problems

---

## Document Information

- **Total Pages Extracted**: 20 pages of technical content
- **Figures Extracted**: 14 major figures with comprehensive descriptions
- **Equations Extracted**: 50+ key mathematical equations in LaTeX format
- **Algorithms**: 2 detailed training algorithms (instance and parametric)
- **Theoretical Results**: 8 main theoretical contributions (lemmas and theorems)
- **Test Cases**: Multiple numerical experiments validating theory
- **Domains**: 2D and 3D parametric PDE solutions

---

**End of README**
