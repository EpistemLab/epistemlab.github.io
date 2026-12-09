---
title: "Solve ∫e^xcos(x)dx using Linear Operators and Matrix Inversion"
date: 2026-12-08 22:00:00 -0600
categories: [Math, Linear Algebra]
tags: [Linear Operators, Matrix Inversion, Indefinite Integrals, Calculus]
math: true
---

## Navive approach: by applying Integration by parts twice

In calculus, we evaluate $\int e^x \cos x \, dx$ by applying integration by parts twice.

what is integration by parts?
$$
\begin{aligned}
\int u \, dv = uv - \int v \, du
\end{aligned}
$$

specifically
$$
\begin{aligned}
& \int e^x \cos x \, dx \\
&= \int \cos x \, d(e^x) \\
&= e^x \cos x  - \int e^x \, d(\cos x) \\
&= e^x \cos x + \int e^x \sin x \, d(x) \\
&= e^x \cos x + \int \sin x \, d(e^x) \\
&= e^x \cos x + e^x \sin x  - \int e^x \, d(\sin x) \\
&= \cos x e^x + e^x \sin x - \int e^x \cos x \, d(x) \\
\end{aligned}
$$

now let A = $\int e^x \cos x \, dx$, then we have:
$$
\begin{aligned}
& A = e^x \cos x + e^x \sin x - A \\
& 2A = e^x \cos x + e^x \sin x \\
& A = \frac{1}{2} e^x \cos x + \frac{1}{2} e^x \sin x \\
\end{aligned}
$$

that is naive method, and it is too complicated and error-prone. Are there a better approach?

The answer is yes, we could solve it by using Linear Operator and Matrix Inversion.

## Advance Approach: solving via using Linear Operators and Matrix Inversion

### Analyzing

let us analyze this problem $\int e^x \cos x \, dx$

1. Finding $\int e^x \cos x \, dx$ is equivalent to finding a differentiable function F(x) which satisfies D(F) = $e^x \cos x$, where $D=\frac{d}{dx}$
2. Construct a subspace $V=\operatorname{span}\{e^x \cos x$, $e^x \sin x\}$ inside the space of differentiable functions, and verify that ${e^x \cos x$, $e^x \sin x}$ are linearly independent (hence form a basis for V)
3. Verify that V is an invariant subspace under D (i.e. $D(V) \subseteq V$), so that the restriction $D\vert_V: V \to V$ is a well-defined linear operator
4. With respect to the ordered basis $\beta = (e^x \cos x, e^x \sin x)$, write the matrix representation $[D\vert_V]_\beta$ and express the integrand $e^x \cos x$ as a coordinate vector
5. Check whether M is invertible (by verifying $\det(M) \neq 0$) and find its inverse matrix $M^{-1}$
6. Solve for the coefficients of the particular antiderivative $F \in V$ using $M^{-1}$, and add an arbitrary constant $C \in \mathbb{R}$ to obtain the general indefinite integral

### Solution

Solve it step by step

#### Step 1: Reformular as a Differential Operator Equation

To evaluate $\int e^x \cos x \, dx$, we seek a differentiable function F(x) such that:

   $D(F) = $e^x \cos x$, where $D = \frac{d}{dx}$

#### Step 2: Verify linear independent and establish the basis

Let $V = \operatorname{span}\{e^x \cos x, e^x \sin x\}$ be a space of differentiable real-valued funtions on $\mathbb{R}$

To verify linear independence, we show that:

$c_1 e^x \cos x + c_2 e^x \sin x = 0$ for all $x \in \mathbb{R}$ iff $c_1 = c_2 = 0$

$$
\begin{aligned}
& c_1 e^x \cos x + c_2 e^x \sin x = 0 \\
& c_1 \cos x + c_2 \sin x = 0 && \text{ // $e^x \neq 0$ }\\
& \text{ a: setting x=0:} \\
& & c_1 \cos 0 + c_2 \sin 0 = 0 \\
& & c_1 = 0 \\
& \text{ b: setting $x=\frac{\pi}{2}$:} \\
& & c_1 \cos \frac{\pi}{2} + c_2 \sin \frac{\pi}{2} = 0 \\
& & c_2 = 0 \\
\end{aligned}
$$

Thus, ${e^x \cos x, e^x \sin x}$ are linear independently, and forms an ordered basis $\beta = (e^x \cos x, e^x \sin x)$ for $V, dim V = 2$

#### Step 3: Verify D-invariance of V

compute the action of D on each basis vector

$$
\begin{aligned}
D(e^x \cos x) = e^x \cos x - e^x \sin x \in V \\
D(e^x \sin x) = e^x \cos x + e^x \sin x \in V \\
\end{aligned}
$$

By the linearity of D, for any $g = a e^x \cos x + b e^x \sin x \in V$

$D(g) = aD(e^x \cos x) + bD(e^x \sin x) \in V$

Hence $D(V) \subseteq V$, which means V is an invariant subspace under D, and the restriction $D\vert_V: V \to V$ is a well-defined linear operator

#### Step 4: Matrix Representation and Coordinate Equation

Express the images of the basis vectors as coordinate vectors with respect to $\beta$

$$
\begin{aligned}
[D(e^x \cos x)]|_\beta = \begin{bmatrix} 1 \\ -1 \end{bmatrix}\\
[D(e^x \sin x)]|_\beta = \begin{bmatrix} 1 \\ 1 \end{bmatrix}\\
\end{aligned}
$$

placing these as columns gives the matrix reprentation $M=[D\vert_V]_\beta$

$$M = \begin{bmatrix} 1 & 1 \\ -1 & 1\end{bmatrix}$$

Let $F(x) = a e^x \cos x + b e^x \sin x \in V$ be a particular antiderivative, so:

$$ [F]_\beta = \begin{bmatrix} a \\ b \end{bmatrix}$$

Since the integrand has coordinate vector:
$$ [e^x \cos x]_\beta = \begin{bmatrix} 1 \\ 0\end{bmatrix}$$

The operator equation $D\vert_V(F) = e^x \cos x$ translates to the matrix equation

$$\begin{bmatrix} 1 & 1 \\ -1 & 1\end{bmatrix} \begin{bmatrix} a \\ b \end{bmatrix} = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$$

#### Step 5: Check Invertibility and Compute $M^{-1}$

$$det(M) = ad - bc = 1*1 - 1*(-1) = 2 \neq 0$$

Since $det(M) \neq 0$, M is invertible

Now we can compute $M^{-1}$

$$
\begin{aligned}
& M^{-1} = \frac{1}{\det M} \begin{bmatrix} d & -b \\ -c & a\end{bmatrix} \\
& = \frac{1}{2} \begin{bmatrix} 1 & -1 \\ 1 & 1\end{bmatrix} \\
\end{aligned}
$$

#### Step 6: Solve for the Coefficient and Conclude

$$
\begin{aligned}
& M \begin{bmatrix} a \\ b \end{bmatrix} = \begin{bmatrix} 1 \\ 0 \end{bmatrix} \\
& \begin{bmatrix} a \\ b \end{bmatrix} = M^{-1} \begin{bmatrix} 1 \\ 0 \end{bmatrix} \\
& \begin{bmatrix} a \\ b \end{bmatrix} = \frac{1}{2} \begin{bmatrix} 1 & -1 \\ 1 & 1\end{bmatrix} \begin{bmatrix} 1 \\ 0 \end{bmatrix} \\
& \begin{bmatrix} a \\ b \end{bmatrix} = \begin{bmatrix} \frac{1}{2} \\ \frac{1}{2} \end{bmatrix}
\end{aligned}
$$

Therefor, a particular antiderivative in V is:
$$F(x) = \frac{1}{2} e^x \cos x + \frac{1}{2} e^x \sin x$$

Adding the arbitrary constant $C \in \mathbb{R}$ yield the genral indefinite integral:
$$F(x) = \frac{1}{2} e^x \cos x + \frac{1}{2} e^x \sin x + C$$

## Concept

1. Vector Space[^1]
2. Subspace[^2]
3. Span[^3]
4. Linear Independent[^4]
5. Basis & Dimension[^5][^6]
6. Linear Operator & Linear Transformation[^7][^8]
7. Derievative Operator[^9]
8. Invariant Subspace & Restriction[^10]

## Reference

[^1]: Weisstein, Eric W. "Vector Space." *MathWorld*--A Wolfram Web Resource. <https://mathworld.wolfram.com/VectorSpace.html>
[^2]:Weisstein, Eric W. "Subspace." *MathWorld*--A Wolfram Web Resource. <https://mathworld.wolfram.com/Subspace.html>
[^3]:Weisstein, Eric W. "Vector Space Span." *MathWorld*--A Wolfram Web Resource. <https://mathworld.wolfram.com/VectorSpaceSpan.html>
[^4]:Weisstein, Eric W. "Linearly Independent." *MathWorld*--A Wolfram Web Resource. <https://mathworld.wolfram.com/LinearlyIndependent.html>
[^5]:Weisstein, Eric W. "Vector Basis." *MathWorld*--A Wolfram Web Resource. <https://mathworld.wolfram.com/VectorBasis.html>
[^6]:Weisstein, Eric W. "Dimension." *MathWorld*--A Wolfram Web Resource. <https://mathworld.wolfram.com/Dimension.html>
[^7]:Weisstein, Eric W. "Linear Operator." *MathWorld*--A Wolfram Web Resource. <https://mathworld.wolfram.com/LinearOperator.html>
[^8]:Weisstein, Eric W. "Linear Transformation." *MathWorld*--A Wolfram Web Resource. <https://mathworld.wolfram.com/LinearTransformation.html>
[^9]:Weisstein, Eric W. "Differential Operator." *MathWorld*--A Wolfram Web Resource. <https://mathworld.wolfram.com/DifferentialOperator.html>
[^10]:Weisstein, Eric W. "Invariant Subspace." *MathWorld*--A Wolfram Web Resource. <https://mathworld.wolfram.com/InvariantSubspace.html>