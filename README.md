# polynomiography

Fractals from finding the roots of polynomials. This repository draws **polynomiographs**, pictures of how a root-finding method behaves across the complex plane, and experiments with tracing their fractal boundaries from the image alone.

| $z^2 - 1$ | $z^3 - 1$ | $z^5 - 1$ |
|:---:|:---:|:---:|
| <img src="Classifier/images/D1W68LOJY7.png" width="240" alt="Two smooth regions separated by a straight vertical line"> | <img src="Classifier/images/VWRGDLGHA2.png" width="240" alt="Three regions separated by a braided fractal boundary"> | <img src="Classifier/images/SM05WV2K96.png" width="240" alt="Five regions separated by five fractal branches"> |

## Quick start

```bash
git clone https://github.com/rohan98-107/polynomiography.git
cd polynomiography
pip install -r requirements.txt
cd Classifier

python polyGenerate.py                                  # z^5 - 1
python polyGenerate.py 1 0 -2 2 --cmap twilight         # z^3 - 2z + 2
python polyGenerate.py 1 0 0 -1 --save cubic.png        # write a file instead
```

Coefficients go from the highest degree to the lowest, including zeros. Run `python polyGenerate.py -h` for the other options.

From Python, `plot` accepts any function of `z`:

```python
from polyGenerate import plot

plot(lambda z: z**9 + z**2 - 4*z + 5, cmap="inferno", extent=(-1.1, -0.8, -0.2, 0.2))
```

## Where the fractals come from

### Newton's method as a dynamical system

To find a root of a polynomial $p$ of degree $d$, Newton's method starts from a guess $z_0$ and repeats

$$z_{k+1} = N(z_k), \qquad N(z) = z - \frac{p(z)}{p'(z)}.$$

$N$ is a rational function, so this is a dynamical system on the complex plane together with the point at infinity. Its finite fixed points are exactly the roots of $p$. Differentiating gives

$$N'(z) = \frac{p(z) p''(z)}{p'(z)^2},$$

which is zero at every simple root $r$. Nearby points are therefore pulled in very quickly, with the error roughly squaring at each step:

$$z_{k+1} - r \approx \frac{p''(r)}{2 p'(r)} (z_k - r)^2.$$

### Basins of attraction

The **basin** of a root $r$ is the set of starting points that end up there:

$$B(r) = \left\lbrace z_0 \in \mathbb{C} : N^k(z_0) \to r \text{ as } k \to \infty \right\rbrace.$$

To draw the picture, each pixel is used as a starting point $z_0$. Its value is

$$\text{(index of the root reached)} + \text{(number of steps taken)},$$

which is then mapped to a color. The smooth bands inside a basin are contours of equal step count.

### Why the boundaries are fractal

**Two roots: a straight line.** For $p(z) = z^2 - 1$, substitute $w = \frac{z-1}{z+1}$. Newton's method becomes simply $w \mapsto w^2$. Points with $|w| < 1$ go to the root $1$, and points with $|w| > 1$ go to $-1$. The boundary $|w| = 1$ is the set of points equally far from both roots, which is the straight line in the first image. The same holds for any quadratic with two distinct roots (Cayley, 1879).

**Three or more roots: a fractal.** The boundary of the basins is the **Julia set** $J$ of $N$, and a basic theorem of complex dynamics says that *every* basin has the same boundary:

$$\partial B(r_1) = \partial B(r_2) = \cdots = \partial B(r_d) = J.$$

With two roots, a simple curve can manage this. With three or more, any point where two regions meet must also touch all the others, however far you zoom in. No ordinary smooth curve can do that. Wherever two colors approach each other, smaller pieces of the remaining colors have to appear between them, and the same is true around those pieces. That is the braided chain in the pictures.

**Why it repeats at every scale.** The Julia set satisfies $N^{-1}(J) = J$, and $N$ maps $d$ points to one (when the roots are distinct). Each piece of the boundary is therefore copied, slightly distorted, throughout the plane.

**Why $z^d - 1$ has $d$ branches.** Here

$$N(z) = \frac{(d-1) z^d + 1}{d z^{d-1}}.$$

Rotating the plane by $2\pi/d$ commutes with $N$, so the picture has $d$-fold symmetry. The origin is a pole: starting points near it are thrown far away and have to work their way back, which creates the hub where the branches meet.

### When Newton's method fails

Not every starting point reaches a root. For $p(z) = z^3 - 2z + 2$,

$$N(0) = 1, \qquad N(1) = 0,$$

so a start at $0$ bounces between $0$ and $1$ forever. The cycle is attracting, so a whole region around it fails too. In

```bash
python polyGenerate.py 1 0 -2 2 --cmap twilight
```

these are the solid patches with no bands inside them.

## Going backwards: from image to boundary

The original question behind this project was how much of a polynomial can be recovered from its picture. `analyze.py` does the first part, tracing the fractal boundary:

```bash
python analyze.py images/SM05WV2K96.png
```

1. **Sample points where the image is most complex.** The local entropy $H = -\sum_i q_i \log_2 q_i$, where $q_i$ is the share of nearby pixels with gray level $i$, is highest along the Julia set.
2. **Connect them** with a Delaunay triangulation.
3. **Keep the points whose edges vary sharply in length.** Those lie between the dense boundary and the empty interior of a basin.
4. **Group neighboring points.** Each group is drawn in its own color.

This is experimental. It traces the boundary but does not report the roots or the degree. `DensityClass.py` has further tools for merging groups and estimating roots, which need tuning for each image.

## Files

Everything is in `Classifier/`.

| File | Purpose |
|---|---|
| `polyGenerate.py` | Newton's method and drawing |
| `analyze.py` | Boundary tracing from an image |
| `PolyClassifier.py`, `ClassifierMain.py`, `DensityClass.py` | Functions used by `analyze.py`, plus earlier experiments |
| `Simulation.py`, `Entropy.py` | Unfinished image segmentation experiments; `Simulation.py` needs local files that aren't included |
| `images/`, `pixelmaps/` | Sample images and extracted pixel data |

## Background

- B. Kalantari, *Polynomial Root-Finding and Polynomiography*, World Scientific, 2008. Kalantari introduced the term "polynomiography".
- J. Milnor, *Dynamics in One Complex Variable*, Princeton University Press, 2006. Covers Julia sets and basins of attraction.

Most of this code was written in 2017. Some helpers, including the entropy-point sampling, are adapted from a blog post, as noted in `PolyClassifier.py`.
