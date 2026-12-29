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
