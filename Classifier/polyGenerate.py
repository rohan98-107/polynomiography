"""Draw polynomiographs: pictures of Newton's method on a polynomial.

    python polyGenerate.py                            # z^5 - 1
    python polyGenerate.py 1 0 -2 2 --cmap twilight   # z^3 - 2z + 2
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np


def ddx(f, z, h=1e-6):
    """Derivative of f at z: exact for np.poly1d, central difference otherwise."""
    if isinstance(f, np.poly1d):
        return f.deriv()(z)
    return (f(z + h) - f(z - h)) / (2 * h)


def Newton(z, f, max_iter=100, eps=1e-5):
    """Run Newton's method from every point in z at once.

    Returns (steps, z, converged), each with the same shape as z.
    """
    z = np.array(z, dtype=complex)
    steps = np.full(z.shape, max_iter)
    active = np.ones(z.shape, dtype=bool)
    with np.errstate(all="ignore"):
        for i in range(max_iter):
            step = f(z[active]) / ddx(f, z[active])
            done = np.abs(step) < eps
            z[active] -= step
            index = np.flatnonzero(active)
            steps.flat[index[done]] = i
            # Stop following points that converged or were sent to infinity.
            active.flat[index[done | ~np.isfinite(step)]] = False
            if not active.any():
                break
    return steps, z, steps < max_iter


def polynomiograph(p, n=700, extent=(-1.5, 1.5, -1.5, 1.5), max_iter=100):
    """Return (image, roots). Each pixel is its root's index plus its step count."""
    xmin, xmax, ymin, ymax = extent
    x, y = np.meshgrid(np.linspace(xmin, xmax, n), np.linspace(ymin, ymax, n))
    steps, z, converged = Newton(x + 1j * y, p, max_iter)
    image = steps.astype(float)
    roots, index = np.unique(np.round(z[converged], 3), return_inverse=True)
    image[converged] += index.reshape(-1)
    return image, roots


def plot(p, n=700, extent=(-1.5, 1.5, -1.5, 1.5), cmap="Reds", save=None):
    """Show the polynomiograph of p, or write it to the path given by save."""
    image, roots = polynomiograph(p, n, extent)
    if save:
        plt.imsave(save, image, cmap=cmap, origin="lower")
    else:
        plt.imshow(image, cmap=cmap, extent=extent, origin="lower")
        plt.xlabel("Re z")
        plt.ylabel("Im z")
        plt.show()
    return roots


# More to try:
#   butterfly  plot(lambda z: z**9 + z**2 - 4*z + 5, cmap="inferno", extent=(-1.1, -0.8, -0.2, 0.2))
#   tower      plot(lambda z: (z - 5)**3 + z - 1, cmap="brg", extent=(7, 30, -5, 5))
#   dog        plot(lambda z: z**4 + z - 1, cmap="tab20c", extent=(-0.8, 1.5, -0.9, 0.9))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw the polynomiograph of a polynomial.")
    parser.add_argument("coefficients", nargs="*", type=complex, default=[1, 0, 0, 0, 0, -1],
                        help="highest degree first, e.g. 1 0 0 -1 for z^3 - 1")
    parser.add_argument("-n", type=int, default=700, help="image size in pixels")
    parser.add_argument("--extent", nargs=4, type=float, default=(-1.5, 1.5, -1.5, 1.5),
                        metavar=("XMIN", "XMAX", "YMIN", "YMAX"))
    parser.add_argument("--cmap", default="Reds", help="any Matplotlib colormap")
    parser.add_argument("--save", metavar="FILE", help="write an image instead of opening a window")
    args = parser.parse_args()

    p = np.poly1d(args.coefficients)
    found = plot(p, args.n, args.extent, args.cmap, args.save)
    print("Roots reached:", ", ".join(f"{r:.3f}" for r in found))
