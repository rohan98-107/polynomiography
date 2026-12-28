"""Trace the fractal boundaries in a polynomiograph, using only the image.

    python analyze.py images/SM05WV2K96.png
"""
import argparse

import matplotlib.pyplot as plt

from DensityClass import *


def analyze(img_fp, n_points=200):
    """Return (points, groups): the sampled points and the boundary groups."""
    tri = getEntropy(img_fp, n=n_points)
    points = generatePointDict(generateEdgeDict(tri.points, tri.simplices))
    return tri.points, densityClasses2(points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image")
    parser.add_argument("--points", type=int, default=200, help="number of points to sample")
    parser.add_argument("--save", metavar="FILE", help="write the figure instead of showing it")
    args = parser.parse_args()

    points, groups = analyze(args.image, args.points)
    plt.imshow(plt.imread(args.image))
    plt.scatter(*points.T, s=8, color="black")
    for group in groups:
        plt.scatter(*zip(*group), s=16)
    plt.axis("off")
    plt.title(f"{len(points)} points, {len(groups)} boundary groups")
    if args.save:
        plt.savefig(args.save, bbox_inches="tight")
    else:
        plt.show()
