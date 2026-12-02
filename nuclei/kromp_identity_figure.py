"""Illustrate one source-verified raster value collision on the Wilms test field."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from .kromp_data import load_field, read_manifest


def draw(data: Path, out: Path):
    field = next(f for f in read_manifest(data) if f.id == "otherspecimen_3")
    image, decoded = load_field(field)
    with Image.open(field.source_mask) as source:
        released = np.asarray(source)

    # Select the first reused value whose two visible nuclei are both fully in frame.
    border = np.unique(np.concatenate((decoded[0], decoded[-1], decoded[:, 0], decoded[:, -1])))
    for value in np.unique(released[released > 0]):
        ids = np.unique(decoded[released == value])
        if len(ids) == 2 and not np.isin(ids, border).any() and np.all(released[np.isin(decoded, ids)] == value):
            break
    else:
        raise ValueError("No verified pair shares a released TIFF value. Prepare the audited Kromp masks first.")

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), width_ratios=[1.65, 1, 1], layout="constrained")
    overview = axes[0]
    overview.imshow(image, cmap="gray", vmin=0, vmax=1)
    overview.set_title(f"Wilms field · released TIFF value {value}")
    for ax, identity, color in zip(axes[1:], ids, ("#ffbf47", "#4ae2df")):
        selected = decoded == identity
        y, x = np.nonzero(selected)
        x0, x1 = max(0, x.min() - 12), min(image.shape[1], x.max() + 13)
        y0, y1 = max(0, y.min() - 12), min(image.shape[0], y.max() + 13)
        window = np.s_[y0:y1, x0:x1]
        overview.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                     fill=False, edgecolor=color, linewidth=1.6))
        ax.imshow(image[window], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.contour(selected[window], levels=[0.5], colors=[color], linewidths=1.2)
        ax.set_title(f"Decoded nucleus {identity}")
    for ax in axes:
        ax.set_axis_off()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/kromp"))
    parser.add_argument("--out", type=Path, default=Path("results/kromp_comparison/figures/wilms_identity.png"))
    args = parser.parse_args()
    draw(args.data, args.out)
