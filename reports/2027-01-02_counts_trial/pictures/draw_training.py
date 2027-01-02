"""Pictures of the arrays saved beside the training pictures (biopsy_*.npz).

    python draw_training.py <npz file or folder> <out dir> --scale counts|log1p

``--scale`` says what the regression arrays hold, from the run's config. The text saved inside
the arrays always says log1p, whatever the run fed in, so it is not used.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from draw_forecast import (  # noqa: E402
    INK,
    NAMES,
    NOT_FINITE,
    SCALE_WORDS,
    TARGETS,
    colour_limits,
    death_ticks,
    signed_log1p,
    stats_text,
)

REGRESSION_KEYS = ("y_reg", "y_hat_reg", "y_hat_forecast")
CLASS_KEYS = ("y_cls", "y_hat_cls")
ROW_ORDER = ("y_reg", "y_hat_reg", "y_hat_forecast", "y_cls", "y_hat_cls")
WHAT = {
    "y_reg": "recorded deaths",
    "y_hat_reg": "body estimate",
    "y_hat_forecast": (
        "the package's 'forecast' row\n(point body: gate x body,\nnot what a run forecasts)"
    ),
    "y_cls": "recorded: any deaths (0 or 1)",
    "y_hat_cls": "gate: probability of any deaths",
}


def to_deaths(values, scale):
    values = np.asarray(values, dtype=float)
    if scale == "log1p":
        return np.expm1(values)
    if scale == "counts":
        return values
    raise ValueError(f"unknown scale {scale!r}")


def row_label(key, scale):
    if key in CLASS_KEYS:
        return f"{key}\n{WHAT[key]}\nlinear scale"
    stored = "stored as log1p(deaths)" if scale == "log1p" else "stored as counts"
    return f"{key}\n{WHAT[key]}\n{stored}, drawn as\nsign(x) * log(1 + |x|)"


def draw_one(arrays, channel, scale, title, path):
    keys = [k for k in ROW_ORDER if k in arrays]
    deaths = {k: to_deaths(arrays[k][..., channel], scale) for k in keys if k in REGRESSION_KEYS}
    limits = colour_limits(list(deaths.values()))
    months = arrays.get("time_indices")
    n_times = arrays[keys[0]].shape[0]
    height = 3.0 * len(keys) + 1.6
    fig, axes = plt.subplots(
        len(keys), n_times, figsize=(3.0 * n_times + 4.6, height), squeeze=False
    )
    left, right = 2.9 / (3.0 * n_times + 4.6), 1 - 1.7 / (3.0 * n_times + 4.6)
    fig.subplots_adjust(
        left=left, right=right, bottom=0.01, top=1 - 1.3 / height, wspace=0.05, hspace=0.22
    )
    diverging = matplotlib.colormaps["RdBu_r"].copy()
    sequential = matplotlib.colormaps["Purples"].copy()
    diverging.set_bad(NOT_FINITE)
    sequential.set_bad(NOT_FINITE)
    regression_image = None
    for r, key in enumerate(keys):
        if key in REGRESSION_KEYS:
            drawn, values, cmap = signed_log1p(deaths[key]), deaths[key], diverging
            vmin, vmax = limits
        else:
            values = drawn = np.asarray(arrays[key][..., channel], dtype=float)
            cmap = sequential
            finite = drawn[np.isfinite(drawn)]
            top = float(finite.max()) if finite.size else 0.0
            vmin, vmax = 0.0, 1.0 if key == "y_cls" or top <= 0 else top
        for t in range(n_times):
            ax = axes[r, t]
            image = ax.imshow(
                np.ma.masked_invalid(drawn[t]), cmap=cmap, vmin=vmin, vmax=vmax,
                interpolation="nearest",
            )  # fmt: skip
            ax.set_xticks([])
            ax.set_yticks([])
            finite = values[t][np.isfinite(values[t])]
            if key in REGRESSION_KEYS:
                text = stats_text(values[t]).replace(" deaths", "").replace(", ", "\n", 1)
                text += " (deaths)"
            else:
                text = (
                    f"smallest {finite.min():.3g}, largest {finite.max():.3g}"
                    if finite.size
                    else "no finite value"
                )
            month = f"month_id {int(months[t])}\n" if r == 0 and months is not None else ""
            ax.set_title(month + text, fontsize=8, color=INK)
        axes[r, 0].set_ylabel(
            row_label(key, scale), rotation=0, ha="right", va="center", labelpad=8,
            fontsize=9, color=INK,
        )  # fmt: skip
        if key in REGRESSION_KEYS:
            regression_image = image
        else:
            box = axes[r, -1].get_position()
            fig.colorbar(image, cax=fig.add_axes((right + 0.01, box.y0, 0.012, box.height)))
    if regression_image is not None:
        n_reg = sum(k in REGRESSION_KEYS for k in keys)
        top_box, bottom_box = axes[0, -1].get_position(), axes[n_reg - 1, -1].get_position()
        cax = fig.add_axes((right + 0.01, bottom_box.y0, 0.012, top_box.y1 - bottom_box.y0))
        bar = fig.colorbar(regression_image, cax=cax)
        positions, labels = death_ticks(limits[1])
        bar.set_ticks(positions, labels=labels)
        bar.set_label("deaths", color=INK)
    fig.suptitle(
        f"{title}\ndeaths rows, {SCALE_WORDS}\n(white zero, blue below, red above)",
        fontsize=11, color=INK, y=1 - 0.12 / height,
    )  # fmt: skip
    fig.savefig(path, dpi=110)
    plt.close(fig)


def draw(source, out_dir, scale):
    source, out_dir = Path(source), Path(out_dir)
    files = [source] if source.is_file() else sorted(source.rglob("biopsy_*.npz"))
    if not files:
        raise FileNotFoundError(f"no biopsy_*.npz under {source}")
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for file in files:
        with np.load(file) as saved:
            arrays = {k: saved[k] for k in saved.files if k != "units"}
        for channel in range(arrays["y_reg"].shape[-1]):
            target = TARGETS[channel] if channel < len(TARGETS) else f"channel{channel}"
            # Two lessons can save the same file name in different folders.
            prefix = "" if file.parent == source or source.is_file() else f"{file.parent.name}_"
            path = out_dir / f"training_{prefix}{file.stem}_{target}.png"
            title = (
                f"{file.stem}: {NAMES.get(target, target)} "
                f"(channel {channel}; order state-based, non-state, one-sided), training crop"
            )
            draw_one(arrays, channel, scale, title, path)
            written.append(path)
            print(path)
    return written


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="one biopsy_*.npz, or a folder searched for them")
    parser.add_argument("out_dir")
    parser.add_argument("--scale", required=True, choices=("counts", "log1p"))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    draw(args.source, args.out_dir, args.scale)


if __name__ == "__main__":
    main()
