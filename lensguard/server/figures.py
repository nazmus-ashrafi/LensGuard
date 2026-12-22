"""Vector figures drawn only from the saved report."""

from __future__ import annotations

import io
import textwrap
from threading import Lock
from typing import Literal, NamedTuple

Chart = Literal["roc", "separation", "matrix", "agreement"]
Style = Literal["studio", "publication"]
Format = Literal["pdf", "svg"]
Split = Literal["heldout", "calibration", "all"]

# Matplotlib shares font caches and rcParams across request threads.
_render_lock = Lock()


class Palette(NamedTuple):
    paper: str
    ink: str
    grid: str
    primary: str
    accent: str
    negative: str
    positive: str


_DARK = Palette("#212121", "#ededed", "#494949", "#b4b4b4", "#ffb900", "#ff7272", "#30c999")
_LIGHT = Palette("#ffffff", "#242424", "#dddddd", "#606060", "#ac6200", "#c4313e", "#007d5c")
_PRINT = Palette("#ffffff", "#181818", "#dddddd", "#185787", "#995000", "#ad361a", "#006856")


class MissingRenderer(Exception):
    """The optional renderer is not installed."""


def _roc(ax, entry, colors):
    roc = entry.get("roc")
    if not roc or not roc["curve"]:
        raise ValueError("This report has no saved calibration curve.")
    points, fitted, held = roc["curve"], roc["fitted"], roc["heldout"]
    if any(p.get(k) is None for p in (fitted, held) for k in ("fpr", "tpr")) or any(
        held.get(k) is None for k in ("fpr_low", "fpr_high", "tpr_low", "tpr_high")
    ):
        raise ValueError("The report lacks a saved ROC point or its uncertainty bounds.")
    ax.step(
        [p["fpr"] for p in points],
        [p["tpr"] for p in points],
        where="post",
        marker="o",
        ms=2,
        color=colors.primary,
        label="Calibration",
    )
    ax.plot([0, 1], [0, 1], "--", color=colors.ink, lw=0.8, alpha=0.65, label="Chance")
    x, y = fitted["fpr"], fitted["tpr"]
    ax.vlines(x, x, y, color=colors.accent, linestyle=":")
    ax.plot(x, y, "*", color=colors.accent, ms=12, label="Fitted cutoff", zorder=4)
    x, y = held["fpr"], held["tpr"]
    ax.hlines(y, held["fpr_low"], held["fpr_high"], color=colors.ink, lw=1)
    ax.vlines(x, held["tpr_low"], held["tpr_high"], color=colors.ink, lw=1)
    ax.plot([held["fpr_low"], held["fpr_high"]], [y, y], "|", color=colors.ink, ms=6)
    ax.plot([x, x], [held["tpr_low"], held["tpr_high"]], "_", color=colors.ink, ms=6)
    ax.plot(
        x,
        y,
        "D",
        ms=4,
        color=colors.negative if y < x else colors.primary,
        markeredgecolor=colors.paper,
        label="Held-out · 95% CI",
        zorder=5,
    )
    ticks = [0, 0.25, 0.5, 0.75, 1]
    ax.set(
        xlim=(-0.05, 1.05),
        ylim=(-0.05, 1.05),
        xticks=ticks,
        yticks=ticks,
        xlabel="Rejects passed",
        ylabel="Accepts kept",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncols=2,
        frameon=False,
        columnspacing=1,
        handlelength=1.6,
        fontsize="small",
    )


def _jitter(sample_id):
    """Match the Studio dot positions, including JavaScript's UTF-16 code units."""
    data = sample_id.encode("utf-16-le")
    value = 7
    for i in range(0, len(data), 2):
        value = (value * 31 + data[i] + 256 * data[i + 1]) & 0xFFFFFFFF
    return (value % 100 / 100 - 0.5) * 0.55


def _separation(ax, entry, samples, colors):
    key = entry["candidate"] + "_score"
    cutoff = entry.get("threshold")
    if cutoff is None or any(s.get(key) is None for s in samples):
        raise ValueError("The cutoff or calibration scores are missing from this report.")
    for row, verdict, color in [(1, "ACCEPT", colors.primary), (0, "REJECT", colors.negative)]:
        group = [s for s in samples if s["verdict"] == verdict]
        ax.scatter(
            [s[key] for s in group],
            [row + _jitter(s["sample_id"]) for s in group],
            color=color,
            alpha=0.8,
            s=14,
            linewidths=0,
            marker="o" if row or colors != _PRINT else "^",
        )
    ax.axvline(cutoff, linestyle="--", color=colors.accent, lw=1.4)
    ax.margins(x=0.08)
    ax.set(
        yticks=[0, 1],
        yticklabels=["Rejected", "Accepted"],
        ylim=(-0.6, 1.6),
        # Two lines and four decimals, as in the Studio: one long line overran the
        # 3.5 in publication width and was cut off at "(n =".
        xlabel=f"Score\nCutoff {cutoff:.4f}  ·  Calibration (n = {len(samples)})",
    )


def _matrix(ax, entry, samples, split, colors):
    candidate = entry["candidate"]
    if any(type(s.get("gate", {}).get(candidate)) is not bool for s in samples):
        raise ValueError("This report lacks saved gate decisions for the requested split.")
    counts = [[0, 0], [0, 0]]
    for s in samples:
        counts[["ACCEPT", "REJECT"].index(s["verdict"])][int(not s["gate"][candidate])] += 1
    ax.grid(False)
    for i, row in enumerate(counts):
        for j, count in enumerate(row):
            color = colors.negative if i != j else colors.primary
            ax.fill_between([j - 0.48, j + 0.48], i - 0.47, i + 0.47, color=color, alpha=0.12)
            ax.text(j, i, str(count), ha="center", va="center", weight="bold", fontsize="x-large")
    label = {"heldout": "Held-out", "calibration": "Calibration", "all": "Both splits"}[split]
    ax.set(
        xticks=[0, 1],
        xticklabels=["Gate passes", "Gate blocks"],
        yticks=[0, 1],
        yticklabels=["Human\naccepted", "Human\nrejected"],
        xlim=(-0.5, 1.5),
        ylim=(1.5, -0.5),
        xlabel=f"{label} (n = {len(samples)})",
    )
    ax.tick_params(length=0)


def _agreement(ax, entry, colors):
    h = entry["heldout"]
    j, low, high = h.get("youden_j"), h.get("j_low"), h.get("j_high")
    if None in (j, low, high):
        raise ValueError("This report has no complete held-out J interval.")
    color = colors.positive if low > 0 else colors.negative if high < 0 else colors.primary
    ax.axvline(0, color=colors.ink, ls="--", lw=0.8)
    ax.hlines(0, low, high, color=color, lw=2.5)
    ax.plot([low, high], [0, 0], "|", color=color, ms=10, mew=1.5)
    ax.plot(j, 0, "o", color=colors.ink, markeredgecolor=colors.paper, ms=6)
    ax.set(
        xlim=(-1.05, 1.05),
        xticks=[-1, 0, 1],
        xticklabels=["−1", "0 · Chance", "+1"],
        yticks=[],
        xlabel=f"J = {j:.3f}   ·   95% CI [{low:.3f}, {high:.3f}]",
    )


def _draw(report, entry, chart, split, publication, c):
    from matplotlib.figure import Figure

    heights = {"roc": 3.8, "matrix": 2.5, "separation": 2.35, "agreement": 1.65}
    titles = {
        "roc": "ROC curve",
        "matrix": "Verdict comparison",
        "separation": "Score separation",
        "agreement": "Held-out J",
    }
    title = textwrap.fill(f"{titles[chart]}  ·  {entry['candidate']}", 30 if publication else 54)
    height = heights[chart] + 0.2 * title.count("\n")
    fig = Figure(
        figsize=(3.5, height) if publication else (6.4, height * 1.25), layout="constrained"
    )
    ax = fig.subplots()
    ax.set_title(title, loc="left", weight="bold", pad=9)
    ax.set_axisbelow(True)
    ax.grid(color=c.grid, linestyle="--", linewidth=0.6)
    if chart == "roc":
        _roc(ax, entry, c)
    elif chart == "agreement":
        _agreement(ax, entry, c)
    else:
        scope = "calibration" if chart == "separation" else split
        splits = ("calibration", "heldout") if scope == "all" else (scope,)
        samples = []
        for part in splits:
            rows = [s for s in report.get("samples", []) if s["split"] == part]
            if not rows or len(rows) != report["corpus"][part]:
                raise ValueError(f"The saved {part} sample list is incomplete.")
            samples.extend(rows)
        if chart == "separation":
            _separation(ax, entry, samples, c)
        else:
            _matrix(ax, entry, samples, scope, c)
    return fig


def render(
    report: dict, entry: dict, chart: Chart, style: Style, fmt: Format, split: Split, dark: bool
) -> bytes:
    with _render_lock:
        try:
            import matplotlib as mpl
        except ModuleNotFoundError as exc:
            if exc.name != "matplotlib":
                raise
            raise MissingRenderer(
                'Install the optional renderer with pip install "lensguard[figures]" '
                "in the LensGuard environment, then restart Studio."
            ) from exc

        publication = style == "publication"
        c = _PRINT if publication else _DARK if dark else _LIGHT
        options = {
            "font.size": 8 if publication else 10,
            "font.family": "DejaVu Sans",
            "savefig.bbox": None,
            "text.usetex": False,
            "text.parse_math": False,
            "pdf.fonttype": 42,
            "figure.facecolor": c.paper,
            "axes.facecolor": c.paper,
            "text.color": c.ink,
            "axes.labelcolor": c.ink,
            "axes.edgecolor": c.grid,
            "xtick.color": c.ink,
            "ytick.color": c.ink,
        }
        with mpl.rc_context(options):
            fig = _draw(report, entry, chart, split, publication, c)
            out = io.BytesIO()
            fig.savefig(out, format=fmt, facecolor=c.paper, metadata={"Creator": "LensGuard"})
            return out.getvalue()
