"""The publication separation plot: a readable cutoff, and an axis label that fits the figure."""

import pytest

pytest.importorskip("matplotlib")

from lensguard.server import figures  # noqa: E402

# A real fitted cutoff (LPIPS on an image-quality corpus) that the export once printed in full.
CUTOFF = 0.0876714438199997


def _separation_figure():
    rows = [("ACCEPT", 0.02), ("ACCEPT", 0.05), ("REJECT", 0.2), ("REJECT", 0.4)]
    samples = [
        {"sample_id": f"s{i}", "split": "calibration", "verdict": verdict, "lpips_score": score}
        for i, (verdict, score) in enumerate(rows)
    ]
    entry = {"candidate": "lpips", "threshold": CUTOFF}
    report = {"samples": samples, "corpus": {"calibration": len(samples)}}
    return figures._draw(report, entry, "separation", "calibration", True, figures._PRINT)


def test_cutoff_is_rounded_as_in_the_studio():
    label = _separation_figure().axes[0].get_xlabel()
    assert "0.0877" in label
    assert "0.08767" not in label


def test_axis_label_fits_inside_the_figure():
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = _separation_figure()
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    box = fig.axes[0].xaxis.label.get_window_extent(canvas.get_renderer())
    assert fig.bbox.x0 <= box.x0 and box.x1 <= fig.bbox.x1
