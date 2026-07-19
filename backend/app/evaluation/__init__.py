"""The evaluation gate: measure an asset, then decide whether it clears the bar.

`metrics.py` does the measuring (models from the hub). `gate.py` does the deciding and is
**pure** — scores in, verdict out, no I/O — so the product's most consequential logic can
be tested at its real decision boundaries without a GPU or a network.
"""
