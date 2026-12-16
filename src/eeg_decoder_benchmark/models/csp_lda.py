"""Leakage-safe CSP + LDA decoder."""

from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline


def build_csp_lda(n_components: int = 6, reg: str | float | None = None) -> Pipeline:
    """Create a pipeline; CSP is fitted only when the pipeline is fitted on a train fold."""
    if n_components < 2:
        raise ValueError("n_components must be >= 2")
    return Pipeline(
        [
            ("csp", CSP(n_components=n_components, reg=reg, log=True, norm_trace=False)),
            ("classifier", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ]
    )
