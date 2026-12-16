"""Riemannian tangent-space + logistic-regression decoder."""

from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_tangent_logistic(
    covariance_estimator: str = "oas",
    c: float = 1.0,
    max_iter: int = 2000,
    seed: int = 42,
    standardize: bool = False,
) -> Pipeline:
    """Build train-only covariance reference, tangent projection and classifier.

    The default matches MOABB's reference ``TS+LR`` pipeline (OAS covariances,
    Riemannian tangent space, logistic regression with C=1) so that within-session
    scores can be compared like-for-like. ``standardize=True`` inserts a
    ``StandardScaler`` after the tangent projection; it is off by default because it
    gives the many near-noise off-diagonal tangent features the same weight as the
    informative ones, which hurt accuracy badly in the planted-signal positive control
    (tests/test_end_to_end.py).
    """
    if c <= 0 or max_iter < 1:
        raise ValueError("c must be positive and max_iter >= 1")
    steps = [
        ("covariance", Covariances(estimator=covariance_estimator)),
        ("tangent", TangentSpace(metric="riemann")),
    ]
    if standardize:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", LogisticRegression(C=c, max_iter=max_iter, random_state=seed)))
    return Pipeline(steps)
