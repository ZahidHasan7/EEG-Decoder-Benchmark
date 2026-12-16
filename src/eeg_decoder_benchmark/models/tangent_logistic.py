"""Riemannian tangent-space + logistic-regression decoder."""

from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_tangent_logistic(
    covariance_estimator: str = "oas", c: float = 1.0, max_iter: int = 2000, seed: int = 42
) -> Pipeline:
    """Build train-only covariance reference, tangent projection and classifier."""
    if c <= 0 or max_iter < 1:
        raise ValueError("c must be positive and max_iter >= 1")
    return Pipeline(
        [
            ("covariance", Covariances(estimator=covariance_estimator)),
            ("tangent", TangentSpace(metric="riemann")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=c, max_iter=max_iter, random_state=seed)),
        ]
    )
