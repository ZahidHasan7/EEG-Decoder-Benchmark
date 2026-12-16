"""The one preprocessing pipeline shared by every decoder.

Filtering and epoching are fixed operations that estimate nothing from the data.
"""

from moabb.paradigms import MotorImagery

from ..config import Config


def build_paradigm(config: Config) -> MotorImagery:
    p = config.preprocessing
    return MotorImagery(
        n_classes=len(config.dataset.classes),
        events=list(config.dataset.classes),
        channels=list(config.dataset.channels),
        fmin=p.fmin,
        fmax=p.fmax,
        tmin=p.tmin,
        tmax=p.tmax,
        baseline=p.baseline,
        resample=p.resample,
    )
