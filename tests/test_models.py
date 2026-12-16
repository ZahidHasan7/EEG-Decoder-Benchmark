import numpy as np

from eeg_decoder_benchmark.models.csp_lda import build_csp_lda
from eeg_decoder_benchmark.models.tangent_logistic import build_tangent_logistic


def test_classical_models_fit_predict_four_classes():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(80, 8, 128)).astype("float32")
    y = np.tile(np.arange(4), 20)
    for model in (build_csp_lda(), build_tangent_logistic()):
        model.fit(X[:64], y[:64])
        prediction = model.predict(X[64:])
        assert prediction.shape == (16,)
        assert set(np.unique(prediction)) <= set(range(4))
