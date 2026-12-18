import numpy as np

from eeg_decoder_benchmark.statistics.effect_sizes import holm_correction
from eeg_decoder_benchmark.statistics.permutation import paired_sign_flip


def test_exact_sign_flip_is_reproducible_and_reports_n():
    result = paired_sign_flip(np.array([0.8, 0.7, 0.9]), np.array([0.6, 0.6, 0.7]))
    assert result["n_subjects"] == 3 and 0 <= result["p_value"] <= 1
    assert result["mean_paired_difference"] > 0


def test_holm_correction():
    result = holm_correction([0.01, 0.04, 0.03])
    assert len(result["p_adjusted"]) == 3
    assert all(0 <= p <= 1 for p in result["p_adjusted"])


def test_protocol_gap_detects_consistent_drop():
    import pandas as pd

    from eeg_decoder_benchmark.statistics.protocol_gap import protocol_gap_tests

    rows = []
    for subject in range(1, 10):
        for _fold in range(5):
            rows.append(("csp_lda", "within_session", subject, 0.75 + 0.01 * subject, None))
        rows.append(("csp_lda", "loso_source_only", subject, 0.45 + 0.01 * subject, "none"))
        rows.append(("csp_lda", "loso_source_only", subject, 0.90, "euclidean"))
    frame = pd.DataFrame(rows, columns=["model", "protocol", "subject", "accuracy", "alignment"])
    (result,) = protocol_gap_tests(frame)
    assert result["model_b"] == "loso_source_only"
    # EA rows are excluded, so the gap is exactly 0.30 for every subject.
    assert abs(result["mean_paired_difference"] - 0.30) < 1e-9
    assert result["p_value"] <= 2 / 2**9 + 1e-12


def test_statistics_families_keep_research_questions_separate():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_statistics.py"
    spec = importlib.util.spec_from_file_location("run_statistics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    family = module._family
    assert family({"comparison_type": "decoder", "protocol": "within_session"}) == (
        "RQ1_within_session_decoders"
    )
    assert family(
        {"comparison_type": "protocol_gap", "protocol": "x", "model_b": "loso_source_only"}
    ) == ("RQ2_within_vs_cross_subject")
    assert family({"comparison_type": "euclidean_alignment", "protocol": "x"}) == (
        "RQ3_euclidean_alignment"
    )
    assert family({"comparison_type": "decoder", "protocol": "loso_source_only"}) == "exploratory"


def test_config_within_session_eegnet_budget(config):
    assert config.models.eegnet_within_epochs >= config.models.eegnet_epochs
    assert config.models.eegnet_within_patience > config.models.eegnet_patience
