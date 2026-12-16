import numpy as np
from eeg_decoder_benchmark.statistics.permutation import paired_sign_flip
from eeg_decoder_benchmark.statistics.effect_sizes import holm_correction


def test_exact_sign_flip_is_reproducible_and_reports_n():
    result=paired_sign_flip(np.array([.8,.7,.9]),np.array([.6,.6,.7]))
    assert result["n_subjects"]==3 and 0<=result["p_value"]<=1
    assert result["mean_paired_difference"]>0


def test_holm_correction():
    result=holm_correction([.01,.04,.03])
    assert len(result["p_adjusted"])==3
    assert all(0<=p<=1 for p in result["p_adjusted"])
