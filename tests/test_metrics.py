from eeg_decoder_benchmark.training.metrics import classification_metrics


def test_metrics_return_four_class_values():
    result = classification_metrics([0, 1, 2, 3], [0, 1, 1, 3])
    assert result["accuracy"] == 0.75
    assert len(result["per_class_recall"]) == 4
    assert len(result["confusion_matrix"]) == 4
