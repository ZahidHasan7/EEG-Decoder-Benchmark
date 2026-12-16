"""Print the active Python/PyTorch hardware environment."""

import json

from eeg_decoder_benchmark.training.device import environment_report

if __name__ == "__main__":
    print(json.dumps(environment_report(), indent=2))
