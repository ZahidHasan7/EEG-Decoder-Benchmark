# One-command reproduction: `make all` runs every experiment, check, figure and report
# from a fresh clone. Results are never overwritten unless you pass OVERWRITE=1.
#
#   make setup      install the locked environment (with EEGNet and plotting extras)
#   make check      lint + tests (offline, no download)
#   make all        data -> classical -> MOABB reference -> EEGNet -> stats -> figures -> report
#   make classical  everything except EEGNet (fast first pass, CPU only)

UV      ?= uv
RUN     := $(UV) run python
TABLES  := results/tables
FLAGS   := $(if $(OVERWRITE),--overwrite,)

.PHONY: all setup check lint test data within loso reference compare eegnet stats figures report classical clean-results

all: check data within loso reference compare eegnet stats figures report

classical: check data within loso reference compare

setup:
	$(UV) sync --all-groups --extra deep --extra plots

lint:
	$(UV) run ruff check src tests scripts
	$(UV) run ruff format --check src tests scripts

test:
	$(UV) run pytest -q

check: lint test

data:
	$(RUN) scripts/check_device.py
	$(RUN) scripts/validate_dataset.py $(FLAGS)

within:
	$(RUN) scripts/run_within_session.py $(FLAGS)

loso:
	$(RUN) scripts/run_cross_subject.py --protocol source_only $(FLAGS)
	$(RUN) scripts/run_cross_subject.py --protocol calibration $(FLAGS)
	$(RUN) scripts/run_cross_subject.py --protocol calibration --ea $(FLAGS)

reference:
	$(RUN) scripts/run_moabb_reference.py $(FLAGS)

compare:
	$(RUN) scripts/compare_benchmark.py $(FLAGS) \
	  --observed $(TABLES)/within_session_classical_subject_summary.csv \
	  --reference $(TABLES)/moabb_reference_within_session.csv

eegnet:
	$(RUN) scripts/run_eegnet.py --protocol within_session $(FLAGS)
	$(RUN) scripts/run_eegnet.py --protocol source_only $(FLAGS)
	$(RUN) scripts/run_eegnet.py --protocol calibration $(FLAGS)
	$(RUN) scripts/run_eegnet.py --protocol calibration --ea $(FLAGS)

stats:
	$(RUN) scripts/run_statistics.py $(FLAGS) --output $(TABLES)/statistics.json --input \
	  $(TABLES)/within_session_classical.csv \
	  $(TABLES)/loso_source_only_unaligned.csv \
	  $(TABLES)/loso_calibration_unaligned.csv \
	  $(TABLES)/loso_calibration_ea.csv \
	  $(wildcard $(TABLES)/eegnet_within_session.csv $(TABLES)/eegnet_source_only.csv \
	             $(TABLES)/eegnet_calibration.csv $(TABLES)/eegnet_calibration_ea.csv)

figures:
	$(RUN) scripts/generate_figures.py $(FLAGS) --input $(TABLES)/within_session_classical.csv \
	  --output-dir results/figures/within_session
	$(RUN) scripts/generate_figures.py $(FLAGS) --input $(TABLES)/loso_source_only_unaligned.csv \
	  --output-dir results/figures/loso_source_only

report:
	$(RUN) scripts/generate_report.py $(FLAGS) --input $(TABLES)/within_session_classical.csv \
	  --output paper/generated_within_session_summary.md
	$(RUN) scripts/generate_report.py $(FLAGS) --input $(TABLES)/loso_source_only_unaligned.csv \
	  --output paper/generated_loso_summary.md

clean-results:
	@echo "Refusing to delete results automatically; remove files under results/ by hand."
