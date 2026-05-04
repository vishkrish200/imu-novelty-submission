.PHONY: test validate-submission smoke package-final clean

PYTHON ?= python3
PYTHONPATH := $(CURDIR)/src
export PYTHONPATH

test:
	$(PYTHON) -W error::ResourceWarning -m unittest discover tests

validate-submission:
	$(PYTHON) scripts/validate_submission.py --submission-dir submission

smoke:
	$(PYTHON) -m marginal_value.cli --help >/tmp/imu_novelty_cli_help.txt
	$(PYTHON) -m marginal_value.active.run_hidden_test --help >/tmp/imu_hidden_help.txt
	$(PYTHON) -m marginal_value.active.run_final --help >/tmp/imu_final_help.txt
	@echo "smoke-ok"

package-final:
	tmpdir=$$(mktemp -d /tmp/imu-final-package.XXXXXX); \
	$(PYTHON) -m marginal_value.cli package-final \
	  --config-path configs/final_package_exact_full_ts2vec_artifact_gate.json \
	  --output-dir "$$tmpdir" >/tmp/imu_run_final_package.log; \
	$(PYTHON) -m marginal_value.cli validate-final \
	  --package-dir "$$tmpdir" >/tmp/imu_run_final_validate.log; \
	rm -rf "$$tmpdir"; \
	echo "run-final-package-ok"

clean:
	find . -name '__pycache__' -prune -exec rm -rf {} +
	find . -name '*.pyc' -delete
	find . -name '.DS_Store' -delete
