#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = auscult-analysis
PYTHON_VERSION = 3.12
PYTHON_INTERPRETER = .venv/bin/python

#################################################################################
# COMMANDS                                                                      #
#################################################################################

## Create the virtual environment of README.md (PyTorch for the processor; ./scripts/setup_env.sh --help for the others)
.PHONY: create_environment
create_environment:
	./scripts/setup_env.sh

## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete

## Lint with ruff, the rules of pyproject.toml (pip install --no-deps -r requirements-dev.txt first)
.PHONY: lint
lint:
	$(PYTHON_INTERPRETER) -m ruff check ros2_anomaly tests scripts robot ros2

## Run the test suite
.PHONY: test
test:
	$(PYTHON_INTERPRETER) -m pytest

## List the stages of the reproduction, from the data deposit to the tables of the paper
.PHONY: stages
stages:
	$(PYTHON_INTERPRETER) -m ros2_anomaly.reproduce list

## Serve the documentation locally (MkDocs: requirements-docs.txt)
.PHONY: docs
docs:
	$(PYTHON_INTERPRETER) -m mkdocs serve -f ../mkdocs.yml

## Build the documentation and fail on any warning (MkDocs: requirements-docs.txt)
.PHONY: docs-build
docs-build:
	$(PYTHON_INTERPRETER) -m mkdocs build --strict -f ../mkdocs.yml

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@python3 -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
