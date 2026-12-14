#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = auscult-collector
PYTHON_INTERPRETER = .venv/bin/python

#################################################################################
# COMMANDS                                                                      #
#################################################################################

## Create the virtual environment (with the system packages, for the bt2 bindings) and install the package in editable mode
.PHONY: create_environment
create_environment:
	python3 -m venv --system-site-packages .venv && .venv/bin/pip install -e ".[all]"

## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete

## Lint with ruff (syntax errors and pyflakes, the rules of pyproject.toml)
.PHONY: lint
lint:
	$(PYTHON_INTERPRETER) -m ruff check src tests tools

## Run the test suite
.PHONY: test
test:
	$(PYTHON_INTERPRETER) -m pytest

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
