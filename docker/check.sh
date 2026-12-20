#!/bin/sh
set -e
black --check awhbitahl tests tools
isort --check awhbitahl tests tools
pylint awhbitahl tools
pysayme check --behaviour
pytest tests -n auto -q -o faulthandler_timeout=900 --cov=awhbitahl --cov-fail-under=85 --durations=15
