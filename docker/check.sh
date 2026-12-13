#!/bin/sh
set -e
black --check awhbitahl tests tools
pylint awhbitahl tests tools
pytest tests --pysayme --pysayme-behaviour --timeout=0 -k pysayme -p no:xdist -q
pytest tests -n auto -q -o faulthandler_timeout=900 --cov=awhbitahl --cov-fail-under=85
