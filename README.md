# ML Experiment Tracker

A lightweight Python library for managing and tracking
machine learning experiments.

## Implemented

- Model configuration through `ModelConfig`
- Validation for non-empty model and optimizer names
- Validation for finite, positive numeric learning rates
- Validation for positive integer epoch and batch-size values
- Base tracker and experiment-related exception types

## Planned

- Experiment registration and management
- Metric tracking
- Experiment comparison
- Persistent experiment storage

## Installation

Clone the repository and install:

pip install -e ".[dev]"

## Run tests

pytest -v

## Code quality

ruff check .

See [`examples/basic_usage.py`](examples/basic_usage.py) for a model configuration example.