import pytest

from ml_tracker.config import ModelConfig


def test_valid_model_config():
    config = ModelConfig(
        model_name="NeuralNetwork",
        learning_rate=0.001,
        epochs=50,
        batch_size=32,
        optimizer="Adam"
    )

    assert config.model_name == "NeuralNetwork"
    assert config.learning_rate == 0.001
    assert config.epochs == 50
    assert config.batch_size == 32
    assert config.optimizer == "Adam"


def test_invalid_learning_rate():
    with pytest.raises(ValueError):
        ModelConfig(
            model_name="NeuralNetwork",
            learning_rate=-0.001,
            epochs=50,
            batch_size=32,
            optimizer="Adam"
        )


def test_invalid_epochs():
    with pytest.raises(ValueError):
        ModelConfig(
            model_name="NeuralNetwork",
            learning_rate=0.001,
            epochs=0,
            batch_size=32,
            optimizer="Adam"
        )


def test_empty_model_name():
    with pytest.raises(ValueError):
        ModelConfig(
            model_name=" ",
            learning_rate=0.001,
            epochs=50,
            batch_size=32,
            optimizer="Adam"
        )