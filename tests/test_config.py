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


@pytest.mark.parametrize("learning_rate", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_learning_rate(learning_rate):
    with pytest.raises(ValueError, match="finite positive number"):
        ModelConfig(
            model_name="NeuralNetwork",
            learning_rate=learning_rate,
            epochs=50,
            batch_size=32,
            optimizer="Adam"
        )


@pytest.mark.parametrize("learning_rate", [True, False, "0.001", None, 1 + 2j])
def test_invalid_learning_rate_type(learning_rate):
    with pytest.raises(ValueError, match="finite positive number"):
        ModelConfig(
            model_name="NeuralNetwork",
            learning_rate=learning_rate,
            epochs=50,
            batch_size=32,
            optimizer="Adam"
        )


@pytest.mark.parametrize("epochs", [0, -1, 1.5, True, False])
def test_invalid_epochs(epochs):
    with pytest.raises(ValueError):
        ModelConfig(
            model_name="NeuralNetwork",
            learning_rate=0.001,
            epochs=epochs,
            batch_size=32,
            optimizer="Adam"
        )


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True, False])
def test_invalid_batch_size(batch_size):
    with pytest.raises(ValueError):
        ModelConfig(
            model_name="NeuralNetwork",
            learning_rate=0.001,
            epochs=50,
            batch_size=batch_size,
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


def test_empty_optimizer():
    with pytest.raises(ValueError):
        ModelConfig(
            model_name="NeuralNetwork",
            learning_rate=0.001,
            epochs=50,
            batch_size=32,
            optimizer=" "
        )