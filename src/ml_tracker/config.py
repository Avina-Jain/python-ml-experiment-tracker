import math
from dataclasses import dataclass


@dataclass
class ModelConfig:
    model_name: str
    learning_rate: float
    epochs: int
    batch_size: int
    optimizer: str

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("Model name cannot be empty")

        if not self.optimizer.strip():
                    raise ValueError("Optimizer cannot be empty")

        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")

        if (
            isinstance(self.epochs, bool)
            or not isinstance(self.epochs, int)
            or self.epochs <= 0
        ):
            raise ValueError("Epochs must be a positive integer")

        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size <= 0
        ):
            raise ValueError("Batch size must be a positive integer")