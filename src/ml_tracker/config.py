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

        if self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive")

        if self.epochs <= 0:
            raise ValueError("Epochs must be positive")