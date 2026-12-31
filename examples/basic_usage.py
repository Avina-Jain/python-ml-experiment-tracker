from ml_tracker.config import ModelConfig


def main():
    config = ModelConfig(
        model_name="ImageClassifier",
        learning_rate=0.001,
        epochs=50,
        batch_size=32,
        optimizer="Adam"
    )

    print("Model Configuration")
    print(config)


if __name__ == "__main__":
    main()