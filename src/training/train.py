import os
from src.data.load_data import load_mnist
from src.models.cnn_model import build_model

def train():

    (x_train, y_train), (x_test, y_test) = load_mnist()

    model = build_model()

    model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=64,
        validation_data=(x_test, y_test)
    )

    os.makedirs("models", exist_ok=True)
    model.save("models/mnist_model.h5")

    print("Model saved successfully!")

if __name__ == "__main__":
    train()