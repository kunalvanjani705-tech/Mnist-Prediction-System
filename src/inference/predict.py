import tensorflow as tf
import numpy as np

def load_model(model_path="models/mnist_model.h5"):
    return tf.keras.models.load_model(model_path)

def predict_image(model, image):

    image = image.astype("float32") / 255.0
    image = image.reshape(1, 28, 28, 1)

    prediction = model.predict(image)
    return np.argmax(prediction)