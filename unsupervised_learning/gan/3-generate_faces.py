#!/usr/bin/env python3
"""Convolutional generator and discriminator for 16x16 faces"""
from tensorflow import keras


def convolutional_GenDiscr():
    """Builds a convolutional generator and discriminator
    Returns: generator, discriminator"""

    def get_generator():
        """Generator: latent vector (16,) -> image (16, 16, 1)"""
        inputs = keras.Input(shape=(16,))
        x = keras.layers.Dense(2048, activation=keras.layers.Activation(
            "tanh"))(inputs)                                      # 2048
        x = keras.layers.Reshape((2, 2, 512))(x)                  # 2x2x512
        for filters in (64, 16, 1):                # 2 -> 4 -> 8 -> 16
            x = keras.layers.UpSampling2D()(x)                    # taille x2
            x = keras.layers.Conv2D(filters, (3, 3), padding="same")(x)
            x = keras.layers.BatchNormalization()(x)
            x = keras.layers.Activation("tanh")(x)
        return keras.Model(inputs, x, name="generator")

    def get_discriminator():
        """Discriminator: image (16, 16, 1) -> score (1,)"""
        inputs = keras.Input(shape=(16, 16, 1))
        x = inputs
        for filters in (32, 64, 128, 256):         # 16 -> 8 -> 4 -> 2 -> 1
            x = keras.layers.Conv2D(filters, (3, 3), padding="same")(x)
            x = keras.layers.MaxPooling2D()(x)                    # taille /2
            x = keras.layers.Activation("tanh")(x)
        x = keras.layers.Flatten()(x)                             # 256
        outputs = keras.layers.Dense(1, activation="tanh")(x)     # [-1, 1]
        return keras.Model(inputs, outputs, name="discriminator")

    return get_generator(), get_discriminator()
