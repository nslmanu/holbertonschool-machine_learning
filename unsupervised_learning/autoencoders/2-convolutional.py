#!/usr/bin/env python3
"""Module that creates a convolutional autoencoder"""
import tensorflow.keras as keras


def autoencoder(input_dims, filters, latent_dims):
    """Creates a convolutional autoencoder.

    input_dims: tuple of integers, dimensions of the model input
    filters: list, number of filters for each convolutional layer
        in the encoder
    latent_dims: tuple of integers, dimensions of the latent space
        representation
    Returns: encoder, decoder, auto
    """
    # ----- ENCODEUR : (28, 28, 1) -> (4, 4, 8) -----
    inputs = keras.Input(shape=input_dims)  # image (28, 28, 1)
    x = inputs
    for f in filters:  # 16, 8, 8 filtres
        x = keras.layers.Conv2D(f, (3, 3), padding='same',
                                activation='relu')(x)  # taille inchangée
        x = keras.layers.MaxPooling2D((2, 2), padding='same')(x)  # ÷2
        # 28 -> 14 -> 7 -> 4 (padding 'same' : 7/2 arrondi au-dessus = 4)
    encoder = keras.Model(inputs, x)  # sortie (4, 4, 8) = latent_dims

    # ----- DÉCODEUR : (4, 4, 8) -> (28, 28, 1) -----
    latent_inputs = keras.Input(shape=latent_dims)  # (4, 4, 8)
    y = latent_inputs
    rev = filters[::-1]  # filtres inversés : 8, 8, 16
    for i, f in enumerate(rev):
        pad = 'valid' if i == len(rev) - 1 else 'same'  # avant-dernière
        y = keras.layers.Conv2D(f, (3, 3), padding=pad,
                                activation='relu')(y)
        y = keras.layers.UpSampling2D((2, 2))(y)  # ×2
        # 4 -> 8 -> 16 -> (valid : 16-2 = 14) -> 28
    outputs = keras.layers.Conv2D(input_dims[-1], (3, 3), padding='same',
                                  activation='sigmoid')(y)  # 1 canal, 0..1
    decoder = keras.Model(latent_inputs, outputs)  # sortie (28, 28, 1)

    # ----- AUTOENCODEUR COMPLET -----
    auto = keras.Model(inputs, decoder(encoder(inputs)))
    auto.compile(optimizer='adam', loss='binary_crossentropy')

    return encoder, decoder, auto
