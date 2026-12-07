#!/usr/bin/env python3
"""Module that creates a vanilla autoencoder"""
import tensorflow.keras as keras


def autoencoder(input_dims, hidden_layers, latent_dims):
    """Creates a vanilla autoencoder.

    input_dims: integer, dimensions of the model input
    hidden_layers: list, number of nodes for each hidden layer of the encoder
    latent_dims: integer, dimensions of the latent space representation
    Returns: encoder, decoder, auto
    """
    # ----- ENCODEUR : input_dims -> hidden_layers -> latent_dims -----
    inputs = keras.Input(shape=(input_dims,))  # entrée : vecteur de 784
    x = inputs
    for nodes in hidden_layers:  # 128 puis 64 : on compresse
        x = keras.layers.Dense(nodes, activation='relu')(x)
    latent = keras.layers.Dense(latent_dims, activation='relu')(x)  # goulot
    encoder = keras.Model(inputs, latent)  # modèle encodeur autonome

    # ----- DÉCODEUR : latent_dims -> hidden_layers inversées -> input_dims --
    latent_inputs = keras.Input(shape=(latent_dims,))  # entrée : vecteur z
    y = latent_inputs
    for nodes in reversed(hidden_layers):  # 64 puis 128 : on décompresse
        y = keras.layers.Dense(nodes, activation='relu')(y)
    outputs = keras.layers.Dense(input_dims, activation='sigmoid')(y)  # 0..1
    decoder = keras.Model(latent_inputs, outputs)  # modèle décodeur autonome

    # ----- AUTOENCODEUR COMPLET : entrée -> encodeur -> décodeur -----
    auto = keras.Model(inputs, decoder(encoder(inputs)))  # chaîne les deux
    auto.compile(optimizer='adam', loss='binary_crossentropy')  # énoncé

    return encoder, decoder, auto
