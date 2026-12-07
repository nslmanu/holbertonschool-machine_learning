#!/usr/bin/env python3
"""Module that creates a variational autoencoder"""
import tensorflow.keras as keras


def autoencoder(input_dims, hidden_layers, latent_dims):
    """Creates a variational autoencoder.

    input_dims: integer, dimensions of the model input
    hidden_layers: list, number of nodes for each hidden layer of the encoder
    latent_dims: integer, dimensions of the latent space representation
    Returns: encoder, decoder, auto
        encoder outputs the latent representation, the mean and the
        log variance, respectively
    """
    K = keras.backend  # raccourci pour les opérations mathématiques

    # ----- ENCODEUR : input_dims -> hidden_layers -> (mu, log_var) -----
    inputs = keras.Input(shape=(input_dims,))  # entrée : vecteur de 784
    x = inputs
    for nodes in hidden_layers:  # [512] : une couche cachée
        x = keras.layers.Dense(nodes, activation='relu')(x)
    mu = keras.layers.Dense(latent_dims, activation=None)(x)  # moyenne μ
    log_var = keras.layers.Dense(latent_dims, activation=None)(x)  # log σ²

    def sampling(args):
        """Reparameterization trick: z = mu + sigma * epsilon"""
        z_mean, z_log_var = args  # μ et log σ²
        epsilon = K.random_normal(shape=K.shape(z_mean))  # ε ~ N(0, 1)
        return z_mean + K.exp(z_log_var / 2) * epsilon  # σ = exp(log σ²/2)

    z = keras.layers.Lambda(sampling)([mu, log_var])  # tirage dérivable
    encoder = keras.Model(inputs, [z, mu, log_var])  # 3 sorties, cet ordre

    # ----- DÉCODEUR : latent_dims -> hidden_layers inversées -> input_dims --
    latent_inputs = keras.Input(shape=(latent_dims,))  # entrée : vecteur z
    y = latent_inputs
    for nodes in reversed(hidden_layers):  # miroir de l'encodeur
        y = keras.layers.Dense(nodes, activation='relu')(y)
    outputs = keras.layers.Dense(input_dims, activation='sigmoid')(y)  # 0..1
    decoder = keras.Model(latent_inputs, outputs)

    # ----- AUTOENCODEUR COMPLET : seul z (sortie [0]) va au décodeur -----
    z_out, mu_out, log_var_out = encoder(inputs)  # mêmes poids que encoder
    auto = keras.Model(inputs, decoder(z_out))

    # ----- PERTE = reconstruction (somme sur les pixels) + KL -----
    reconstruction = keras.losses.binary_crossentropy(
        inputs, auto.output) * input_dims  # BCE moyenne × 784 = somme
    kl = -0.5 * K.sum(1 + log_var_out - K.square(mu_out)
                      - K.exp(log_var_out), axis=-1)  # KL forme fermée
    auto.add_loss(K.mean(reconstruction + kl))  # moyenne sur le batch
    auto.compile(optimizer='adam')  # la perte est déjà ajoutée

    return encoder, decoder, auto
