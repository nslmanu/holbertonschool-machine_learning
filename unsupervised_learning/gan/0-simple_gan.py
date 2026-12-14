#!/usr/bin/env python3
"""Simple GAN model"""
import tensorflow as tf
from tensorflow import keras


class Simple_GAN(keras.Model):
    """Simple GAN: a generator and a discriminator trained against each
    other with mean squared error losses"""

    def __init__(self, generator, discriminator, latent_generator,
                 real_examples, batch_size=200, disc_iter=2,
                 learning_rate=.005):
        """Initializes the GAN, its losses and its optimizers"""
        super().__init__()                     # init de keras.Model d'abord
        self.latent_generator = latent_generator
        self.real_examples = real_examples
        self.generator = generator
        self.discriminator = discriminator
        self.batch_size = batch_size
        self.disc_iter = disc_iter

        self.learning_rate = learning_rate
        self.beta_1 = .5                       # valeur standard
        self.beta_2 = .9                       # valeur standard

        # perte et optimiseur du générateur : D(fake) doit valoir 1
        self.generator.loss = lambda x: tf.keras.losses.MeanSquaredError()(
            x, tf.ones(x.shape))
        self.generator.optimizer = keras.optimizers.Adam(
            learning_rate=self.learning_rate,
            beta_1=self.beta_1, beta_2=self.beta_2)
        self.generator.compile(optimizer=generator.optimizer,
                               loss=generator.loss)

        # perte et optimiseur du discriminateur : D(real)=1, D(fake)=-1
        self.discriminator.loss = lambda x, y: (
            tf.keras.losses.MeanSquaredError()(x, tf.ones(x.shape))
            + tf.keras.losses.MeanSquaredError()(y, -1 * tf.ones(y.shape)))
        self.discriminator.optimizer = keras.optimizers.Adam(
            learning_rate=self.learning_rate,
            beta_1=self.beta_1, beta_2=self.beta_2)
        self.discriminator.compile(optimizer=discriminator.optimizer,
                                   loss=discriminator.loss)

    def get_fake_sample(self, size=None, training=False):
        """Generates a fake sample of size batch_size"""
        if not size:
            size = self.batch_size
        return self.generator(self.latent_generator(size), training=training)

    def get_real_sample(self, size=None):
        """Draws a random real sample of size batch_size"""
        if not size:
            size = self.batch_size
        sorted_indices = tf.range(tf.shape(self.real_examples)[0])
        random_indices = tf.random.shuffle(sorted_indices)[:size]
        return tf.gather(self.real_examples, random_indices)

    def train_step(self, useless_argument):
        """One training step: disc_iter steps for the discriminator,
        then one step for the generator"""
        for _ in range(self.disc_iter):
            with tf.GradientTape() as tape:    # surveille les poids de D
                real_sample = self.get_real_sample()
                fake_sample = self.get_fake_sample(training=True)
                discr_loss = self.discriminator.loss(
                    self.discriminator(real_sample, training=True),
                    self.discriminator(fake_sample, training=True))
            discr_gradients = tape.gradient(
                discr_loss, self.discriminator.trainable_variables)
            self.discriminator.optimizer.apply_gradients(
                zip(discr_gradients, self.discriminator.trainable_variables))

        with tf.GradientTape() as tape:        # surveille les poids de G
            fake_sample = self.get_fake_sample(training=True)
            gen_loss = self.generator.loss(
                self.discriminator(fake_sample, training=False))
        gen_gradients = tape.gradient(
            gen_loss, self.generator.trainable_variables)
        self.generator.optimizer.apply_gradients(
            zip(gen_gradients, self.generator.trainable_variables))

        return {"discr_loss": discr_loss, "gen_loss": gen_loss}
