import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from tensorflow.keras.layers import LeakyReLU, BatchNormalization
from tensorflow.keras.models import load_model
from keras import Model
from keras.applications.inception_v3 import InceptionV3
from scipy.stats import gaussian_kde
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.manifold import MDS
import time
import os
import seaborn as sns
import pandas as pd
import pickle
import gc
import psutil
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache


tf.keras.backend.clear_session()
# os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

# Configuration
zdim = 512
epochs = 150   #150
batch_size = 32
initial_lr = 0.0001
beta = 0.2  # KL loss weight
gamma = 0.1  # Perceptual loss weight
alpha = 0.2  # LeakyReLU alpha
d_reg = 5
metric_interval =10
name = '3facies_2d_80k'


HIGH_RES_CONFIG = {
    'dpi': 300,
    'figsize_multiplier': 1.5,
    'font_size': 12,
    'title_font_size': 14,
    'line_width': 2.5,
    'marker_size': 80,
    'hist_bins': 150,
    'save_formats': ['png', 'svg']
}

# Data loading and preprocessing
X_train = np.load('datasets/Three_facies_2d.npy').astype('float32')

# Normalize to [-1, 1] if not already
if X_train.max() > 1.0:
    X_train = (X_train - X_train.min()) / (X_train.max() - X_train.min()) * 2 - 1

# Split data
train_size = int(0.9 * len(X_train))  # More training data
x_train = X_train[:train_size]
x_test = X_train[train_size:]

# Dimensions
latent_dim = zdim
ni, nj, nz = X_train.shape[1], X_train.shape[2], X_train.shape[3]

noise = np.random.normal(0, 1, (5 * 5, zdim))



class MemoryOptimizer:
    """Class for memory optimization during training."""

    @staticmethod
    def memory_usage():
        """Return memory usage in MB."""
        process = psutil.Process()
        return process.memory_info().rss / 1024 ** 2

    @staticmethod
    def clear_memory():
        """Clear TensorFlow and Python memory."""
        tf.keras.backend.clear_session()
        gc.collect()

    @staticmethod
    def batch_generator(data, batch_size):
        """Generator for batch processing to save memory."""
        n_samples = len(data)
        for i in range(0, n_samples, batch_size):
            yield data[i:i + batch_size]

    @staticmethod
    def check_memory(threshold_mb=8000):
        """Check if memory is below threshold."""
        current_memory = MemoryOptimizer.memory_usage()
        if current_memory > threshold_mb:
            MemoryOptimizer.clear_memory()
            print(f"Memory cleared. Current usage: {current_memory:.2f} MB")
            return True
        return False


class StaticMetrics:
    """Class for calculating static geostatistical metrics."""

    @staticmethod
    def variogram_2d(data, lag_distances=None, max_lag=None):
        """Calculate 2D variogram."""
        if len(data.shape) == 4:  # [batch, height, width, channels]
            data = data[..., 0]  # Use first channel

        n_samples, height, width = data.shape[:3]

        if lag_distances is None:
            if max_lag is None:
                max_lag = min(height, width) // 2
            lag_distances = np.arange(1, max_lag + 1)

        variogram = np.zeros(len(lag_distances))
        counts = np.zeros(len(lag_distances))

        for i in range(height):
            for j in range(width):
                for k, lag in enumerate(lag_distances):
                    # Horizontal direction
                    if j + lag < width:
                        for sample in range(n_samples):
                            diff = data[sample, i, j] - data[sample, i, j + lag]
                            variogram[k] += diff ** 2
                            counts[k] += 1

                    # Vertical direction
                    if i + lag < height:
                        for sample in range(n_samples):
                            diff = data[sample, i, j] - data[sample, i + lag, j]
                            variogram[k] += diff ** 2
                            counts[k] += 1

        variogram = variogram / (2 * counts)
        variogram[counts == 0] = 0

        return lag_distances, variogram

    @staticmethod
    def variogram_2d_optimized(data, lag_distances=None, max_lag=None):
        """Optimized vectorized variogram calculation."""
        if len(data.shape) == 4:
            data = data[..., 0]

        n_samples, height, width = data.shape[:3]

        if lag_distances is None:
            if max_lag is None:
                max_lag = min(height, width) // 2
            lag_distances = np.arange(1, max_lag + 1)

        variogram = np.zeros(len(lag_distances))
        counts = np.zeros(len(lag_distances))

        # Vectorize over samples
        for k, lag in enumerate(lag_distances):
            # Horizontal differences
            if lag < width:
                diff_h = data[:, :, :-lag] - data[:, :, lag:]
                variogram[k] += np.sum(diff_h ** 2) * n_samples
                counts[k] += diff_h.size

            # Vertical differences
            if lag < height:
                diff_v = data[:, :-lag, :] - data[:, lag:, :]
                variogram[k] += np.sum(diff_v ** 2) * n_samples
                counts[k] += diff_v.size

        variogram = variogram / (2 * counts + 1e-10)
        return lag_distances, variogram

    @staticmethod
    def connectivity_function(data, threshold, lag_distances=None):
        """Calculate connectivity function."""
        if len(data.shape) == 4:
            data = data[..., 0]

        n_samples, height, width = data.shape[:3]
        binary_data = (data > threshold).astype(float)

        if lag_distances is None:
            max_lag = min(height, width) // 2
            lag_distances = np.arange(1, max_lag + 1)

        connectivity = np.zeros(len(lag_distances))

        for k, lag in enumerate(lag_distances):
            connected_pairs = 0
            total_pairs = 0

            for sample in range(n_samples):
                for i in range(height):
                    for j in range(width):
                        if binary_data[sample, i, j] == 1:
                            # Horizontal direction
                            if j + lag < width and binary_data[sample, i, j + lag] == 1:
                                connected_pairs += 1
                            total_pairs += 1

                            # Vertical direction
                            if i + lag < height and binary_data[sample, i + lag, j] == 1:
                                connected_pairs += 1
                            total_pairs += 1

            if total_pairs > 0:
                connectivity[k] = connected_pairs / total_pairs

        return lag_distances, connectivity

    @staticmethod
    def calculate_pca_features(data, n_components=50):
        """Calculate PCA features efficiently in memory."""
        n_samples, height, width, channels = data.shape
        data_flat = data.reshape(n_samples, -1)

        # Incremental PCA for memory efficiency
        pca = PCA(n_components=min(n_components, min(data_flat.shape)))
        pca_features = pca.fit_transform(data_flat)

        return pca_features, pca.explained_variance_ratio_

    @staticmethod
    def calculate_mds_features(data, n_components=2, subsample=1000):
        """Calculate MDS with subsampling for memory efficiency."""
        if len(data) > subsample:
            idx = np.random.choice(len(data), subsample, replace=False)
            data_subsample = data[idx]
        else:
            data_subsample = data

        n_samples = len(data_subsample)
        data_flat = data_subsample.reshape(n_samples, -1)

        # Use PCA approximation first to reduce dimensionality
        pca = PCA(n_components=min(50, data_flat.shape[1]))
        data_pca = pca.fit_transform(data_flat)

        # MDS on PCA representation
        mds = MDS(n_components=min(n_components, data_pca.shape[1]),
                  random_state=42, n_jobs=-1)
        mds_features = mds.fit_transform(data_pca)

        return mds_features

    @staticmethod
    def calculate_histogram_stats(data, bins=100):
        """Calculate histogram statistics."""
        if len(data.shape) == 4:
            data = data[..., 0].flatten()
        else:
            data = data.flatten()

        hist, bin_edges = np.histogram(data, bins=bins, density=True)
        mean = np.mean(data)
        std = np.std(data)
        skew = np.mean(((data - mean) / std) ** 3) if std > 0 else 0
        kurtosis = np.mean(((data - mean) / std) ** 4) if std > 0 else 0

        return {
            'histogram': hist,
            'bin_edges': bin_edges,
            'mean': mean,
            'std': std,
            'skewness': skew,
            'kurtosis': kurtosis
        }

    @staticmethod
    def compute_all_metrics(real_data, fake_data, threshold=0.5, max_lag=25):
        """Calculate all static metrics at once."""
        metrics = {}

        # 1. Variograms
        print("Calculating variograms...")
        lags, variogram_real = StaticMetrics.variogram_2d_optimized(real_data[:100], max_lag=max_lag)
        _, variogram_fake = StaticMetrics.variogram_2d_optimized(fake_data[:100], max_lag=max_lag)

        metrics['variogram_lags'] = lags
        metrics['variogram_real'] = variogram_real
        metrics['variogram_fake'] = variogram_fake
        metrics['variogram_mse'] = np.mean((variogram_real - variogram_fake) ** 2)

        # 2. Connectivity functions
        print("Calculating connectivity functions...")
        _, connectivity_real = StaticMetrics.connectivity_function(
            real_data[:100], threshold, lag_distances=lags
        )
        _, connectivity_fake = StaticMetrics.connectivity_function(
            fake_data[:100], threshold, lag_distances=lags
        )

        metrics['connectivity_real'] = connectivity_real
        metrics['connectivity_fake'] = connectivity_fake
        metrics['connectivity_mse'] = np.mean((connectivity_real - connectivity_fake) ** 2)

        # 3. PCA
        print("Calculating PCA...")
        pca_real, var_ratio_real = StaticMetrics.calculate_pca_features(real_data[:500])
        pca_fake, var_ratio_fake = StaticMetrics.calculate_pca_features(fake_data[:500])


        if pca_real.shape[0] == pca_fake.shape[0]:
            n_components = min(2, pca_real.shape[1], pca_fake.shape[1])
            pca_correlations = []

            for i in range(n_components):
                corr = np.corrcoef(pca_real[:, i], pca_fake[:, i])[0, 1]
                pca_correlations.append(corr)


            metrics['pca_correlation'] = np.mean(pca_correlations)
        else:

            metrics['pca_correlation'] = 0.0

        metrics['pca_real'] = pca_real[:, :2]
        metrics['pca_fake'] = pca_fake[:, :2]
        metrics['pca_var_ratio_real'] = var_ratio_real
        metrics['pca_var_ratio_fake'] = var_ratio_fake

        # 4. MDS
        print("Calculating MDS...")
        mds_real = StaticMetrics.calculate_mds_features(real_data[:500])
        mds_fake = StaticMetrics.calculate_mds_features(fake_data[:500])


        from sklearn.metrics.pairwise import rbf_kernel

        n_samples = min(len(mds_real), len(mds_fake), 100)
        mds_real_small = mds_real[:n_samples]
        mds_fake_small = mds_fake[:n_samples]

        if len(mds_real_small) > 0 and len(mds_fake_small) > 0:
            X = np.vstack([mds_real_small, mds_fake_small])
            pairwise_dists = pdist(X)
            gamma = 1.0 / (2.0 * np.median(pairwise_dists) ** 2) if len(pairwise_dists) > 0 else 1.0

            K_XX = rbf_kernel(mds_real_small, mds_real_small, gamma=gamma)
            K_YY = rbf_kernel(mds_fake_small, mds_fake_small, gamma=gamma)
            K_XY = rbf_kernel(mds_real_small, mds_fake_small, gamma=gamma)

            # MMD^2
            mmd_squared = np.mean(K_XX) + np.mean(K_YY) - 2 * np.mean(K_XY)
            metrics['mds_mmd'] = np.sqrt(max(mmd_squared, 0))
        else:
            metrics['mds_mmd'] = 0.0

        metrics['mds_real'] = mds_real
        metrics['mds_fake'] = mds_fake

        # 5. Histogram statistics
        print("Calculating histogram statistics (CORRECTED)...")


        real_flat = real_data.flatten()
        fake_flat = fake_data.flatten()


        all_data = np.concatenate([real_flat, fake_flat])
        data_min, data_max = np.min(all_data), np.max(all_data)


        hist_real, bin_edges = np.histogram(real_flat, bins=100, range=(data_min, data_max), density=False)
        hist_fake, _ = np.histogram(fake_flat, bins=100, range=(data_min, data_max), density=False)


        hist_real = hist_real.astype(float) / np.sum(hist_real)
        hist_fake = hist_fake.astype(float) / np.sum(hist_fake)


        epsilon = 1e-10
        hist_real = np.clip(hist_real, epsilon, 1)
        hist_fake = np.clip(hist_fake, epsilon, 1)


        kl_divergence = np.sum(hist_real * np.log(hist_real / hist_fake))


        mean = np.mean(real_flat)
        std = np.std(real_flat)
        skew = np.mean(((real_flat - mean) / std) ** 3) if std > 0 else 0
        kurtosis = np.mean(((real_flat - mean) / std) ** 4) if std > 0 else 0

        metrics['hist_stats_real'] = {
            'histogram': hist_real,
            'bin_edges': bin_edges,
            'mean': mean,
            'std': std,
            'skewness': skew,
            'kurtosis': kurtosis
        }


        fake_mean = np.mean(fake_flat)
        fake_std = np.std(fake_flat)
        fake_skew = np.mean(((fake_flat - fake_mean) / fake_std) ** 3) if fake_std > 0 else 0
        fake_kurtosis = np.mean(((fake_flat - fake_mean) / fake_std) ** 4) if fake_std > 0 else 0

        metrics['hist_stats_fake'] = {
            'histogram': hist_fake,
            'bin_edges': bin_edges,
            'mean': fake_mean,
            'std': fake_std,
            'skewness': fake_skew,
            'kurtosis': fake_kurtosis
        }

        metrics['hist_kl'] = kl_divergence

        return metrics



def save_figure_multiple_formats(fig, base_filename, dpi=300, formats=None):
    """
    Save figure in multiple formats (PNG and SVG only).
    """
    if formats is None:
        formats = HIGH_RES_CONFIG['save_formats']

    saved_files = []

    for fmt in formats:
        filename = f"{base_filename}.{fmt}"


        if fmt == 'png':
            fig.savefig(filename, dpi=dpi, bbox_inches='tight',
                        facecolor='white', edgecolor='none')
        elif fmt == 'svg':
            fig.savefig(filename, format='svg', bbox_inches='tight',
                        facecolor='white', edgecolor='none')
        else:
            continue

        saved_files.append(filename)
        print(f"  Saved: {filename}")

    return saved_files



def get_feature_extractors():
    # InceptionV3 for FID
    iv3 = InceptionV3(include_top=False, pooling='avg', input_shape=(75, 75, 3))
    f_extraction_iv3 = Model(inputs=iv3.input, outputs=iv3.layers[-1].output)

    # Reservoir Classifier for FRD
    RC_full = load_model('Reservoir_classifier.h5')
    f_extraction_rc = Model(inputs=RC_full.input,
                            outputs=layers.GlobalAveragePooling2D()(RC_full.layers[-5].output))

    return f_extraction_iv3, f_extraction_rc


f_extraction_iv3, f_extraction_rc = get_feature_extractors()


def build_encoder(input_shape, latent_dim):
    inputs = keras.Input(shape=input_shape)

    # Downsampling blocks
    x = layers.Conv2D(58, 5, strides=2, padding="same")(inputs)  # 64
    x = LeakyReLU(alpha=alpha)(x)
    x = BatchNormalization()(x)

    x = layers.Conv2D(116, 5, strides=2, padding="same")(x)  # 128
    x = LeakyReLU(alpha=alpha)(x)
    x = BatchNormalization()(x)

    x = layers.Conv2D(230, 5, strides=2, padding="same")(x)  # 256
    x = LeakyReLU(alpha=alpha)(x)
    x = BatchNormalization()(x)

    x = layers.Flatten()(x)
    x = layers.Dense(922)(x)  # 1024
    x = LeakyReLU(alpha=alpha)(x)
    x = layers.Dropout(0.3)(x)

    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)

    def sampling(args):
        z_mean, z_log_var = args
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

    z = layers.Lambda(sampling, name="z")([z_mean, z_log_var])
    return keras.Model(inputs, [z_mean, z_log_var, z], name="encoder")


encoder = build_encoder((ni, nj, nz), latent_dim)


def build_decoder(latent_dim):
    latent_inputs = keras.Input(shape=(latent_dim,))

    x = layers.Dense(6 * 6 * 230)(latent_inputs)  # 256
    x = LeakyReLU(alpha=alpha)(x)
    x = layers.Reshape((6, 6, 230))(x)  # 256

    # Upsampling blocks
    x = layers.Conv2DTranspose(230, 5, strides=2, padding="same")(x)  # 256
    x = LeakyReLU(alpha=alpha)(x)
    x = BatchNormalization()(x)

    x = layers.Conv2DTranspose(116, 5, strides=2, padding="same")(x)  # 128
    x = LeakyReLU(alpha=alpha)(x)
    x = BatchNormalization()(x)

    x = layers.Conv2DTranspose(58, 5, strides=2, padding="same")(x)  # 64
    x = LeakyReLU(alpha=alpha)(x)
    x = BatchNormalization()(x)

    outputs = layers.Conv2DTranspose(nz, 5, activation="tanh", padding="same")(x)
    return keras.Model(latent_inputs, outputs, name="decoder")


decoder = build_decoder(latent_dim)


class SpectralNormalization(layers.Wrapper):
    def __init__(self, layer, iteration=1, eps=1e-12, **kwargs):
        super(SpectralNormalization, self).__init__(layer, **kwargs)
        self.iteration = iteration
        self.eps = eps

    def build(self, input_shape):
        self.layer.build(input_shape)
        self.w = self.layer.kernel
        self.w_shape = self.w.shape.as_list()
        self.u = self.add_weight(
            shape=(1, self.w_shape[-1]),
            initializer='random_normal',
            trainable=False,
            name='sn_u',
            dtype=tf.float32)

    def call(self, inputs):
        w_reshaped = tf.reshape(self.w, [-1, self.w_shape[-1]])
        u_hat = self.u
        v_hat = None

        for _ in range(self.iteration):
            v_hat = tf.math.l2_normalize(tf.matmul(u_hat, tf.transpose(w_reshaped)))
            u_hat = tf.math.l2_normalize(tf.matmul(v_hat, w_reshaped))

        sigma = tf.matmul(tf.matmul(v_hat, w_reshaped), tf.transpose(u_hat))
        w_bar = w_reshaped / sigma

        with tf.control_dependencies([self.u.assign(u_hat)]):
            w_bar = tf.reshape(w_bar, self.w_shape)

        self.layer.kernel = w_bar
        return self.layer(inputs)


def build_discriminator(input_shape):
    inputs = keras.Input(shape=input_shape)

    # Add Gaussian noise to prevent discriminator from becoming too confident
    x = layers.GaussianNoise(0.1)(inputs)

    # Block 1
    x = SpectralNormalization(layers.Conv2D(58, 5, strides=2, padding="same"))(x)  # 64
    x = LeakyReLU(alpha=alpha)(x)
    x = layers.Dropout(0.3)(x)

    # Block 2
    x = SpectralNormalization(layers.Conv2D(116, 5, strides=2, padding="same"))(x)  # 128
    x = LeakyReLU(alpha=alpha)(x)
    x = layers.Dropout(0.3)(x)

    # Block 3
    x = SpectralNormalization(layers.Conv2D(230, 5, strides=2, padding="same"))(x)  # 256
    x = LeakyReLU(alpha=alpha)(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Flatten()(x)
    x = SpectralNormalization(layers.Dense(1))(x)

    return keras.Model(inputs, x, name="discriminator")


discriminator = build_discriminator((ni, nj, nz))


def lr_scheduler(epoch):
    decay_rate = 0.95
    decay_step = 50
    if epoch > 0 and epoch % decay_step == 0:
        return initial_lr * (decay_rate ** (epoch // decay_step))
    return initial_lr


def perceptual_loss(real_images, fake_images):
    # Resize and repeat channels for InceptionV3
    real_images_resized = tf.image.resize(real_images, [75, 75])
    fake_images_resized = tf.image.resize(fake_images, [75, 75])

    # InceptionV3 expects 3 channels
    if real_images.shape[-1] == 1:
        real_images_resized = tf.repeat(real_images_resized, 3, axis=-1)
        fake_images_resized = tf.repeat(fake_images_resized, 3, axis=-1)

    # Get features
    real_features_iv3 = f_extraction_iv3(real_images_resized)
    fake_features_iv3 = f_extraction_iv3(fake_images_resized)

    # Reservoir classifier features
    real_features_rc = f_extraction_rc(real_images)
    fake_features_rc = f_extraction_rc(fake_images)

    # Calculate MSE between features
    loss_iv3 = tf.reduce_mean(tf.square(real_features_iv3 - fake_features_iv3))
    loss_rc = tf.reduce_mean(tf.square(real_features_rc - fake_features_rc))

    return loss_iv3 + loss_rc


# ==============================================
# VAE-GAN MODEL
# ==============================================

class VAEGAN(keras.Model):
    def __init__(self, encoder, decoder, discriminator, **kwargs):
        super(VAEGAN, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.discriminator = discriminator

        # Trackers
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.recon_loss_tracker = keras.metrics.Mean(name="recon_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")
        self.gen_loss_tracker = keras.metrics.Mean(name="gen_loss")
        self.disc_loss_tracker = keras.metrics.Mean(name="disc_loss")
        self.perceptual_loss_tracker = keras.metrics.Mean(name="perceptual_loss")

        # Learning rate
        self.lr_schedule = keras.optimizers.schedules.ExponentialDecay(
            initial_lr, decay_steps=1000, decay_rate=0.95)
        self.gen_optimizer = keras.optimizers.Adam(learning_rate=self.lr_schedule, beta_1=0.5,
                                                   clipnorm=1.0)  # Gradient clipping
        self.disc_optimizer = keras.optimizers.Adam(learning_rate=self.lr_schedule, beta_1=0.5,
                                                    clipnorm=1.0)  # Gradient clipping

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.recon_loss_tracker,
            self.kl_loss_tracker,
            self.gen_loss_tracker,
            self.disc_loss_tracker,
            self.perceptual_loss_tracker
        ]

    def compile(self, **kwargs):
        super(VAEGAN, self).compile(**kwargs)
        self.discriminator.compile(optimizer=self.disc_optimizer,
                                   loss='hinge',
                                   metrics=['accuracy'])

    def call(self, inputs):
        z_mean, z_log_var, z = self.encoder(inputs)
        reconstructed = self.decoder(z)
        return reconstructed

    def train_step(self, data):
        if isinstance(data, tuple):
            data = data[0]

        real_images = data
        batch_size = tf.shape(real_images)[0]

        # Train Discriminator
        with tf.GradientTape() as disc_tape:
            z_mean, z_log_var, z = self.encoder(real_images, training=True)
            fake_images = self.decoder(z, training=True)

            # Use hinge loss for discriminator
            real_output = self.discriminator(real_images, training=True)
            fake_output = self.discriminator(fake_images, training=True)

            d_loss_real = tf.reduce_mean(tf.nn.relu(1.0 - real_output))
            d_loss_fake = tf.reduce_mean(tf.nn.relu(1.0 + fake_output))
            d_loss = 0.5 * (d_loss_real + d_loss_fake)

        d_gradients = disc_tape.gradient(d_loss, self.discriminator.trainable_variables)
        self.disc_optimizer.apply_gradients(zip(d_gradients, self.discriminator.trainable_variables))

        # Train Generator (Encoder + Decoder)
        with tf.GradientTape() as gen_tape:
            z_mean, z_log_var, z = self.encoder(real_images, training=True)
            fake_images = self.decoder(z, training=True)

            # Reconstruction loss (L1 + L2)
            l2_loss = tf.reduce_mean(tf.square(real_images - fake_images))
            l1_loss = tf.reduce_mean(tf.abs(real_images - fake_images))
            recon_loss = l2_loss + l1_loss

            # KL divergence
            kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))

            # Perceptual loss
            p_loss = perceptual_loss(real_images, fake_images)

            # GAN loss
            fake_output = self.discriminator(fake_images, training=True)
            g_loss = -tf.reduce_mean(fake_output)

            # Total loss
            total_loss = recon_loss + beta * kl_loss + gamma * p_loss + g_loss

        trainable_vars = self.encoder.trainable_variables + self.decoder.trainable_variables
        g_gradients = gen_tape.gradient(total_loss, trainable_vars)
        self.gen_optimizer.apply_gradients(zip(g_gradients, trainable_vars))

        # Update metrics
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        self.gen_loss_tracker.update_state(g_loss)
        self.disc_loss_tracker.update_state(d_loss)
        self.perceptual_loss_tracker.update_state(p_loss)

        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        if isinstance(data, tuple):
            data = data[0]

        real_images = data
        batch_size = tf.shape(real_images)[0]

        # Forward pass
        z_mean, z_log_var, z = self.encoder(real_images, training=False)
        fake_images = self.decoder(z, training=False)

        # Reconstruction loss
        l2_loss = tf.reduce_mean(tf.square(real_images - fake_images))
        l1_loss = tf.reduce_mean(tf.abs(real_images - fake_images))
        recon_loss = l2_loss + l1_loss

        # KL divergence
        kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))

        # Perceptual loss
        p_loss = perceptual_loss(real_images, fake_images)

        # GAN loss
        fake_output = self.discriminator(fake_images, training=False)
        g_loss = -tf.reduce_mean(fake_output)

        # Total loss
        total_loss = recon_loss + beta * kl_loss + gamma * p_loss + g_loss

        # Discriminator metrics
        real_output = self.discriminator(real_images, training=False)
        fake_output = self.discriminator(fake_images, training=False)
        d_loss_real = tf.reduce_mean(tf.nn.relu(1.0 - real_output))
        d_loss_fake = tf.reduce_mean(tf.nn.relu(1.0 + fake_output))
        d_loss = 0.5 * (d_loss_real + d_loss_fake)

        # Update metrics
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        self.gen_loss_tracker.update_state(g_loss)
        self.disc_loss_tracker.update_state(d_loss)
        self.perceptual_loss_tracker.update_state(p_loss)

        return {m.name: m.result() for m in self.metrics}



def plot_histograms_and_densities(original, reconstructed, latent, epoch=None, save_interval=10):
    """Plot histograms and densities comparing original vs reconstructed with HIGH RESOLUTION."""
    figsize = (20 * HIGH_RES_CONFIG['figsize_multiplier'],
               12 * HIGH_RES_CONFIG['figsize_multiplier'])

    fig = plt.figure(figsize=figsize, dpi=HIGH_RES_CONFIG['dpi'])

    plt.rcParams.update({
        'font.size': HIGH_RES_CONFIG['font_size'],
        'axes.titlesize': HIGH_RES_CONFIG['title_font_size'],
        'axes.labelsize': HIGH_RES_CONFIG['font_size'],
        'xtick.labelsize': HIGH_RES_CONFIG['font_size'] - 2,
        'ytick.labelsize': HIGH_RES_CONFIG['font_size'] - 2,
        'legend.fontsize': HIGH_RES_CONFIG['font_size'] - 1,
        'figure.titlesize': HIGH_RES_CONFIG['title_font_size'] + 2
    })

    # Flatten data for analysis
    original_flat = original.flatten()
    reconstructed_flat = reconstructed.flatten()
    latent_flat = latent.flatten()

    # 1. Original vs reconstructed sample
    plt.subplot(2, 3, 1)
    plt.imshow(original[0].squeeze(), cmap='viridis', interpolation='nearest')
    plt.title('Original Sample', fontsize=HIGH_RES_CONFIG['title_font_size'], fontweight='bold')
    plt.axis('off')
    plt.colorbar(fraction=0.046, pad=0.04)

    plt.subplot(2, 3, 2)
    plt.imshow(reconstructed[0].squeeze(), cmap='viridis', interpolation='nearest')
    plt.title('Reconstructed Sample', fontsize=HIGH_RES_CONFIG['title_font_size'], fontweight='bold')
    plt.axis('off')
    plt.colorbar(fraction=0.046, pad=0.04)

    # 2. Pixel value histogram
    plt.subplot(2, 3, 3)
    sns.histplot(original_flat, color='blue', label='Original',
                 kde=True, stat='density', alpha=0.5, bins=HIGH_RES_CONFIG['hist_bins'])
    sns.histplot(reconstructed_flat, color='red', label='Reconstructed',
                 kde=True, stat='density', alpha=0.5, bins=HIGH_RES_CONFIG['hist_bins'])
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xlabel('Pixel Value', fontweight='bold')
    plt.ylabel('Density', fontweight='bold')
    plt.title('Pixel Value Distribution', fontweight='bold')

    # 3. Comparative density curve
    plt.subplot(2, 3, 4)
    sns.kdeplot(original_flat, color='blue', label='Original',
                linewidth=HIGH_RES_CONFIG['line_width'])
    sns.kdeplot(reconstructed_flat, color='red', label='Reconstructed',
                linewidth=HIGH_RES_CONFIG['line_width'])
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xlabel('Pixel Value', fontweight='bold')
    plt.ylabel('Density', fontweight='bold')
    plt.title('Density Comparison', fontweight='bold')

    # 4. Latent space histogram
    plt.subplot(2, 3, 5)
    sns.histplot(latent_flat, color='green', label='Latent Space',
                 kde=True, stat='density', bins=HIGH_RES_CONFIG['hist_bins'])
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xlabel('Latent Variable Value', fontweight='bold')
    plt.ylabel('Density', fontweight='bold')
    plt.title('Latent Space Distribution', fontweight='bold')
    plt.legend()

    # 5. Density comparison
    plt.subplot(2, 3, 6)
    sns.kdeplot(original_flat, color='blue', label='Original',
                linewidth=HIGH_RES_CONFIG['line_width'])
    sns.kdeplot(latent_flat, color='green', label='Latent Space',
                linewidth=HIGH_RES_CONFIG['line_width'])
    plt.title('Comparison of Densities', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xlabel('Value', fontweight='bold')
    plt.ylabel('Density', fontweight='bold')

    plt.suptitle('VAE-GAN Analysis: Original vs Reconstructed Distributions',
                 fontsize=HIGH_RES_CONFIG['title_font_size'] + 4, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust layout for suptitle


    should_save = False
    if epoch is not None:
        if (epoch % save_interval == 0) or (epoch == epochs):
            should_save = True
            base_filename = f"training_outputs/vae_gan_distributions_epoch_{epoch:03d}"
    else:

        should_save = True
        base_filename = f"training_outputs/vae_gan_final_distributions"

    if should_save:
        saved_files = save_figure_multiple_formats(fig, base_filename, HIGH_RES_CONFIG['dpi'])
        print(f"Saved distribution plots for epoch {epoch}")
    else:
        saved_files = []
        plt.pause(0.01)

    plt.close(fig)

    return saved_files


def analyze_latent_space(encoder, data, num_samples=1000):
    """Analyze the latent space generated by the encoder."""
    _, _, z = encoder.predict(data[:num_samples], verbose=0)
    z_flat = z.flatten()
    return z_flat


# ==============================================
# CALLBACKS
# ==============================================

class DistributionPlotCallback(tf.keras.callbacks.Callback):
    def __init__(self, model, test_data, plot_interval=10, save_interval=10):
        super().__init__()
        self.model = model
        self.test_data = test_data
        self.plot_interval = plot_interval
        self.save_interval = save_interval

    def on_epoch_end(self, epoch, logs=None):

        show_plot = True
        save_plot = ((epoch + 1) % self.save_interval == 0) or ((epoch + 1) == epochs)

        if show_plot:
            # Select some test samples
            sample_idx = np.random.randint(0, len(self.test_data), 1)
            test_samples = self.test_data[sample_idx]

            # Get reconstructions
            _, _, z = self.model.encoder.predict(test_samples, verbose=0)
            reconstructions = self.model.decoder.predict(z, verbose=0)

            # Analyze latent space
            latent_samples = analyze_latent_space(self.model.encoder, self.test_data)

            # Plot distributions
            saved_files = plot_histograms_and_densities(
                test_samples, reconstructions, latent_samples,
                epoch + 1, save_interval=self.save_interval
            )

            if save_plot:
                print(f"Saved distribution plots at epoch {epoch + 1}: {len(saved_files)} files")
            else:
                print(f"Displayed distribution plots at epoch {epoch + 1} (not saved)")


class LivePlotCallback(keras.callbacks.Callback):
    def __init__(self, model, data, num_images=5, save_interval=10):
        super().__init__()
        self.model = model
        self.data = data
        self.num_images = num_images
        self.save_interval = save_interval


        self.fig_width = num_images * 3.5 * HIGH_RES_CONFIG['figsize_multiplier']
        self.fig_height = 3.5 * HIGH_RES_CONFIG['figsize_multiplier']

        self.fig, self.ax = plt.subplots(1, num_images * 2,
                                         figsize=(self.fig_width, self.fig_height),
                                         dpi=HIGH_RES_CONFIG['dpi'])


        plt.rcParams.update({
            'font.size': HIGH_RES_CONFIG['font_size'] - 2,
            'axes.titlesize': HIGH_RES_CONFIG['font_size'] - 1
        })

        plt.ion()  # Enable interactive mode

    def on_epoch_end(self, epoch, logs=None):
        indices = np.random.randint(0, self.data.shape[0], self.num_images)
        original_imgs = self.data[indices]
        reconstructed_imgs = self.model.predict(original_imgs)

        for i in range(self.num_images):
            self.ax[i * 2].imshow(original_imgs[i].squeeze(), cmap='viridis', interpolation='nearest')
            self.ax[i * 2].set_title("Original", fontweight='bold')
            self.ax[i * 2].axis('off')

            self.ax[i * 2 + 1].imshow(reconstructed_imgs[i].squeeze(), cmap='viridis', interpolation='nearest')
            self.ax[i * 2 + 1].set_title(f"Reconstructed", fontweight='bold')
            self.ax[i * 2 + 1].axis('off')

        self.fig.suptitle(f'VAE-GAN - Epoch {epoch + 1}: Original vs Reconstructed Samples',
                          fontsize=HIGH_RES_CONFIG['font_size'] + 2, fontweight='bold')


        if ((epoch + 1) % self.save_interval == 0) or ((epoch + 1) == epochs):
            base_filename = f"training_outputs/vae_gan_epoch_{epoch + 1:03d}"
            saved_files = save_figure_multiple_formats(self.fig, base_filename, HIGH_RES_CONFIG['dpi'])
            print(f"Saved epoch {epoch + 1} plot: {len(saved_files)} files")
        else:
            print(f"Displayed epoch {epoch + 1} plot (not saved)")

        plt.pause(0.01)  # Update without blocking
        self.fig.canvas.draw()


class EnhancedMetricCallback(tf.keras.callbacks.Callback):
    def __init__(self, vae_model, x_test, metric_interval=metric_interval, save_interval=10,
                 log_file='vae_gan_training_metrics.txt'):
        super().__init__()
        self.vae_model = vae_model
        self.x_test = x_test
        self.metric_interval = metric_interval  # Agora 10 épocas
        self.save_interval = save_interval
        self.log_file = log_file

        # Traditional metrics
        self.metrics = {
            'FID_10k': [], 'FRD_10k': [], 'KID_10k': [], 'KRD_10k': [],
            'FID_500': [], 'FRD_500': [], 'KID_500': [], 'KRD_500': []
        }

        self.static_metrics = {
            'Variogram_MSE': [], 'Connectivity_MSE': [], 'Histogram_KL': [],
            'PCA_Correlation': [], 'MDS_MMD': []
        }

        # Create log file and write header
        with open(self.log_file, 'w') as f:
            f.write("Epoch\tTotal_Loss\tRecon_Loss\tKL_Loss\tGen_Loss\tDisc_Loss\tPerceptual_Loss\t"
                    "FID_500\tFRD_500\tKID_500\tKRD_500\t"
                    "Variogram_MSE\tConnectivity_MSE\tHistogram_KL\tPCA_Correlation\tMDS_MMD\n")

    def on_epoch_end(self, epoch, logs=None):

        if (epoch + 1) % self.metric_interval == 0:
            print(f'\n{"=" * 60}')
            print(f'VAE-GAN: Computing metrics at epoch {epoch + 1}')
            print(f'{"=" * 60}')

            # Check memory usage
            MemoryOptimizer.check_memory(threshold_mb=8000)

            # Generate synthetic data
            size = min(1000, self.x_test.shape[0])
            X_pred = self.vae_model.decoder.predict(
                np.random.normal(0, 1, (size, latent_dim)),
                verbose=1,
                batch_size=32
            )

            # Compute static geostatistical metrics
            static_results = self.compute_static_metrics_corrected(self.x_test[:size], X_pred[:size])

            # Store training losses from logs
            training_metrics = {
                'total_loss': logs.get('total_loss', 0),
                'recon_loss': logs.get('recon_loss', 0),
                'kl_loss': logs.get('kl_loss', 0),
                'gen_loss': logs.get('gen_loss', 0),
                'disc_loss': logs.get('disc_loss', 0),
                'perceptual_loss': logs.get('perceptual_loss', 0)
            }

            # Compute traditional metrics
            try:
                from metrics import frechet_distance, kernel_distance

                # Prepare data for traditional metrics
                real_resized = tf.image.resize(np.repeat(self.x_test[:size], 3, axis=3), [75, 75])
                fake_resized = tf.image.resize(np.repeat(X_pred, 3, axis=3), [75, 75])

                # Extract features
                act_train_iv3 = f_extraction_iv3.predict(real_resized, verbose=0)
                act_gen_iv3 = f_extraction_iv3.predict(fake_resized, verbose=0)

                act_train_rc = f_extraction_rc.predict(self.x_test[:size], verbose=0)
                act_gen_rc = f_extraction_rc.predict(X_pred, verbose=0)

                # Calculate metrics
                fid_500 = frechet_distance(act_train_iv3[:500], act_gen_iv3[:500])
                frd_500 = frechet_distance(act_train_rc[:500], act_gen_rc[:500])
                kid_500 = kernel_distance(act_train_iv3[:500], act_gen_iv3[:500], num_blocks=50, max_block_size=500)
                krd_500 = kernel_distance(act_train_rc[:500], act_gen_rc[:500], num_blocks=50, max_block_size=500)

                traditional_results = {
                    'FID_500': fid_500, 'FRD_500': frd_500,
                    'KID_500': kid_500, 'KRD_500': krd_500
                }
            except ImportError:
                print("Warning: metrics.py not found. Using placeholder values.")
                traditional_results = {
                    'FID_500': 0, 'FRD_500': 0,
                    'KID_500': 0, 'KRD_500': 0
                }

            # Update metrics dictionaries
            for key in ['FID_500', 'FRD_500', 'KID_500', 'KRD_500']:
                self.metrics[key].append(traditional_results[key])

            for key in self.static_metrics:
                self.static_metrics[key].append(static_results[key])

            # Save metrics to file
            self.save_metrics_to_file(epoch + 1, training_metrics, traditional_results, static_results)

            # Display results
            self.display_metrics(epoch + 1, training_metrics, traditional_results, static_results)

            # Save metrics to numpy files
            self.save_numpy_files()

            # Plot static metrics comparison
            self.plot_static_metrics(epoch + 1, static_results, save_interval=self.save_interval)

    def compute_static_metrics_corrected(self, real_data, fake_data):
        """Compute static geostatistical metrics."""
        print("Calculating static geostatistical metrics...")

        # Use subset for memory efficiency
        n_samples = min(500, len(real_data), len(fake_data))
        real_subset = real_data[:n_samples]
        fake_subset = fake_data[:n_samples]


        metrics = self.compute_all_metrics_corrected(
            real_subset, fake_subset, threshold=0.5, max_lag=25
        )

        return {
            'Variogram_MSE': metrics['variogram_mse'],
            'Connectivity_MSE': metrics['connectivity_mse'],
            'Histogram_KL': metrics['hist_kl'],
            'PCA_Correlation': metrics['pca_correlation'],
            'MDS_MMD': metrics['mds_mmd']
        }

    def compute_all_metrics_corrected(self, real_data, fake_data, threshold=0.5, max_lag=25):
        """Calculate all static metrics."""
        metrics = {}

        # 1. Variograms
        print("Calculating variograms...")
        lags, variogram_real = StaticMetrics.variogram_2d_optimized(real_data[:100], max_lag=max_lag)
        _, variogram_fake = StaticMetrics.variogram_2d_optimized(fake_data[:100], max_lag=max_lag)

        metrics['variogram_lags'] = lags
        metrics['variogram_real'] = variogram_real
        metrics['variogram_fake'] = variogram_fake
        metrics['variogram_mse'] = np.mean((variogram_real - variogram_fake) ** 2)

        # 2. Connectivity functions
        print("Calculating connectivity functions...")
        _, connectivity_real = StaticMetrics.connectivity_function(
            real_data[:100], threshold, lag_distances=lags
        )
        _, connectivity_fake = StaticMetrics.connectivity_function(
            fake_data[:100], threshold, lag_distances=lags
        )

        metrics['connectivity_real'] = connectivity_real
        metrics['connectivity_fake'] = connectivity_fake
        metrics['connectivity_mse'] = np.mean((connectivity_real - connectivity_fake) ** 2)

        # 3. PCA
        print("Calculating PCA...")
        pca_real, var_ratio_real = StaticMetrics.calculate_pca_features(real_data[:500])
        pca_fake, var_ratio_fake = StaticMetrics.calculate_pca_features(fake_data[:500])


        if pca_real.shape[0] == pca_fake.shape[0]:

            n_components = min(2, pca_real.shape[1], pca_fake.shape[1])
            pca_correlations = []

            for i in range(n_components):

                corr = np.corrcoef(pca_real[:, i], pca_fake[:, i])[0, 1]
                pca_correlations.append(corr)


            metrics['pca_correlation'] = np.mean(pca_correlations)
        else:

            metrics['pca_correlation'] = 0.0

        metrics['pca_real'] = pca_real[:, :2]
        metrics['pca_fake'] = pca_fake[:, :2]
        metrics['pca_var_ratio_real'] = var_ratio_real
        metrics['pca_var_ratio_fake'] = var_ratio_fake

        # 4. MDS
        print("Calculating MDS...")
        mds_real = StaticMetrics.calculate_mds_features(real_data[:500])
        mds_fake = StaticMetrics.calculate_mds_features(fake_data[:500])

        # Maximum Mean Discrepancy (MMD)
        from sklearn.metrics.pairwise import rbf_kernel

        n_samples = min(len(mds_real), len(mds_fake), 100)
        mds_real_small = mds_real[:n_samples]
        mds_fake_small = mds_fake[:n_samples]

        if len(mds_real_small) > 0 and len(mds_fake_small) > 0:
            X = np.vstack([mds_real_small, mds_fake_small])
            pairwise_dists = pdist(X)
            gamma = 1.0 / (2.0 * np.median(pairwise_dists) ** 2) if len(pairwise_dists) > 0 else 1.0

            # Calcular kernels
            K_XX = rbf_kernel(mds_real_small, mds_real_small, gamma=gamma)
            K_YY = rbf_kernel(mds_fake_small, mds_fake_small, gamma=gamma)
            K_XY = rbf_kernel(mds_real_small, mds_fake_small, gamma=gamma)

            # MMD^2
            mmd_squared = np.mean(K_XX) + np.mean(K_YY) - 2 * np.mean(K_XY)
            metrics['mds_mmd'] = np.sqrt(max(mmd_squared, 0))
        else:
            metrics['mds_mmd'] = 0.0

        metrics['mds_real'] = mds_real
        metrics['mds_fake'] = mds_fake

        # 5. Histogram statistics
        print("Calculating histogram statistics (CORRECTED)...")


        real_flat = real_data.flatten()
        fake_flat = fake_data.flatten()


        all_data = np.concatenate([real_flat, fake_flat])
        data_min, data_max = np.min(all_data), np.max(all_data)


        hist_real, bin_edges = np.histogram(real_flat, bins=100, range=(data_min, data_max), density=False)
        hist_fake, _ = np.histogram(fake_flat, bins=100, range=(data_min, data_max), density=False)


        hist_real = hist_real.astype(float) / np.sum(hist_real)
        hist_fake = hist_fake.astype(float) / np.sum(hist_fake)


        epsilon = 1e-10
        hist_real = np.clip(hist_real, epsilon, 1)
        hist_fake = np.clip(hist_fake, epsilon, 1)

        kl_divergence = np.sum(hist_real * np.log(hist_real / hist_fake))

        metrics['hist_kl'] = kl_divergence

        return metrics

    def plot_static_metrics(self, epoch, static_metrics, save_interval=10):
        """Plot static metrics during training."""

        should_save = ((epoch % save_interval == 0) or (epoch == epochs))


        figsize = (12 * HIGH_RES_CONFIG['figsize_multiplier'],
                   8 * HIGH_RES_CONFIG['figsize_multiplier'])

        fig, axes = plt.subplots(3, 2, figsize=figsize, dpi=HIGH_RES_CONFIG['dpi'])


        plt.rcParams.update({
            'font.size': HIGH_RES_CONFIG['font_size'] - 2,
            'axes.titlesize': HIGH_RES_CONFIG['font_size'] - 1
        })

        # Plot all static metrics as bar chart
        axes[0, 0].bar(range(len(static_metrics)), list(static_metrics.values()))
        axes[0, 0].set_xticks(range(len(static_metrics)))
        axes[0, 0].set_xticklabels(list(static_metrics.keys()), rotation=45, ha='right')
        axes[0, 0].set_ylabel('Metric Value', fontweight='bold')
        axes[0, 0].set_title(f'Static Metrics - Epoch {epoch}', fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3, linestyle='--')

        # Plot trend of each metric over epochs
        static_metrics_list = list(self.static_metrics.items())

        for i, (metric_name, values) in enumerate(static_metrics_list):
            if values:

                if i < 2:
                    row = 1
                    col = i
                elif i < 4:
                    row = 2
                    col = i - 2
                else:
                    row = 2
                    col = 1


                if row < axes.shape[0] and col < axes.shape[1]:
                    axes[row, col].plot(range(len(values)), values, marker='o',
                                        linewidth=HIGH_RES_CONFIG['line_width'])
                    axes[row, col].set_xlabel('Epoch', fontweight='bold')
                    axes[row, col].set_ylabel(metric_name, fontweight='bold')
                    axes[row, col].grid(True, alpha=0.3, linestyle='--')
                    axes[row, col].set_title(f'{metric_name} Trend', fontweight='bold')

        plt.tight_layout()

        if should_save:

            base_filename = f"training_outputs/vae_gan_static_metrics_epoch_{epoch:03d}"
            saved_files = save_figure_multiple_formats(fig, base_filename, HIGH_RES_CONFIG['dpi'])
            print(f"Saved static metrics plot at epoch {epoch}: {len(saved_files)} files")
        else:

            plt.pause(0.01)
            saved_files = []
            print(f"Displayed static metrics at epoch {epoch} (not saved)")

        plt.close(fig)
        return saved_files

    def save_metrics_to_file(self, epoch, training_metrics, traditional_metrics, static_metrics):
        """Save metrics to text file."""
        with open(self.log_file, 'a') as f:
            f.write(f"{epoch}\t"
                    f"{training_metrics['total_loss']:.6f}\t"
                    f"{training_metrics['recon_loss']:.6f}\t"
                    f"{training_metrics['kl_loss']:.6f}\t"
                    f"{training_metrics['gen_loss']:.6f}\t"
                    f"{training_metrics['disc_loss']:.6f}\t"
                    f"{training_metrics['perceptual_loss']:.6f}\t"
                    f"{traditional_metrics['FID_500']:.4f}\t"
                    f"{traditional_metrics['FRD_500']:.4f}\t"
                    f"{traditional_metrics['KID_500']:.4f}\t"
                    f"{traditional_metrics['KRD_500']:.4f}\t"
                    f"{static_metrics['Variogram_MSE']:.4f}\t"
                    f"{static_metrics['Connectivity_MSE']:.4f}\t"
                    f"{static_metrics['Histogram_KL']:.4f}\t"
                    f"{static_metrics['PCA_Correlation']:.4f}\t"
                    f"{static_metrics['MDS_MMD']:.4f}\n")

        # ALSO SAVE AS CSV FOR TABULAR FORMAT
        csv_file = self.log_file.replace('.txt', '.csv')
        if epoch == self.metric_interval:  # Create header for CSV
            df_columns = [
                'Epoch', 'Total_Loss', 'Recon_Loss', 'KL_Loss', 'Gen_Loss',
                'Disc_Loss', 'Perceptual_Loss', 'FID_500', 'FRD_500',
                'KID_500', 'KRD_500', 'Variogram_MSE', 'Connectivity_MSE',
                'Histogram_KL', 'PCA_Correlation', 'MDS_MMD'
            ]
            pd.DataFrame(columns=df_columns).to_csv(csv_file, index=False)

        # Add current epoch metrics to CSV
        metrics_row = {
            'Epoch': epoch,
            'Total_Loss': training_metrics['total_loss'],
            'Recon_Loss': training_metrics['recon_loss'],
            'KL_Loss': training_metrics['kl_loss'],
            'Gen_Loss': training_metrics['gen_loss'],
            'Disc_Loss': training_metrics['disc_loss'],
            'Perceptual_Loss': training_metrics['perceptual_loss'],
            'FID_500': traditional_metrics['FID_500'],
            'FRD_500': traditional_metrics['FRD_500'],
            'KID_500': traditional_metrics['KID_500'],
            'KRD_500': traditional_metrics['KRD_500'],
            'Variogram_MSE': static_metrics['Variogram_MSE'],
            'Connectivity_MSE': static_metrics['Connectivity_MSE'],
            'Histogram_KL': static_metrics['Histogram_KL'],
            'PCA_Correlation': static_metrics['PCA_Correlation'],
            'MDS_MMD': static_metrics['MDS_MMD']
        }

        df = pd.DataFrame([metrics_row])
        df.to_csv(csv_file, mode='a', header=False, index=False)
        print(f"Metrics saved to CSV: {csv_file}")

    def display_metrics(self, epoch, training_metrics, traditional_metrics, static_metrics):
        """Display metrics in console."""
        output = (
            f"\nVAE-GAN - Epoch {epoch} Metrics:\n"
            f"{'=' * 40}\n"
            f"Training Losses:\n"
            f"  Total Loss: {training_metrics['total_loss']:.4f}\n"
            f"  Recon Loss: {training_metrics['recon_loss']:.4f}\n"
            f"  KL Loss: {training_metrics['kl_loss']:.4f}\n"
            f"  Gen Loss: {training_metrics['gen_loss']:.4f}\n"
            f"  Disc Loss: {training_metrics['disc_loss']:.4f}\n"
            f"  Perceptual Loss: {training_metrics['perceptual_loss']:.4f}\n\n"
            f"Traditional Metrics:\n"
            f"  FID(500): {traditional_metrics['FID_500']:.2f}\n"
            f"  FRD(500): {traditional_metrics['FRD_500']:.2f}\n"
            f"  KID(500): {traditional_metrics['KID_500']:.4f}\n"
            f"  KRD(500): {traditional_metrics['KRD_500']:.4f}\n\n"
            f"Static Geostatistical Metrics (CORRECTED):\n"
            f"  Variogram MSE: {static_metrics['Variogram_MSE']:.4f}\n"
            f"  Connectivity MSE: {static_metrics['Connectivity_MSE']:.4f}\n"
            f"  Histogram KL: {static_metrics['Histogram_KL']:.4f}\n"
            f"  PCA Correlation: {static_metrics['PCA_Correlation']:.4f}\n"
            f"  MDS MMD: {static_metrics['MDS_MMD']:.4f}\n"
            f"{'=' * 40}"
        )
        print(output)

    def save_numpy_files(self):
        """Save metrics to numpy files."""
        # Ensure directory exists
        os.makedirs('training_outputs', exist_ok=True)

        # Save traditional metrics
        for key, values in self.metrics.items():
            if values:  # Only save if there are values
                np.save(f'training_outputs/vae_gan_{key}.npy', values)

        # Save static metrics
        for key, values in self.static_metrics.items():
            if values:  # Only save if there are values
                np.save(f'training_outputs/vae_gan_{key}.npy', values)

        # Save comprehensive CSV with all metrics
        self.save_comprehensive_csv()

    def save_comprehensive_csv(self):
        """Save all metrics in a comprehensive CSV file."""
        # Combine all metrics into one DataFrame
        all_metrics = {}

        # Add traditional metrics
        for key, values in self.metrics.items():
            if values:
                all_metrics[key] = values

        # Add static metrics
        for key, values in self.static_metrics.items():
            if values:
                all_metrics[key] = values

        # Create DataFrame
        df = pd.DataFrame(all_metrics)

        # Add epoch numbers as index
        if not df.empty:
            df.index = [(i + 1) * self.metric_interval for i in range(len(df))]
            df.index.name = 'Epoch'

            # Save to CSV
            csv_path = 'training_outputs/vae_gan_all_metrics.csv'
            df.to_csv(csv_path)
            print(f"Comprehensive metrics saved to CSV: {csv_path}")


# ==============================================
# LOSS HISTORY CALLBACK
# ==============================================

class LossHistoryCallback(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.total_losses = []
        self.recon_losses = []
        self.kl_losses = []
        self.gen_losses = []
        self.disc_losses = []
        self.perceptual_losses = []
        self.val_total_losses = []
        self.val_recon_losses = []
        self.val_kl_losses = []
        self.val_gen_losses = []
        self.val_disc_losses = []
        self.val_perceptual_losses = []

    def on_epoch_end(self, epoch, logs=None):
        self.total_losses.append(logs.get('total_loss', 0))
        self.recon_losses.append(logs.get('recon_loss', 0))
        self.kl_losses.append(logs.get('kl_loss', 0))
        self.gen_losses.append(logs.get('gen_loss', 0))
        self.disc_losses.append(logs.get('disc_loss', 0))
        self.perceptual_losses.append(logs.get('perceptual_loss', 0))
        self.val_total_losses.append(logs.get('val_total_loss', 0))
        self.val_recon_losses.append(logs.get('val_recon_loss', 0))
        self.val_kl_losses.append(logs.get('val_kl_loss', 0))
        self.val_gen_losses.append(logs.get('val_gen_loss', 0))
        self.val_disc_losses.append(logs.get('val_disc_loss', 0))
        self.val_perceptual_losses.append(logs.get('val_perceptual_loss', 0))




def plot_losses(loss_history, save_prefix="vae_gan", save_interval=10, total_epochs=epochs):
    figsize = (16 * HIGH_RES_CONFIG['figsize_multiplier'],
               10 * HIGH_RES_CONFIG['figsize_multiplier'])

    fig = plt.figure(figsize=figsize, dpi=HIGH_RES_CONFIG['dpi'])

    plt.rcParams.update({
        'font.size': HIGH_RES_CONFIG['font_size'],
        'axes.titlesize': HIGH_RES_CONFIG['title_font_size'],
        'axes.labelsize': HIGH_RES_CONFIG['font_size'],
        'xtick.labelsize': HIGH_RES_CONFIG['font_size'] - 2,
        'ytick.labelsize': HIGH_RES_CONFIG['font_size'] - 2,
        'legend.fontsize': HIGH_RES_CONFIG['font_size'] - 1
    })

    epochs_range = range(1, len(loss_history.total_losses) + 1)

    # Plot all losses
    plt.subplot(2, 3, 1)
    plt.plot(epochs_range, loss_history.total_losses, label='Training Total Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.plot(epochs_range, loss_history.val_total_losses, label='Validation Total Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.xlabel('Epochs', fontweight='bold')
    plt.ylabel('Loss', fontweight='bold')
    plt.title('Total Loss', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')

    plt.subplot(2, 3, 2)
    plt.plot(epochs_range, loss_history.recon_losses, label='Training Recon Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.plot(epochs_range, loss_history.val_recon_losses, label='Validation Recon Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.xlabel('Epochs', fontweight='bold')
    plt.ylabel('Loss', fontweight='bold')
    plt.title('Reconstruction Loss', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')

    plt.subplot(2, 3, 3)
    plt.plot(epochs_range, loss_history.kl_losses, label='Training KL Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.plot(epochs_range, loss_history.val_kl_losses, label='Validation KL Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.xlabel('Epochs', fontweight='bold')
    plt.ylabel('Loss', fontweight='bold')
    plt.title('KL Loss', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')

    plt.subplot(2, 3, 4)
    plt.plot(epochs_range, loss_history.gen_losses, label='Training Gen Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.plot(epochs_range, loss_history.val_gen_losses, label='Validation Gen Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.xlabel('Epochs', fontweight='bold')
    plt.ylabel('Loss', fontweight='bold')
    plt.title('Generator Loss', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')

    plt.subplot(2, 3, 5)
    plt.plot(epochs_range, loss_history.disc_losses, label='Training Disc Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.plot(epochs_range, loss_history.val_disc_losses, label='Validation Disc Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.xlabel('Epochs', fontweight='bold')
    plt.ylabel('Loss', fontweight='bold')
    plt.title('Discriminator Loss', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')

    plt.subplot(2, 3, 6)
    plt.plot(epochs_range, loss_history.perceptual_losses, label='Training Perceptual Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.plot(epochs_range, loss_history.val_perceptual_losses, label='Validation Perceptual Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.xlabel('Epochs', fontweight='bold')
    plt.ylabel('Loss', fontweight='bold')
    plt.title('Perceptual Loss', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.suptitle('VAE-GAN Training Losses', fontsize=HIGH_RES_CONFIG['title_font_size'] + 2, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])


    base_filename = f"training_outputs/{save_prefix}_all_losses"
    saved_files = save_figure_multiple_formats(fig, base_filename, HIGH_RES_CONFIG['dpi'])
    plt.close(fig)


    plot_individual_losses(loss_history, save_prefix)

    return saved_files


def plot_individual_losses(loss_history, save_prefix="vae_gan"):
    """Plot each loss type individually and save in PNG and SVG."""
    epochs_range = range(1, len(loss_history.total_losses) + 1)

    # Create individual plots for each loss type
    loss_types = [
        ('total_loss', loss_history.total_losses, loss_history.val_total_losses, 'Total Loss'),
        ('recon_loss', loss_history.recon_losses, loss_history.val_recon_losses, 'Reconstruction Loss'),
        ('kl_loss', loss_history.kl_losses, loss_history.val_kl_losses, 'KL Loss'),
        ('gen_loss', loss_history.gen_losses, loss_history.val_gen_losses, 'Generator Loss'),
        ('disc_loss', loss_history.disc_losses, loss_history.val_disc_losses, 'Discriminator Loss'),
        ('perceptual_loss', loss_history.perceptual_losses, loss_history.val_perceptual_losses, 'Perceptual Loss')
    ]

    for loss_name, train_loss, val_loss, title in loss_types:
        fig, ax = plt.subplots(figsize=(10 * HIGH_RES_CONFIG['figsize_multiplier'],
                                        6 * HIGH_RES_CONFIG['figsize_multiplier']),
                               dpi=HIGH_RES_CONFIG['dpi'])

        ax.plot(epochs_range, train_loss, label='Training', linewidth=HIGH_RES_CONFIG['line_width'])
        ax.plot(epochs_range, val_loss, label='Validation', linewidth=HIGH_RES_CONFIG['line_width'])
        ax.set_xlabel('Epochs', fontweight='bold')
        ax.set_ylabel('Loss', fontweight='bold')
        ax.set_title(f'VAE-GAN: {title}', fontsize=HIGH_RES_CONFIG['title_font_size'], fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3, linestyle='--')


        base_filename = f"training_outputs/{save_prefix}_{loss_name}"
        saved_files = save_figure_multiple_formats(fig, base_filename, HIGH_RES_CONFIG['dpi'])
        plt.close(fig)


def plot_static_metrics_comparison(real_data, vae_model, save_path_base=None):
    """Plot comprehensive static metrics comparison with HIGH RESOLUTION and save in PNG and SVG."""
    # Generate synthetic data
    n_samples = min(500, len(real_data))
    noise = np.random.normal(0, 1, (n_samples, latent_dim))
    fake_data = vae_model.decoder.predict(noise, verbose=0)

    # Calculate metrics
    from sklearn.metrics.pairwise import rbf_kernel

    metrics = {}

    # Variogram
    lags, variogram_real = StaticMetrics.variogram_2d_optimized(real_data[:100], max_lag=25)
    _, variogram_fake = StaticMetrics.variogram_2d_optimized(fake_data[:100], max_lag=25)
    metrics['variogram_mse'] = np.mean((variogram_real - variogram_fake) ** 2)

    # Connectivity
    _, connectivity_real = StaticMetrics.connectivity_function(real_data[:100], 0.5, lag_distances=lags)
    _, connectivity_fake = StaticMetrics.connectivity_function(fake_data[:100], 0.5, lag_distances=lags)
    metrics['connectivity_mse'] = np.mean((connectivity_real - connectivity_fake) ** 2)

    # Histogram KL
    real_flat = real_data.flatten()
    fake_flat = fake_data.flatten()
    all_data = np.concatenate([real_flat, fake_flat])
    data_min, data_max = np.min(all_data), np.max(all_data)

    hist_real, bin_edges = np.histogram(real_flat, bins=100, range=(data_min, data_max), density=False)
    hist_fake, _ = np.histogram(fake_flat, bins=100, range=(data_min, data_max), density=False)

    hist_real = hist_real.astype(float) / np.sum(hist_real)
    hist_fake = hist_fake.astype(float) / np.sum(hist_fake)

    epsilon = 1e-10
    hist_real = np.clip(hist_real, epsilon, 1)
    hist_fake = np.clip(hist_fake, epsilon, 1)

    metrics['hist_kl'] = np.sum(hist_real * np.log(hist_real / hist_fake))

    # PCA Correlation
    pca_real, _ = StaticMetrics.calculate_pca_features(real_data[:500])
    pca_fake, _ = StaticMetrics.calculate_pca_features(fake_data[:500])

    if pca_real.shape[0] == pca_fake.shape[0]:
        n_components = min(2, pca_real.shape[1], pca_fake.shape[1])
        pca_correlations = []
        for i in range(n_components):
            corr = np.corrcoef(pca_real[:, i], pca_fake[:, i])[0, 1]
            pca_correlations.append(corr)
        metrics['pca_correlation'] = np.mean(pca_correlations)
    else:
        metrics['pca_correlation'] = 0.0

    # MDS MMD
    mds_real = StaticMetrics.calculate_mds_features(real_data[:500])
    mds_fake = StaticMetrics.calculate_mds_features(fake_data[:500])

    n_samples = min(len(mds_real), len(mds_fake), 100)
    mds_real_small = mds_real[:n_samples]
    mds_fake_small = mds_fake[:n_samples]

    if len(mds_real_small) > 0 and len(mds_fake_small) > 0:
        X = np.vstack([mds_real_small, mds_fake_small])
        pairwise_dists = pdist(X)
        gamma = 1.0 / (2.0 * np.median(pairwise_dists) ** 2) if len(pairwise_dists) > 0 else 1.0

        K_XX = rbf_kernel(mds_real_small, mds_real_small, gamma=gamma)
        K_YY = rbf_kernel(mds_fake_small, mds_fake_small, gamma=gamma)
        K_XY = rbf_kernel(mds_real_small, mds_fake_small, gamma=gamma)

        mmd_squared = np.mean(K_XX) + np.mean(K_YY) - 2 * np.mean(K_XY)
        metrics['mds_mmd'] = np.sqrt(max(mmd_squared, 0))
    else:
        metrics['mds_mmd'] = 0.0

    # Create figure with HIGH RESOLUTION
    figsize = (18 * HIGH_RES_CONFIG['figsize_multiplier'],
               12 * HIGH_RES_CONFIG['figsize_multiplier'])

    fig, axes = plt.subplots(2, 3, figsize=figsize, dpi=HIGH_RES_CONFIG['dpi'])
    fig.suptitle('VAE-GAN: Static Geostatistical Metrics Comparison (CORRECTED)',
                 fontsize=HIGH_RES_CONFIG['title_font_size'] + 4,
                 fontweight='bold', y=1.02)


    for ax in axes.flat:
        ax.tick_params(labelsize=HIGH_RES_CONFIG['font_size'] - 2)
        ax.xaxis.label.set_size(HIGH_RES_CONFIG['font_size'])
        ax.yaxis.label.set_size(HIGH_RES_CONFIG['font_size'])
        ax.title.set_size(HIGH_RES_CONFIG['title_font_size'])

    # 1. Variograms
    ax = axes[0, 0]
    ax.plot(lags, variogram_real, 'b-',
            linewidth=HIGH_RES_CONFIG['line_width'], label='Real')
    ax.plot(lags, variogram_fake, 'r--',
            linewidth=HIGH_RES_CONFIG['line_width'], label='Generated')
    ax.set_xlabel('Lag Distance', fontweight='bold')
    ax.set_ylabel('Variogram', fontweight='bold')
    ax.set_title(f'Variogram (MSE: {metrics["variogram_mse"]:.4f})', fontweight='bold')
    ax.legend(fontsize=HIGH_RES_CONFIG['font_size'] - 1)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 2. Connectivity functions
    ax = axes[0, 1]
    ax.plot(lags, connectivity_real, 'b-',
            linewidth=HIGH_RES_CONFIG['line_width'], label='Real')
    ax.plot(lags, connectivity_fake, 'r--',
            linewidth=HIGH_RES_CONFIG['line_width'], label='Generated')
    ax.set_xlabel('Lag Distance', fontweight='bold')
    ax.set_ylabel('Connectivity', fontweight='bold')
    ax.set_title(f'Connectivity Function (MSE: {metrics["connectivity_mse"]:.4f})', fontweight='bold')
    ax.legend(fontsize=HIGH_RES_CONFIG['font_size'] - 1)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 3. Histograms
    ax = axes[0, 2]
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bar_width = bin_centers[1] - bin_centers[0]

    ax.bar(bin_centers, hist_real, width=bar_width,
           alpha=0.6, label='Real', color='blue', edgecolor='black', linewidth=0.5)
    ax.plot(bin_centers, hist_fake, 'r-',
            linewidth=HIGH_RES_CONFIG['line_width'], label='Generated')
    ax.set_xlabel('Value', fontweight='bold')
    ax.set_ylabel('Density', fontweight='bold')
    ax.set_title(f'Histogram (KL: {metrics["hist_kl"]:.4f})', fontweight='bold')
    ax.legend(fontsize=HIGH_RES_CONFIG['font_size'] - 1)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 4. PCA
    ax = axes[1, 0]
    ax.scatter(pca_real[:100, 0], pca_real[:100, 1],
               alpha=0.6, label='Real', s=HIGH_RES_CONFIG['marker_size'],
               color='blue', edgecolor='black', linewidth=0.5)
    ax.scatter(pca_fake[:100, 0], pca_fake[:100, 1],
               alpha=0.6, label='Generated', s=HIGH_RES_CONFIG['marker_size'],
               color='red', edgecolor='black', linewidth=0.5)
    ax.set_xlabel('PC1', fontweight='bold')
    ax.set_ylabel('PC2', fontweight='bold')
    ax.set_title(f'PCA Projection (Corr: {metrics["pca_correlation"]:.4f})', fontweight='bold')
    ax.legend(fontsize=HIGH_RES_CONFIG['font_size'] - 1)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 5. MDS
    ax = axes[1, 1]
    ax.scatter(mds_real[:100, 0], mds_real[:100, 1],
               alpha=0.6, label='Real', s=HIGH_RES_CONFIG['marker_size'],
               color='blue', edgecolor='black', linewidth=0.5)
    ax.scatter(mds_fake[:100, 0], mds_fake[:100, 1],
               alpha=0.6, label='Generated', s=HIGH_RES_CONFIG['marker_size'],
               color='red', edgecolor='black', linewidth=0.5)
    ax.set_xlabel('MDS Dimension 1', fontweight='bold')
    ax.set_ylabel('MDS Dimension 2', fontweight='bold')
    ax.set_title(f'MDS Projection (MMD: {metrics["mds_mmd"]:.4f})', fontweight='bold')
    ax.legend(fontsize=HIGH_RES_CONFIG['font_size'] - 1)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 6. Statistics summary
    ax = axes[1, 2]
    stats_text = (
        f'Variogram MSE: {metrics["variogram_mse"]:.6f}\n'
        f'Connectivity MSE: {metrics["connectivity_mse"]:.6f}\n'
        f'Histogram KL: {metrics["hist_kl"]:.6f}\n'
        f'PCA Correlation: {metrics["pca_correlation"]:.4f}\n'
        f'MDS MMD: {metrics["mds_mmd"]:.4f}\n\n'
        f'Real mean: {np.mean(real_flat):.4f}\n'
        f'Fake mean: {np.mean(fake_flat):.4f}\n'
        f'Real std: {np.std(real_flat):.4f}\n'
        f'Fake std: {np.std(fake_flat):.4f}'
    )
    ax.text(0.1, 0.5, stats_text, transform=ax.transAxes,
            fontsize=HIGH_RES_CONFIG['font_size'] - 1,
            verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.axis('off')
    ax.set_title('Summary Statistics', fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust for suptitle

    if save_path_base:

        saved_files = save_figure_multiple_formats(fig, save_path_base, HIGH_RES_CONFIG['dpi'])
        print(f"Static metrics plots saved: {len(saved_files)} files")
    else:
        plt.show()
        saved_files = []

    plt.close(fig)
    return metrics, saved_files


# ==============================================
# TRAINING
# ==============================================

# Create VAE-GAN model
vae_gan = VAEGAN(encoder, decoder, discriminator)
vae_gan.compile()

# Create output directory
os.makedirs('training_outputs', exist_ok=True)

# Training dataset
train_dataset = tf.data.Dataset.from_tensor_slices((x_train, x_train)).shuffle(10000).batch(batch_size)
test_dataset = tf.data.Dataset.from_tensor_slices((x_test, x_test)).batch(batch_size)


SAVE_INTERVAL = 10

# Instantiate callbacks
loss_history_callback = LossHistoryCallback()
live_plot_callback = LivePlotCallback(vae_gan, x_test, num_images=5, save_interval=SAVE_INTERVAL)
distribution_callback = DistributionPlotCallback(vae_gan, x_test, plot_interval=10, save_interval=SAVE_INTERVAL)


enhanced_metric_callback = EnhancedMetricCallback(
    vae_gan,
    x_test,
    metric_interval=SAVE_INTERVAL,
    save_interval=SAVE_INTERVAL,
    log_file='vae_gan_training_metrics.txt'
)

# Additional callbacks
model_checkpoint = keras.callbacks.ModelCheckpoint(
    'training_outputs/vae_gan_best_model',
    save_best_only=True,
    monitor='val_total_loss',
    save_format='tf',
    mode='min'
)

early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_total_loss',
    patience=20,
    restore_best_weights=True
)

tensorboard = keras.callbacks.TensorBoard(
    log_dir='training_outputs/vae_gan_logs',
    update_freq='epoch'
)

# Start timing
start_time = time.time()

print("\n" + "=" * 60)
print("STARTING VAE-GAN TRAINING")
print("=" * 60)
print(f"Latent dimension: {latent_dim}")
print(f"Batch size: {batch_size}")
print(f"Epochs: {epochs}")
print(f"Learning rate: {initial_lr}")
print(f"Save interval: {SAVE_INTERVAL} epochs")
print(f"Metrics calculation interval: {SAVE_INTERVAL} epochs")
print(f"Training samples: {len(x_train)}")
print(f"Test samples: {len(x_test)}")
print("=" * 60)
print("IMPORTANT: Images will be DISPLAYED every epoch")
print("           Images will be SAVED every 10 epochs and at the end")
print("           Metrics will be CALCULATED and SAVED every 10 epochs")
print("=" * 60)

# Train the model
history = vae_gan.fit(
    train_dataset,
    epochs=epochs,
    validation_data=test_dataset,
    callbacks=[
        live_plot_callback,
        enhanced_metric_callback,
        distribution_callback,
        loss_history_callback,
        model_checkpoint,
        early_stopping,
        tensorboard
    ],
    verbose=1
)

plt.ioff()  # Disable interactive mode

# After training ends
end_time = time.time()
execution_time = end_time - start_time

print(f"\n[INFO] VAE-GAN training completed in {execution_time / 3600:.2f} hours")




def save_execution_time(filename, execution_time):
    """Save execution time in readable format."""
    with open(filename, 'w') as f:
        f.write(f"=== VAE-GAN Execution Time ===\n")
        f.write(f"Total: {execution_time:.2f} seconds\n")
        f.write(f"Total: {execution_time / 60:.2f} minutes\n")
        f.write(f"Total: {execution_time / 3600:.2f} hours\n")
        f.write(f"\nSettings:\n")
        f.write(f"- Batch size: {batch_size}\n")
        f.write(f"- Epochs: {epochs}\n")
        f.write(f"- Latent dim: {latent_dim}\n")
        f.write(f"- Learning rate: {initial_lr}\n")
        f.write(f"- Beta (KL weight): {beta}\n")
        f.write(f"- Gamma (Perceptual weight): {gamma}\n")
        f.write(f"- Save interval: {SAVE_INTERVAL} epochs\n")
        f.write(f"- Metrics interval: {SAVE_INTERVAL} epochs\n")


# Save execution time
save_execution_time("training_outputs/vae_gan_execution_time.txt", execution_time)

# Plot all losses and save in PNG and SVG (sempre salvar ao final)
saved_loss_files = plot_losses(loss_history_callback, save_prefix="vae_gan")
print(f"Saved final loss plots: {len(saved_loss_files)} files")

# Save loss history
with open('training_outputs/vae_gan_loss_history.txt', 'w') as f:
    f.write("Epoch\tTotal_Loss\tRecon_Loss\tKL_Loss\tGen_Loss\tDisc_Loss\tPerceptual_Loss\t"
            "Val_Total_Loss\tVal_Recon_Loss\tVal_KL_Loss\tVal_Gen_Loss\tVal_Disc_Loss\tVal_Perceptual_Loss\n")
    for i in range(len(loss_history_callback.total_losses)):
        f.write(f"{i + 1}\t"
                f"{loss_history_callback.total_losses[i]:.6f}\t"
                f"{loss_history_callback.recon_losses[i]:.6f}\t"
                f"{loss_history_callback.kl_losses[i]:.6f}\t"
                f"{loss_history_callback.gen_losses[i]:.6f}\t"
                f"{loss_history_callback.disc_losses[i]:.6f}\t"
                f"{loss_history_callback.perceptual_losses[i]:.6f}\t"
                f"{loss_history_callback.val_total_losses[i]:.6f}\t"
                f"{loss_history_callback.val_recon_losses[i]:.6f}\t"
                f"{loss_history_callback.val_kl_losses[i]:.6f}\t"
                f"{loss_history_callback.val_gen_losses[i]:.6f}\t"
                f"{loss_history_callback.val_disc_losses[i]:.6f}\t"
                f"{loss_history_callback.val_perceptual_losses[i]:.6f}\n")

# Save model weights and models (sempre salvar ao final)
encoder.save_weights('training_outputs/vae_gan_encoder_weights.h5')
decoder.save_weights('training_outputs/vae_gan_decoder_weights.h5')
discriminator.save_weights('training_outputs/vae_gan_discriminator_weights.h5')

encoder.save('training_outputs/vae_gan_encoder_model.h5')
decoder.save('training_outputs/vae_gan_decoder_model.h5')
discriminator.save('training_outputs/vae_gan_discriminator_model.h5')
tf.saved_model.save(vae_gan, 'training_outputs/vae_gan_final_model')



print("\n" + "=" * 60)
print("FINAL ANALYSIS AND SAVING")
print("=" * 60)

# 1. Generate final samples for analysis
test_samples = x_test[:5]
_, _, z = vae_gan.encoder.predict(test_samples, verbose=0)
reconstructions = vae_gan.decoder.predict(z, verbose=0)
latent_samples = analyze_latent_space(vae_gan.encoder, x_test, num_samples=1000)

# 2. Plot final distributions with HIGH RESOLUTION and save in PNG and SVG
print("Saving final distribution plots...")
saved_dist_files = plot_histograms_and_densities(test_samples, reconstructions, latent_samples)
print(f"Saved final distribution plots: {len(saved_dist_files)} files")

# 3. Additional plot: Multivariate distribution in latent space (2D projection)
print("Saving latent space visualization...")
figsize = (12 * HIGH_RES_CONFIG['figsize_multiplier'],
           6 * HIGH_RES_CONFIG['figsize_multiplier'])

fig = plt.figure(figsize=figsize, dpi=HIGH_RES_CONFIG['dpi'])


plt.rcParams.update({
    'font.size': HIGH_RES_CONFIG['font_size'],
    'axes.titlesize': HIGH_RES_CONFIG['title_font_size'],
    'axes.labelsize': HIGH_RES_CONFIG['font_size'],
    'xtick.labelsize': HIGH_RES_CONFIG['font_size'] - 2,
    'ytick.labelsize': HIGH_RES_CONFIG['font_size'] - 2
})

z_samples = vae_gan.encoder.predict(x_test[:1000], verbose=0)[2]  # Get only z

# Project to 2D using PCA for visualization
pca = PCA(n_components=2)
z_2d = pca.fit_transform(z_samples)

plt.scatter(z_2d[:, 0], z_2d[:, 1], alpha=0.5, s=HIGH_RES_CONFIG['marker_size'])
plt.title('VAE-GAN: 2D Projection of Latent Space (PCA)',
          fontsize=HIGH_RES_CONFIG['title_font_size'], fontweight='bold')
plt.xlabel('PCA Component 1', fontweight='bold')
plt.ylabel('PCA Component 2', fontweight='bold')
plt.grid(True, alpha=0.3, linestyle='--')


base_filename = "training_outputs/vae_gan_latent_space_2d"
saved_latent_files = save_figure_multiple_formats(fig, base_filename, HIGH_RES_CONFIG['dpi'])
print(f"Saved final latent space plots: {len(saved_latent_files)} files")
plt.close(fig)

# 4. Generate static metrics comparison plot and save in PNG and SVG
print("Saving final static metrics comparison...")
static_metrics_results, saved_static_files = plot_static_metrics_comparison(
    x_test, vae_gan, save_path_base='training_outputs/vae_gan_static_metrics_comparison'
)
print(f"Saved final static metrics plots: {len(saved_static_files)} files")

# 5. Save distribution data for later analysis
print("Saving distribution data...")
dist_data = {
    'original': test_samples.flatten(),
    'reconstructed': reconstructions.flatten(),
    'latent': latent_samples,
    'latent_2d_projection': z_2d
}

with open('training_outputs/vae_gan_distribution_data.pkl', 'wb') as f:
    pickle.dump(dist_data, f)
print("Saved distribution data to pickle file")

# 6. Create summary report
import glob


def create_file_summary(prefix="vae_gan"):
    """Create summary of all saved files."""
    summary = {}


    for fmt in HIGH_RES_CONFIG['save_formats']:
        pattern = f"training_outputs/{prefix}*.{fmt}"
        files = glob.glob(pattern)
        summary[fmt] = len(files)


    other_files = []
    for pattern in [f'{prefix}*.npy', f'{prefix}*.txt', f'{prefix}*.h5', f'{prefix}*.pkl']:
        other_files.extend(glob.glob(f"training_outputs/{pattern}"))

    summary['other'] = len(other_files)
    summary['total'] = sum(summary.values())

    return summary



file_summary = create_file_summary("vae_gan")
print("\n" + "=" * 60)
print("VAE-GAN FILE SAVING SUMMARY")
print("=" * 60)
print(f"PNG files saved: {file_summary['png']}")
print(f"SVG files saved: {file_summary['svg']}")
print(f"Other files (npy, txt, h5, pkl): {file_summary['other']}")
print(f"TOTAL files saved: {file_summary['total']}")
print("=" * 60)

# 7. Show final reconstructions comparison and save in PNG and SVG
print("Saving final reconstructions comparison...")
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for i in range(5):
    axes[0, i].imshow(test_samples[i].squeeze(), cmap='viridis')
    axes[0, i].set_title(f'Original {i + 1}')
    axes[0, i].axis('off')

    axes[1, i].imshow(reconstructions[i].squeeze(), cmap='viridis')
    axes[1, i].set_title(f'Reconstructed {i + 1}')
    axes[1, i].axis('off')

plt.suptitle('VAE-GAN: Final Reconstruction Comparison', fontsize=16, fontweight='bold')
plt.tight_layout()
saved_final_files = save_figure_multiple_formats(fig, "training_outputs/vae_gan_final_reconstructions",
                                                 HIGH_RES_CONFIG['dpi'])
print(f"Saved final reconstruction comparison: {len(saved_final_files)} files")
plt.show()

print("\n" + "=" * 60)
print("VAE-GAN TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)
print(f"Training Summary:")
print(f"- Total epochs: {epochs}")
print(f"- Save interval: {SAVE_INTERVAL} epochs")
print(f"- Metrics calculation interval: {SAVE_INTERVAL} epochs")
print(f"- Execution time: {execution_time / 3600:.2f} hours")
print(f"- Total files saved: {file_summary['total']}")
print("=" * 60)
print(f"IMPORTANT:")
print(f"  • Images were DISPLAYED every epoch")
print(
    f"  • Images were SAVED at epochs: {', '.join([str(i) for i in range(SAVE_INTERVAL, epochs + 1, SAVE_INTERVAL)] + [str(epochs)])}")
print(
    f"  • Metrics were CALCULATED and SAVED at epochs: {', '.join([str(i) for i in range(SAVE_INTERVAL, epochs + 1, SAVE_INTERVAL)] + [str(epochs)])}")
print("=" * 60)
