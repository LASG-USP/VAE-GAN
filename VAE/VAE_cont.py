import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from tensorflow.keras.layers import LeakyReLU
from tensorflow.keras.models import load_model
from random import random
from keras import layers, Model
from keras import initializers
from keras.applications.inception_v3 import InceptionV3
from keras.initializers.initializers_v1 import RandomNormal
from tensorflow.python.ops.init_ops_v2 import constant
from scipy.stats import gaussian_kde
from keras.utils.vis_utils import plot_model
from PIL import Image
import pickle
import time
import os
import seaborn as sns
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import MDS
from scipy.spatial.distance import pdist, squareform, cdist
import gc
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import psutil
from metrics import *
from scipy.stats import entropy

# Clear TensorFlow session
tf.keras.backend.clear_session()
# os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'  # Optional: prevents full GPU allocation

# Configuration parameters
zdim = 512
epochs = 20
metric_interval = 10
batch_size = 256
lr = 0.001  # learning rate
beta = 0.05
d_reg = 5
name = 'unisim_ii_cropped'   # name of case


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

# Load dataset
if name == 'channel2d_large':
    X_train = np.load('datasets/Two_facies_channel_2d.npy').astype('float')

elif name == '3facies_2d_80k':
    X_train = np.load('datasets/Three_facies_2d.npy').astype('float')

elif name == 'unisim_ii_cropped':
    X_train = np.load('D:/PycharmProjects/GAN/simfiles/Perm_ensemble_cropped.npy')
    X_train[X_train < 1] = 1
    X_train = np.log(X_train)
    X_train = 2 * (X_train - X_train.min()) / (X_train.max() - X_train.min()) - 1
    X_train = X_train[..., np.newaxis]

noise = np.random.normal(0, 1, (5 * 5, zdim))
ni = X_train.shape[1]
nj = X_train.shape[2]
nz = X_train.shape[3]

# Split data into train and test
train_size = int(0.8 * len(X_train))
x_train = X_train[:train_size]
x_test = X_train[train_size:]

latent_dim = zdim


def get_classifier(filepath):
    """Load classifier for feature extraction."""
    RC_full = tf.keras.models.load_model(filepath)
    f_extraction = Model(inputs=RC_full.input,
                         outputs=layers.GlobalAveragePooling2D()(RC_full.layers[-5].output))
    return f_extraction


def get_inception(shape):
    """Load InceptionV3 model for feature extraction."""
    iv3 = InceptionV3(include_top=False, pooling='avg', input_shape=(shape[0], shape[1], 3))
    return iv3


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
    def calculate_histogram_kl(real_data, fake_data, bins=100, epsilon=1e-10):
        """
        Calculate KL divergence between histograms of real and fake data.
        """
        if len(real_data.shape) == 4:
            real_flat = real_data[..., 0].flatten()
            fake_flat = fake_data[..., 0].flatten()
        else:
            real_flat = real_data.flatten()
            fake_flat = fake_data.flatten()

        min_val = min(real_flat.min(), fake_flat.min())
        max_val = max(real_flat.max(), fake_flat.max())

        hist_real, bin_edges = np.histogram(real_flat, bins=bins, range=(min_val, max_val), density=True)
        hist_fake, _ = np.histogram(fake_flat, bins=bin_edges, density=True)


        hist_real = hist_real + epsilon
        hist_fake = hist_fake + epsilon

        hist_real = hist_real / hist_real.sum()
        hist_fake = hist_fake / hist_fake.sum()

        # KL divergence
        kl_div = entropy(hist_real, hist_fake)

        return kl_div, hist_real, hist_fake, bin_edges

    @staticmethod
    def calculate_pca_correlation(real_data, fake_data, n_components=50):
        """
        Calculate correlation between PCA representations of real and fake data.
        """
        # Flatten the data
        n_real = real_data.shape[0]
        n_fake = fake_data.shape[0]

        real_flat = real_data.reshape(n_real, -1)
        fake_flat = fake_data.reshape(n_fake, -1)

        # Combine data for consistent PCA
        combined_data = np.vstack([real_flat, fake_flat])

        # Fit PCA on combined data
        n_components = min(n_components, combined_data.shape[1], combined_data.shape[0])
        pca = PCA(n_components=n_components)
        pca.fit(combined_data)

        # Transform both datasets
        real_pca = pca.transform(real_flat)
        fake_pca = pca.transform(fake_flat)


        correlations = []
        for i in range(min(n_components, real_pca.shape[1], fake_pca.shape[1])):
            if np.std(real_pca[:, i]) > 0 and np.std(fake_pca[:, i]) > 0:
                corr = np.corrcoef(real_pca[:, i], fake_pca[:, i])[0, 1]
                correlations.append(corr)


        avg_correlation = np.mean(np.abs(correlations)) if correlations else 0

        return avg_correlation, real_pca, fake_pca, pca.explained_variance_ratio_

    @staticmethod
    def calculate_mds_mmd(real_data, fake_data, subsample=500, kernel='rbf', gamma=None):
        """
        Calculate Maximum Mean Discrepancy (MMD) between MDS embeddings.
        """
        n_real = min(subsample, real_data.shape[0])
        n_fake = min(subsample, fake_data.shape[0])

        real_subsample = real_data[:n_real]
        fake_subsample = fake_data[:n_fake]

        # Flatten data
        real_flat = real_subsample.reshape(n_real, -1)
        fake_flat = fake_subsample.reshape(n_fake, -1)

        # Apply MDS
        if n_real + n_fake > 100:
            pca = PCA(n_components=min(50, real_flat.shape[1]))
            combined = np.vstack([real_flat, fake_flat])
            combined_pca = pca.fit_transform(combined)
            real_mds = combined_pca[:n_real]
            fake_mds = combined_pca[n_real:]
        else:
            mds = MDS(n_components=2, random_state=42, n_jobs=-1)
            combined = np.vstack([real_flat, fake_flat])
            combined_mds = mds.fit_transform(combined)
            real_mds = combined_mds[:n_real]
            fake_mds = combined_mds[n_real:]

        def rbf_kernel(X, Y, gamma=None):
            if gamma is None:
                gamma = 1.0 / X.shape[1]

            XX = np.sum(X ** 2, axis=1)[:, np.newaxis]
            YY = np.sum(Y ** 2, axis=1)[:, np.newaxis]
            XY = np.dot(X, Y.T)

            distances = XX + YY.T - 2 * XY
            return np.exp(-gamma * distances)

        K_XX = rbf_kernel(real_mds, real_mds, gamma)
        K_YY = rbf_kernel(fake_mds, fake_mds, gamma)
        K_XY = rbf_kernel(real_mds, fake_mds, gamma)

        mmd_squared = (K_XX.mean() + K_YY.mean() - 2 * K_XY.mean())
        mmd = np.sqrt(max(mmd_squared, 0))  # Garantir não-negativo

        return mmd, real_mds, fake_mds

    @staticmethod
    def compute_all_metrics(real_data, fake_data, threshold=0.5, max_lag=25):
        """Calculate all static metrics."""
        metrics = {}

        print("Calculating all metrics...")

        # 1. Variograms
        print("  Calculating variograms...")
        lags, variogram_real = StaticMetrics.variogram_2d(real_data[:100], max_lag=max_lag)
        _, variogram_fake = StaticMetrics.variogram_2d(fake_data[:100], max_lag=max_lag)

        metrics['variogram_lags'] = lags
        metrics['variogram_real'] = variogram_real
        metrics['variogram_fake'] = variogram_fake
        metrics['variogram_mse'] = np.mean((variogram_real - variogram_fake) ** 2)

        # 2. Connectivity functions
        print("  Calculating connectivity functions...")
        _, connectivity_real = StaticMetrics.connectivity_function(
            real_data[:100], threshold, lag_distances=lags
        )
        _, connectivity_fake = StaticMetrics.connectivity_function(
            fake_data[:100], threshold, lag_distances=lags
        )

        metrics['connectivity_real'] = connectivity_real
        metrics['connectivity_fake'] = connectivity_fake
        metrics['connectivity_mse'] = np.mean((connectivity_real - connectivity_fake) ** 2)

        # 3. Histogram KL
        print("  Calculating Histogram KL...")
        kl_div, hist_real, hist_fake, bin_edges = StaticMetrics.calculate_histogram_kl(
            real_data, fake_data, bins=100
        )
        metrics['hist_kl'] = kl_div
        metrics['hist_real'] = hist_real
        metrics['hist_fake'] = hist_fake
        metrics['hist_bin_edges'] = bin_edges

        # 4. PCA Correlation
        print("  Calculating PCA Correlation...")
        pca_corr, real_pca, fake_pca, var_ratio = StaticMetrics.calculate_pca_correlation(
            real_data, fake_data, n_components=50
        )
        metrics['pca_correlation'] = pca_corr
        metrics['pca_real'] = real_pca[:, :2] if real_pca.shape[1] >= 2 else real_pca
        metrics['pca_fake'] = fake_pca[:, :2] if fake_pca.shape[1] >= 2 else fake_pca
        metrics['pca_var_ratio'] = var_ratio

        # 5. MDS MMD
        print("  Calculating MDS MMD...")
        mmd, real_mds, fake_mds = StaticMetrics.calculate_mds_mmd(
            real_data, fake_data, subsample=500
        )
        metrics['mds_mmd'] = mmd
        metrics['mds_real'] = real_mds
        metrics['mds_fake'] = fake_mds

        return metrics


# Create Encoder
def build_encoder(input_shape, latent_dim):
    inputs = keras.Input(shape=input_shape)


    x = layers.Conv2D(32, 3, strides=2, padding="same")(inputs)
    x = LeakyReLU(alpha=0.2)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2D(64, 3, strides=2, padding="same")(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2D(128, 3, strides=2, padding="same")(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2D(256, 3, strides=2, padding="same")(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Dropout(0.4)(x)

    x = layers.Flatten()(x)

    # Camadas fully connected
    x = layers.Dense(256)(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = layers.Dropout(0.3)(x)

    z_mean = layers.Dense(latent_dim, name="z_mean")(x)
    z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)

    def sampling(args):
        z_mean, z_log_var = args
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

    z = layers.Lambda(sampling, output_shape=(latent_dim,), name="z")([z_mean, z_log_var])
    return keras.Model(inputs, [z_mean, z_log_var, z], name="encoder")


# Create Decoder
def build_decoder(latent_dim):
    latent_inputs = keras.Input(shape=(latent_dim,))

    x = layers.Dense(6 * 6 * 256)(latent_inputs)
    x = LeakyReLU(alpha=0.2)(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Reshape((6, 6, 256))(x)

    x = layers.Conv2DTranspose(128, 3, strides=2, padding="same")(x)  # 12x12
    x = LeakyReLU(alpha=0.2)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same")(x)  # 24x24
    x = LeakyReLU(alpha=0.2)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2DTranspose(32, 3, strides=2, padding="same")(x)  # 48x48
    x = LeakyReLU(alpha=0.2)(x)
    x = layers.BatchNormalization()(x)

    outputs = layers.Conv2D(nz, 3, activation="tanh", padding="same")(x)

    return keras.Model(latent_inputs, outputs, name="decoder")


class VAE(keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super(VAE, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder

    def call(self, inputs):
        if isinstance(inputs, tuple):
            x = inputs[0]
        else:
            x = inputs

        z_mean, z_log_var, z = self.encoder(x)
        reconstructed = self.decoder(z)

        reconstruction_loss = tf.reduce_mean(
            keras.losses.mean_squared_error(x, reconstructed)
        )

        kl_loss = -0.5 * tf.reduce_mean(
            1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
        )

        total_loss = reconstruction_loss + beta * kl_loss

        self.add_loss(total_loss)
        self.add_metric(reconstruction_loss, name='reconstruction_loss')
        self.add_metric(kl_loss, name='kl_loss')

        return reconstructed

    def compile(self, optimizer, **kwargs):
        super(VAE, self).compile(**kwargs)
        self.optimizer = optimizer

    def train_step(self, data):
        if isinstance(data, tuple):
            x = data[0]
        else:
            x = data

        with tf.GradientTape() as tape:
            # Forward pass
            z_mean, z_log_var, z = self.encoder(x, training=True)
            reconstructed = self.decoder(z, training=True)

            reconstruction_loss = tf.reduce_mean(
                keras.losses.mean_squared_error(x, reconstructed)
            )

            kl_loss = -0.5 * tf.reduce_mean(
                1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
            )

            total_loss = reconstruction_loss + beta * kl_loss

        trainable_vars = self.trainable_variables
        gradients = tape.gradient(total_loss, trainable_vars)

        gradients = [tf.clip_by_norm(g, 1.0) for g in gradients]

        self.optimizer.apply_gradients(zip(gradients, trainable_vars))

        return {
            "loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "kl_loss": kl_loss
        }

    def test_step(self, data):
        if isinstance(data, tuple):
            x = data[0]
        else:
            x = data

        z_mean, z_log_var, z = self.encoder(x, training=False)
        reconstructed = self.decoder(z, training=False)

        reconstruction_loss = tf.reduce_mean(
            keras.losses.mean_squared_error(x, reconstructed)
        )

        kl_loss = -0.5 * tf.reduce_mean(
            1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
        )

        total_loss = reconstruction_loss + beta * kl_loss

        return {
            "loss": total_loss,
            "reconstruction_loss": reconstruction_loss,
            "kl_loss": kl_loss
        }


# Initialize models
encoder = build_encoder((ni, nj, nz), latent_dim)
decoder = build_decoder(latent_dim)
vae = VAE(encoder, decoder)


class LossHistoryCallback(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.recon_losses = []
        self.kl_losses = []
        self.val_recon_losses = []
        self.val_kl_losses = []

    def on_epoch_end(self, epoch, logs=None):
        self.recon_losses.append(logs.get('reconstruction_loss', 0))
        self.kl_losses.append(logs.get('kl_loss', 0))
        self.val_recon_losses.append(logs.get('val_reconstruction_loss', 0))
        self.val_kl_losses.append(logs.get('val_kl_loss', 0))


# Instantiate callback
loss_history_callback = LossHistoryCallback()


def save_figure_multiple_formats(filename_base, dpi=None, bbox_inches='tight', **kwargs):

    if dpi is None:
        dpi = HIGH_RES_CONFIG['dpi']

    for fmt in HIGH_RES_CONFIG['save_formats']:
        filename = f"{filename_base}.{fmt}"
        plt.savefig(filename, dpi=dpi, bbox_inches=bbox_inches, **kwargs)
        print(f"  Figura salva como: {filename}")


# Visualization and analysis functions with HIGH RESOLUTION
def plot_histograms_and_densities(original, reconstructed, latent, epoch=None):
    """Plot histograms and densities comparing original vs reconstructed with high resolution."""
    figsize = (20 * HIGH_RES_CONFIG['figsize_multiplier'],
               12 * HIGH_RES_CONFIG['figsize_multiplier'])

    plt.figure(figsize=figsize, dpi=HIGH_RES_CONFIG['dpi'])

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

    plt.suptitle('VAE Analysis: Original vs Reconstructed Distributions',
                 fontsize=HIGH_RES_CONFIG['title_font_size'] + 4, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust layout for suptitle

    # Save figure in MULTIPLE FORMATS
    if epoch is not None:
        filename_base = f"training_outputs/distributions_epoch_{epoch:03d}"
    else:
        filename_base = "training_outputs/final_distributions"

    save_figure_multiple_formats(filename_base,
                                 dpi=HIGH_RES_CONFIG['dpi'],
                                 bbox_inches='tight',
                                 facecolor='white',
                                 edgecolor='none')
    plt.close()


def analyze_latent_space(encoder, data, num_samples=1000):
    """Analyze the latent space generated by the encoder."""
    _, _, z = encoder.predict(data[:num_samples], verbose=0)
    z_flat = z.flatten()
    return z_flat


class DistributionPlotCallback(tf.keras.callbacks.Callback):
    def __init__(self, model, test_data, plot_interval=10):
        super().__init__()
        self.model = model
        self.test_data = test_data
        self.plot_interval = plot_interval

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.plot_interval == 0 or (epoch + 1) == epochs:
            # Select some test samples
            sample_idx = np.random.randint(0, len(self.test_data), 1)
            test_samples = self.test_data[sample_idx]

            # Get reconstructions
            _, _, z = self.model.encoder.predict(test_samples, verbose=0)
            reconstructions = self.model.decoder.predict(z, verbose=0)

            # Analyze latent space
            latent_samples = analyze_latent_space(self.model.encoder, self.test_data)

            # Plot distributions with high resolution
            plot_histograms_and_densities(test_samples, reconstructions, latent_samples, epoch + 1)


class LivePlotCallback(keras.callbacks.Callback):
    def __init__(self, model, data, num_images=10):
        super().__init__()
        self.model = model
        self.data = data
        self.num_images = num_images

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

        self.fig.suptitle(f'Epoch {epoch + 1}: Original vs Reconstructed Samples',
                          fontsize=HIGH_RES_CONFIG['font_size'] + 2, fontweight='bold')

        save_figure_multiple_formats("training_outputs/training_live",
                                     dpi=HIGH_RES_CONFIG['dpi'],
                                     bbox_inches='tight',
                                     facecolor='white',
                                     edgecolor='none')
        plt.pause(0.01)  # Update without blocking
        self.fig.canvas.draw()


class EnhancedMetricCallback(tf.keras.callbacks.Callback):
    def __init__(self, vae_model, x_test, metric_interval=metric_interval, log_file='training_metrics.txt'):
        super().__init__()
        self.vae_model = vae_model
        self.x_test = x_test
        self.metric_interval = metric_interval
        self.log_file = log_file

        # Traditional metrics
        self.metrics = {
            'FID_10k': [],
            'FRD_10k': [],
            'KID_10k': [],
            'KRD_10k': [],
            'FID_500': [],
            'FRD_500': [],
            'KID_500': [],
            'KRD_500': []
        }

        # New static metrics
        self.static_metrics = {
            'Variogram_MSE': [],
            'Connectivity_MSE': [],
            'Histogram_KL': [],
            'PCA_Correlation': [],
            'MDS_MMD': []
        }

        # Create log file and write header
        with open(self.log_file, 'w') as f:
            f.write("Epoch\tFID_10k\tFRD_10k\tKID_10k\tKRD_10k\tFID_500\tFRD_500\tKID_500\tKRD_500\t"
                    "Variogram_MSE\tConnectivity_MSE\tHistogram_KL\tPCA_Correlation\tMDS_MMD\n")

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.metric_interval == 0:
            print(f'\n{"=" * 60}')
            print(f'Computing CORRECTED metrics at epoch {epoch + 1}')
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
            static_results = self.compute_static_metrics(self.x_test[:size], X_pred[:size])

            # Compute traditional metrics if enough memory
            if MemoryOptimizer.memory_usage() < 6000:
                traditional_results = self.compute_traditional_metrics(self.x_test[:size], X_pred[:size])
            else:
                print("Skipping traditional metrics due to memory constraints")
                traditional_results = {
                    'FID_10k': 0, 'FRD_10k': 0, 'KID_10k': 0, 'KRD_10k': 0,
                    'FID_500': 0, 'FRD_500': 0, 'KID_500': 0, 'KRD_500': 0
                }

            # Update metrics dictionaries
            for key in self.metrics:
                self.metrics[key].append(traditional_results[key])

            for key in self.static_metrics:
                self.static_metrics[key].append(static_results[key])

            # Save metrics to file
            self.save_metrics_to_file(epoch + 1, traditional_results, static_results)

            # Display results
            self.display_metrics(epoch + 1, traditional_results, static_results)

            # Save metrics to numpy files
            self.save_numpy_files()

    def compute_static_metrics(self, real_data, fake_data):
        """Compute static geostatistical metrics."""
        print("Calculating CORRECTED static metrics...")

        # Use subset for memory efficiency
        n_samples = min(500, len(real_data), len(fake_data))
        real_subset = real_data[:n_samples]
        fake_subset = fake_data[:n_samples]

        metrics = StaticMetrics.compute_all_metrics(
            real_subset, fake_subset, threshold=0.5, max_lag=25
        )

        return {
            'Variogram_MSE': metrics['variogram_mse'],
            'Connectivity_MSE': metrics['connectivity_mse'],
            'Histogram_KL': metrics['hist_kl'],
            'PCA_Correlation': metrics['pca_correlation'],
            'MDS_MMD': metrics['mds_mmd']
        }

    def compute_traditional_metrics(self, real_data, fake_data):
        """Compute traditional metrics (FID, KID, etc.)."""
        print("Calculating traditional metrics...")

        # Resize for InceptionV3
        real_resized = tf.image.resize(np.repeat(real_data, 3, axis=3), [75, 75])
        fake_resized = tf.image.resize(np.repeat(fake_data, 3, axis=3), [75, 75])

        # Extract features
        f_extract_iv3 = get_inception(shape=(75, 75))
        act_train_iv3 = f_extract_iv3.predict(real_resized, verbose=0)
        act_gen_iv3 = f_extract_iv3.predict(fake_resized, verbose=0)

        f_extract_RC = get_classifier('Reservoir_classifier.h5')
        act_train_rc = f_extract_RC.predict(real_data, verbose=0)
        act_gen_rc = f_extract_RC.predict(fake_data, verbose=0)

        # Calculate metrics
        fid_10k = frechet_distance(act_train_iv3, act_gen_iv3)
        fid_500 = frechet_distance(act_train_iv3[:500], act_gen_iv3[:500])

        frd_10k = frechet_distance(act_train_rc, act_gen_rc)
        frd_500 = frechet_distance(act_train_rc[:500], act_gen_rc[:500])

        kid_10k = kernel_distance(act_train_iv3, act_gen_iv3, num_blocks=50, max_block_size=500)
        kid_500 = kernel_distance(act_train_iv3[:500], act_gen_iv3[:500], num_blocks=50, max_block_size=500)

        krd_10k = kernel_distance(act_train_rc, act_gen_rc, num_blocks=50, max_block_size=500)
        krd_500 = kernel_distance(act_train_rc[:500], act_gen_rc[:500], num_blocks=50, max_block_size=500)

        return {
            'FID_10k': fid_10k, 'FID_500': fid_500,
            'FRD_10k': frd_10k, 'FRD_500': frd_500,
            'KID_10k': kid_10k, 'KID_500': kid_500,
            'KRD_10k': krd_10k, 'KRD_500': krd_500
        }

    def save_metrics_to_file(self, epoch, traditional_metrics, static_metrics):
        """Save metrics to text file."""
        with open(self.log_file, 'a') as f:
            f.write(f"{epoch}\t"
                    f"{traditional_metrics['FID_10k']:.4f}\t"
                    f"{traditional_metrics['FRD_10k']:.4f}\t"
                    f"{traditional_metrics['KID_10k']:.4f}\t"
                    f"{traditional_metrics['KRD_10k']:.4f}\t"
                    f"{traditional_metrics['FID_500']:.4f}\t"
                    f"{traditional_metrics['FRD_500']:.4f}\t"
                    f"{traditional_metrics['KID_500']:.4f}\t"
                    f"{traditional_metrics['KRD_500']:.4f}\t"
                    f"{static_metrics['Variogram_MSE']:.4f}\t"
                    f"{static_metrics['Connectivity_MSE']:.4f}\t"
                    f"{static_metrics['Histogram_KL']:.4f}\t"
                    f"{static_metrics['PCA_Correlation']:.4f}\t"
                    f"{static_metrics['MDS_MMD']:.4f}\n")

    def display_metrics(self, epoch, traditional_metrics, static_metrics):
        """Display metrics in console."""
        output = (
            f"\nEpoch {epoch} - METRICS:\n"
            f"{'=' * 40}\n"
            f"Traditional Metrics:\n"
            f"  FID(10K): {traditional_metrics['FID_10k']:.2f}\n"
            f"  FID(500): {traditional_metrics['FID_500']:.2f}\n"
            f"  KID(10K): {traditional_metrics['KID_10k']:.4f}\n"
            f"  KID(500): {traditional_metrics['KID_500']:.4f}\n"
            f"  FRD(10K): {traditional_metrics['FRD_10k']:.2f}\n"
            f"  FRD(500): {traditional_metrics['FRD_500']:.2f}\n"
            f"  KRD(10K): {traditional_metrics['KRD_10k']:.2f}\n"
            f"  KRD(500): {traditional_metrics['KRD_500']:.2f}\n\n"
            f"Static Geostatistical Metrics:\n"
            f"  Variogram MSE: {static_metrics['Variogram_MSE']:.6f}\n"
            f"  Connectivity MSE: {static_metrics['Connectivity_MSE']:.6f}\n"
            f"  Histogram KL: {static_metrics['Histogram_KL']:.6f}\n"
            f"  PCA Correlation: {static_metrics['PCA_Correlation']:.6f}\n"
            f"  MDS MMD: {static_metrics['MDS_MMD']:.6f}\n"
            f"{'=' * 40}"
        )
        print(output)

    def save_numpy_files(self):
        """Save metrics to numpy files."""
        # Ensure directory exists
        os.makedirs('training_outputs', exist_ok=True)

        # Save traditional metrics
        for key, values in self.metrics.items():
            np.save(f'training_outputs/{key}.npy', values)

        # Save static metrics
        for key, values in self.static_metrics.items():
            np.save(f'training_outputs/{key}.npy', values)


def lr_scheduler(epoch, lr):
    if epoch % 10 == 0 and epoch != 0:
        return lr * 0.9
    return lr


# Define callbacks
lr_callback = tf.keras.callbacks.LearningRateScheduler(lr_scheduler)
enhanced_metric_callback = EnhancedMetricCallback(vae, x_test, metric_interval=metric_interval)
distribution_callback = DistributionPlotCallback(vae, x_test, plot_interval=10)

# Start timing
start_time = time.time()

# Compile and train VAE
optimizer = keras.optimizers.Adam(
    learning_rate=lr,
    beta_1=0.9,
    beta_2=0.999,
    epsilon=1e-07
)

vae.compile(optimizer=optimizer)

reduce_lr_callback = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-6,
    verbose=1
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=20,
    min_delta=0.0005,
    restore_best_weights=True,
    verbose=1
)

history = vae.fit(
    x_train, x_train,  # Autoencoder: input = target
    epochs=epochs,
    batch_size=batch_size,
    validation_data=(x_test, x_test),
    callbacks=[
        LivePlotCallback(vae, x_test, num_images=5),
        enhanced_metric_callback,
        lr_callback,
        reduce_lr_callback,
        loss_history_callback,
        distribution_callback,
        early_stopping
    ],
    verbose=1
)

plt.ioff()  # Disable interactive mode at the end
plt.show()

# After training ends
end_time = time.time()
execution_time = end_time - start_time


def save_execution_time(filename, execution_time):
    """Save execution time in readable format."""
    with open(filename, 'w') as f:
        f.write(f"=== Execution Time ===\n")
        f.write(f"Total: {execution_time:.2f} seconds\n")
        f.write(f"Total: {execution_time / 60:.2f} minutes\n")
        f.write(f"Total: {execution_time / 3600:.2f} hours\n")
        f.write(f"\nSettings:\n")
        f.write(f"- Batch size: {batch_size}\n")
        f.write(f"- Epochs: {epochs}\n")
        f.write(f"- Latent dim: {latent_dim}\n")
        f.write(f"- Learning rate: {lr}\n")
        f.write(f"- Beta (KL weight): {beta}\n")


def save_metrics_to_file(filename, history):
    """Save training metrics to file."""
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    recon_loss = history.history.get('reconstruction_loss', [0] * len(loss))
    val_recon_loss = history.history.get('val_reconstruction_loss', [0] * len(loss))
    kl_loss = history.history.get('kl_loss', [0] * len(loss))
    val_kl_loss = history.history.get('val_kl_loss', [0] * len(loss))

    with open(filename, 'w') as f:
        f.write("Epoch\tLoss\tVal_Loss\tRecon_Loss\tVal_Recon_Loss\tKL_Loss\tVal_KL_Loss\n")
        for i in range(len(loss)):
            f.write(f"{i + 1}\t{loss[i]:.6f}\t{val_loss[i]:.6f}\t"
                    f"{recon_loss[i]:.6f}\t{val_recon_loss[i]:.6f}\t"
                    f"{kl_loss[i]:.6f}\t{val_kl_loss[i]:.6f}\n")

    # Create and save plot with HIGH RESOLUTION
    figsize = (10 * HIGH_RES_CONFIG['figsize_multiplier'],
               6 * HIGH_RES_CONFIG['figsize_multiplier'])

    plt.figure(figsize=figsize, dpi=HIGH_RES_CONFIG['dpi'])

    plt.rcParams.update({
        'font.size': HIGH_RES_CONFIG['font_size'],
        'axes.titlesize': HIGH_RES_CONFIG['title_font_size'],
        'axes.labelsize': HIGH_RES_CONFIG['font_size'],
        'xtick.labelsize': HIGH_RES_CONFIG['font_size'] - 2,
        'ytick.labelsize': HIGH_RES_CONFIG['font_size'] - 2,
        'legend.fontsize': HIGH_RES_CONFIG['font_size'] - 1
    })

    epochs_range = range(1, len(loss) + 1)

    plt.plot(epochs_range, loss, label='Training Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.plot(epochs_range, val_loss, label='Validation Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.xlabel('Epochs', fontweight='bold')
    plt.ylabel('Loss', fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.title('Training and Validation Loss', fontsize=HIGH_RES_CONFIG['title_font_size'], fontweight='bold')

    save_figure_multiple_formats("training_outputs/training_metrics",
                                 dpi=HIGH_RES_CONFIG['dpi'],
                                 bbox_inches='tight',
                                 facecolor='white',
                                 edgecolor='none')
    plt.show()


def plot_losses(recon_losses, kl_losses, val_recon_losses, val_kl_losses):
    """Plot reconstruction and KL losses with HIGH RESOLUTION."""
    figsize = (14 * HIGH_RES_CONFIG['figsize_multiplier'],
               6 * HIGH_RES_CONFIG['figsize_multiplier'])

    plt.figure(figsize=figsize, dpi=HIGH_RES_CONFIG['dpi'])

    # Configurar fonte
    plt.rcParams.update({
        'font.size': HIGH_RES_CONFIG['font_size'],
        'axes.titlesize': HIGH_RES_CONFIG['title_font_size'],
        'axes.labelsize': HIGH_RES_CONFIG['font_size'],
        'xtick.labelsize': HIGH_RES_CONFIG['font_size'] - 2,
        'ytick.labelsize': HIGH_RES_CONFIG['font_size'] - 2,
        'legend.fontsize': HIGH_RES_CONFIG['font_size'] - 1
    })

    epochs_range = range(1, len(recon_losses) + 1)

    # Plot reconstruction loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, recon_losses, label='Training Recon Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.plot(epochs_range, val_recon_losses, label='Validation Recon Loss',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.xlabel('Epochs', fontweight='bold')
    plt.ylabel('Loss', fontweight='bold')
    plt.title('Reconstruction Loss', fontsize=HIGH_RES_CONFIG['title_font_size'], fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')

    save_figure_multiple_formats("training_outputs/reconstruction_loss",
                                 dpi=HIGH_RES_CONFIG['dpi'],
                                 bbox_inches='tight',
                                 facecolor='white',
                                 edgecolor='none')

    # Plot KL loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, kl_losses, label='Training KL Loss', color='orange',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.plot(epochs_range, val_kl_losses, label='Validation KL Loss', color='red',
             linewidth=HIGH_RES_CONFIG['line_width'])
    plt.xlabel('Epochs', fontweight='bold')
    plt.ylabel('Loss', fontweight='bold')
    plt.title('KL Loss', fontsize=HIGH_RES_CONFIG['title_font_size'], fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')

    save_figure_multiple_formats("training_outputs/kl_loss",
                                 dpi=HIGH_RES_CONFIG['dpi'],
                                 bbox_inches='tight',
                                 facecolor='white',
                                 edgecolor='none')

    plt.tight_layout()

    save_figure_multiple_formats("training_outputs/losses_combined",
                                 dpi=HIGH_RES_CONFIG['dpi'],
                                 bbox_inches='tight',
                                 facecolor='white',
                                 edgecolor='none')
    plt.show()


def save_losses_to_file(filename, recon_losses, kl_losses, val_recon_losses, val_kl_losses):
    """Save losses to file."""
    with open(filename, 'w') as f:
        f.write("Epoch\tTrain_Recon_Loss\tTrain_KL_Loss\tVal_Recon_Loss\tVal_KL_Loss\n")
        for epoch, (recon_loss, kl_loss, val_recon, val_kl) in enumerate(
                zip(recon_losses, kl_losses, val_recon_losses, val_kl_losses)):
            f.write(f"{epoch + 1}\t{recon_loss:.6f}\t{kl_loss:.6f}\t{val_recon:.6f}\t{val_kl:.6f}\n")


# Create output directory
os.makedirs('training_outputs', exist_ok=True)

# Save execution time
save_execution_time("training_outputs/execution_time.txt", execution_time)
print(f"\n[INFO] Total execution time: {execution_time / 3600:.2f} hours")

# Plot losses
plot_losses(loss_history_callback.recon_losses, loss_history_callback.kl_losses,
            loss_history_callback.val_recon_losses, loss_history_callback.val_kl_losses)

# Save losses
save_losses_to_file("training_outputs/loss_history.txt",
                    loss_history_callback.recon_losses,
                    loss_history_callback.kl_losses,
                    loss_history_callback.val_recon_losses,
                    loss_history_callback.val_kl_losses)

# Save metrics
save_metrics_to_file("training_outputs/training_metrics.txt", history)

# Save model weights
encoder.save_weights('training_outputs/encoder_weights.h5')
decoder.save_weights('training_outputs/decoder_weights.h5')

# Save entire models
encoder.save('training_outputs/encoder_model.h5')
decoder.save('training_outputs/decoder_model.h5')

# ==============================================
# FINAL ANALYSIS AFTER TRAINING
# ==============================================

# 1. Generate final samples for analysis
test_samples = x_test[:5]
_, _, z = vae.encoder.predict(test_samples, verbose=0)
reconstructions = vae.decoder.predict(z, verbose=0)
latent_samples = analyze_latent_space(vae.encoder, x_test, num_samples=1000)

# 2. Plot final distributions with HIGH RESOLUTION
plot_histograms_and_densities(test_samples, reconstructions, latent_samples)

# 3. Additional plot: Multivariate distribution in latent space (2D projection) with HIGH RESOLUTION
figsize = (12 * HIGH_RES_CONFIG['figsize_multiplier'],
           6 * HIGH_RES_CONFIG['figsize_multiplier'])

plt.figure(figsize=figsize, dpi=HIGH_RES_CONFIG['dpi'])

plt.rcParams.update({
    'font.size': HIGH_RES_CONFIG['font_size'],
    'axes.titlesize': HIGH_RES_CONFIG['title_font_size'],
    'axes.labelsize': HIGH_RES_CONFIG['font_size'],
    'xtick.labelsize': HIGH_RES_CONFIG['font_size'] - 2,
    'ytick.labelsize': HIGH_RES_CONFIG['font_size'] - 2
})

z_samples = vae.encoder.predict(x_test[:1000], verbose=0)[2]  # Get only z

# Project to 2D using PCA for visualization
pca = PCA(n_components=2)
z_2d = pca.fit_transform(z_samples)

plt.scatter(z_2d[:, 0], z_2d[:, 1], alpha=0.5, s=HIGH_RES_CONFIG['marker_size'])
plt.title('2D Projection of Latent Space (PCA)',
          fontsize=HIGH_RES_CONFIG['title_font_size'], fontweight='bold')
plt.xlabel('PCA Component 1', fontweight='bold')
plt.ylabel('PCA Component 2', fontweight='bold')
plt.grid(True, alpha=0.3, linestyle='--')

save_figure_multiple_formats("training_outputs/latent_space_2d",
                             dpi=HIGH_RES_CONFIG['dpi'],
                             bbox_inches='tight',
                             facecolor='white',
                             edgecolor='none')
plt.close()


# 4. Plot static metrics comparison with HIGH RESOLUTION
def plot_static_metrics_comparison(real_data, vae_model, save_path_base=None):
    """Plot comprehensive static metrics comparison with HIGH RESOLUTION."""
    # Generate synthetic data
    n_samples = min(500, len(real_data))
    noise = np.random.normal(0, 1, (n_samples, latent_dim))
    fake_data = vae_model.decoder.predict(noise, verbose=0)

    # Calculate metrics
    metrics = StaticMetrics.compute_all_metrics(real_data[:n_samples], fake_data)

    # Create figure with HIGH RESOLUTION
    figsize = (18 * HIGH_RES_CONFIG['figsize_multiplier'],
               12 * HIGH_RES_CONFIG['figsize_multiplier'])

    fig, axes = plt.subplots(2, 3, figsize=figsize, dpi=HIGH_RES_CONFIG['dpi'])
    fig.suptitle('Static Geostatistical Metrics Comparison',
                 fontsize=HIGH_RES_CONFIG['title_font_size'] + 4,
                 fontweight='bold', y=1.02)

    # Configurar fonte para todos os subplots
    for ax in axes.flat:
        ax.tick_params(labelsize=HIGH_RES_CONFIG['font_size'] - 2)
        ax.xaxis.label.set_size(HIGH_RES_CONFIG['font_size'])
        ax.yaxis.label.set_size(HIGH_RES_CONFIG['font_size'])
        ax.title.set_size(HIGH_RES_CONFIG['title_font_size'])

    # 1. Variograms
    ax = axes[0, 0]
    lags = metrics['variogram_lags']
    ax.plot(lags, metrics['variogram_real'], 'b-',
            linewidth=HIGH_RES_CONFIG['line_width'], label='Real')
    ax.plot(lags, metrics['variogram_fake'], 'r--',
            linewidth=HIGH_RES_CONFIG['line_width'], label='Generated')
    ax.set_xlabel('Lag Distance', fontweight='bold')
    ax.set_ylabel('Variogram', fontweight='bold')
    ax.set_title(f'Variogram (MSE: {metrics["variogram_mse"]:.4f})', fontweight='bold')
    ax.legend(fontsize=HIGH_RES_CONFIG['font_size'] - 1)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 2. Connectivity functions
    ax = axes[0, 1]
    ax.plot(lags, metrics['connectivity_real'], 'b-',
            linewidth=HIGH_RES_CONFIG['line_width'], label='Real')
    ax.plot(lags, metrics['connectivity_fake'], 'r--',
            linewidth=HIGH_RES_CONFIG['line_width'], label='Generated')
    ax.set_xlabel('Lag Distance', fontweight='bold')
    ax.set_ylabel('Connectivity', fontweight='bold')
    ax.set_title(f'Connectivity Function (MSE: {metrics["connectivity_mse"]:.4f})', fontweight='bold')
    ax.legend(fontsize=HIGH_RES_CONFIG['font_size'] - 1)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 3. Histograms
    ax = axes[0, 2]
    bin_centers = (metrics['hist_bin_edges'][:-1] + metrics['hist_bin_edges'][1:]) / 2
    bar_width = bin_centers[1] - bin_centers[0] if len(bin_centers) > 1 else 0.1

    ax.bar(bin_centers, metrics['hist_real'], width=bar_width,
           alpha=0.6, label='Real', color='blue', edgecolor='black', linewidth=0.5)
    ax.plot(bin_centers, metrics['hist_fake'], 'r-',
            linewidth=HIGH_RES_CONFIG['line_width'], label='Generated')
    ax.set_xlabel('Value', fontweight='bold')
    ax.set_ylabel('Density', fontweight='bold')
    ax.set_title(f'Histogram (KL: {metrics["hist_kl"]:.4f})', fontweight='bold')
    ax.legend(fontsize=HIGH_RES_CONFIG['font_size'] - 1)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 4. PCA
    ax = axes[1, 0]
    ax.scatter(metrics['pca_real'][:, 0], metrics['pca_real'][:, 1],
               alpha=0.6, label='Real', s=HIGH_RES_CONFIG['marker_size'],
               color='blue', edgecolor='black', linewidth=0.5)
    ax.scatter(metrics['pca_fake'][:, 0], metrics['pca_fake'][:, 1],
               alpha=0.6, label='Generated', s=HIGH_RES_CONFIG['marker_size'],
               color='red', edgecolor='black', linewidth=0.5)
    ax.set_xlabel('PC1', fontweight='bold')
    ax.set_ylabel('PC2', fontweight='bold')
    ax.set_title(f'PCA (Correlation: {metrics["pca_correlation"]:.4f})', fontweight='bold')
    ax.legend(fontsize=HIGH_RES_CONFIG['font_size'] - 1)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 5. MDS
    ax = axes[1, 1]
    ax.scatter(metrics['mds_real'][:, 0], metrics['mds_real'][:, 1],
               alpha=0.6, label='Real', s=HIGH_RES_CONFIG['marker_size'],
               color='blue', edgecolor='black', linewidth=0.5)
    ax.scatter(metrics['mds_fake'][:, 0], metrics['mds_fake'][:, 1],
               alpha=0.6, label='Generated', s=HIGH_RES_CONFIG['marker_size'],
               color='red', edgecolor='black', linewidth=0.5)
    ax.set_xlabel('MDS Dimension 1', fontweight='bold')
    ax.set_ylabel('MDS Dimension 2', fontweight='bold')
    ax.set_title(f'MDS (MMD: {metrics["mds_mmd"]:.4f})', fontweight='bold')
    ax.legend(fontsize=HIGH_RES_CONFIG['font_size'] - 1)
    ax.grid(True, alpha=0.3, linestyle='--')

    # 6. PCA explained variance
    ax = axes[1, 2]
    n_components = min(20, len(metrics['pca_var_ratio']))
    components = np.arange(1, n_components + 1)
    ax.plot(components, metrics['pca_var_ratio'][:n_components],
            'b-', linewidth=HIGH_RES_CONFIG['line_width'], label='Combined PCA')
    ax.set_xlabel('Principal Component', fontweight='bold')
    ax.set_ylabel('Explained Variance Ratio', fontweight='bold')
    ax.set_title('PCA Explained Variance', fontweight='bold')
    ax.legend(fontsize=HIGH_RES_CONFIG['font_size'] - 1)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust for suptitle

    if save_path_base:

        save_figure_multiple_formats(save_path_base,
                                     dpi=HIGH_RES_CONFIG['dpi'],
                                     bbox_inches='tight',
                                     facecolor='white',
                                     edgecolor='none')
    else:
        plt.show()

    return metrics


# Generate static metrics comparison plot with HIGH RESOLUTION
static_metrics_results = plot_static_metrics_comparison(
    x_test, vae, save_path_base='training_outputs/static_metrics_comparison'
)

# 5. Save distribution data for later analysis
dist_data = {
    'original': test_samples.flatten(),
    'reconstructed': reconstructions.flatten(),
    'latent': latent_samples
}

with open('training_outputs/distribution_data.pkl', 'wb') as f:
    pickle.dump(dist_data, f)

print("\n" + "=" * 60)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)
