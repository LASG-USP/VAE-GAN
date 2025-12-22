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
from sklearn.metrics import pairwise_kernels

# Clear TensorFlow session
tf.keras.backend.clear_session()

# Configuration parameters
zdim = 512
epochs = 200
metric_interval = 20
batch_size = 256
lr = 0.001
beta = 0.05
d_reg = 5
name = '3facies_2d_80k'

# Configuração de resolução aumentada
HIGH_RES_CONFIG = {
    'dpi': 300,
    'figsize_multiplier': 1.5,
    'font_size': 12,
    'title_font_size': 14,
    'line_width': 2.5,
    'marker_size': 80,
    'hist_bins':  150,
    'save_formats': ['png', 'svg']
}

# Load dataset
if name == '3facies_2d_80k':
    X_train = np.load('datasets/Three_facies_2d.npy').astype('float')

# Dataset shape
ni = X_train.shape[1]
nj = X_train.shape[2]
nz = X_train.shape[3]

# Split data
train_size = int(0.8 * len(X_train))
x_train = X_train[:train_size]
x_test = X_train[train_size:]

latent_dim = zdim


class StaticMetrics:
    """Class for calculating static geostatistical metrics."""

    @staticmethod
    def variogram_2d(data, lag_distances=None, max_lag=None):
        """Calculate 2D variogram."""
        if len(data.shape) == 4:
            data = data[..., 0]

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
                    if j + lag < width:
                        for sample in range(n_samples):
                            diff = data[sample, i, j] - data[sample, i, j + lag]
                            variogram[k] += diff ** 2
                            counts[k] += 1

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

        # Calculate MMD with kernel RBF
        def rbf_kernel(X, Y, gamma=None):
            if gamma is None:
                gamma = 1.0 / X.shape[1]

            XX = np.sum(X ** 2, axis=1)[:, np.newaxis]
            YY = np.sum(Y ** 2, axis=1)[:, np.newaxis]
            XY = np.dot(X, Y.T)

            distances = XX + YY.T - 2 * XY
            return np.exp(-gamma * distances)

        # Calculate MMD
        K_XX = rbf_kernel(real_mds, real_mds, gamma)
        K_YY = rbf_kernel(fake_mds, fake_mds, gamma)
        K_XY = rbf_kernel(real_mds, fake_mds, gamma)

        mmd_squared = (K_XX.mean() + K_YY.mean() - 2 * K_XY.mean())
        mmd = np.sqrt(max(mmd_squared, 0))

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


class EnhancedMetricCallback(tf.keras.callbacks.Callback):
    def __init__(self, vae_model, x_test, metric_interval=10, log_file='training_metrics.txt'):
        super().__init__()
        self.vae_model = vae_model
        self.x_test = x_test
        self.metric_interval = metric_interval
        self.log_file = log_file

        # Traditional metrics
        self.metrics = {
            'FID_10k': [], 'FRD_10k': [], 'KID_10k': [], 'KRD_10k': [],
            'FID_500': [], 'FRD_500': [], 'KID_500': [], 'KRD_500': []
        }

        # Static metrics
        self.static_metrics = {
            'Variogram_MSE': [],
            'Connectivity_MSE': [],
            'Histogram_KL': [],
            'PCA_Correlation': [],
            'MDS_MMD': []
        }

        # Create log file
        with open(self.log_file, 'w') as f:
            f.write("Epoch\tFID_10k\tFRD_10k\tKID_10k\tKRD_10k\tFID_500\tFRD_500\tKID_500\tKRD_500\t"
                    "Variogram_MSE\tConnectivity_MSE\tHistogram_KL\tPCA_Correlation\tMDS_MMD\n")

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.metric_interval == 0:
            print(f'\n{"=" * 60}')
            print(f'Computing metrics at epoch {epoch + 1}')
            print(f'{"=" * 60}')

            # Generate synthetic data
            size = min(1000, self.x_test.shape[0])
            noise = np.random.normal(0, 1, (size, latent_dim))
            X_pred = self.vae_model.decoder.predict(noise, verbose=0, batch_size=32)

            # Compute static metrics
            static_results = self.compute_static_metrics(self.x_test[:size], X_pred[:size])

            # Compute traditional metrics
            traditional_results = {
                'FID_10k': 0, 'FRD_10k': 0, 'KID_10k': 0, 'KRD_10k': 0,
                'FID_500': 0, 'FRD_500': 0, 'KID_500': 0, 'KRD_500': 0
            }

            # Update metrics
            for key in self.metrics:
                self.metrics[key].append(traditional_results[key])

            for key in self.static_metrics:
                self.static_metrics[key].append(static_results[key])

            # Save and display
            self.save_metrics_to_file(epoch + 1, traditional_results, static_results)
            self.display_metrics(epoch + 1, traditional_results, static_results)
            self.save_numpy_files()

    def compute_static_metrics(self, real_data, fake_data):
        """Compute static geostatistical metrics."""
        print("Calculating static metrics...")

        n_samples = min(500, len(real_data), len(fake_data))
        real_subset = real_data[:n_samples]
        fake_subset = fake_data[:n_samples]

        metrics = StaticMetrics.compute_all_metrics(real_subset, fake_subset, threshold=0.5, max_lag=25)

        return {
            'Variogram_MSE': metrics['variogram_mse'],
            'Connectivity_MSE': metrics['connectivity_mse'],
            'Histogram_KL': metrics['hist_kl'],
            'PCA_Correlation': metrics['pca_correlation'],
            'MDS_MMD': metrics['mds_mmd']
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
            f"{'=' * 50}\n"
            f"Static Geostatistical Metrics:\n"
            f"  Variogram MSE: {static_metrics['Variogram_MSE']:.6f}\n"
            f"  Connectivity MSE: {static_metrics['Connectivity_MSE']:.6f}\n"
            f"  Histogram KL: {static_metrics['Histogram_KL']:.6f}\n"
            f"  PCA Correlation: {static_metrics['PCA_Correlation']:.6f}\n"
            f"  MDS MMD: {static_metrics['MDS_MMD']:.6f}\n"
            f"{'=' * 50}"
        )
        print(output)

    def save_numpy_files(self):
        """Save metrics to numpy files."""
        os.makedirs('training_outputs', exist_ok=True)

        for key, values in self.metrics.items():
            np.save(f'training_outputs/{key}.npy', values)

        for key, values in self.static_metrics.items():
            np.save(f'training_outputs/{key}.npy', values)



def save_figure_multiple_formats(fig, base_filename, dpi=300, formats=None):
    if formats is None:
        formats = HIGH_RES_CONFIG['save_formats']

    saved_files = []
    for fmt in formats:
        filename = f"{base_filename}.{fmt}"
        if fmt == 'png':
            fig.savefig(filename, dpi=dpi, bbox_inches='tight', facecolor='white', edgecolor='none')
        elif fmt == 'svg':
            fig.savefig(filename, format='svg', bbox_inches='tight', facecolor='white', edgecolor='none')
        saved_files.append(filename)

    return saved_files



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


def build_decoder(latent_dim):
    latent_inputs = keras.Input(shape=(latent_dim,))
    x = layers.Dense(6 * 6 * 256)(latent_inputs)
    x = LeakyReLU(alpha=0.2)(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Reshape((6, 6, 256))(x)

    x = layers.Conv2DTranspose(128, 3, strides=2, padding="same")(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same")(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = layers.BatchNormalization()(x)

    x = layers.Conv2DTranspose(32, 3, strides=2, padding="same")(x)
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

        reconstruction_loss = tf.reduce_mean(keras.losses.mean_squared_error(x, reconstructed))
        kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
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
            z_mean, z_log_var, z = self.encoder(x, training=True)
            reconstructed = self.decoder(z, training=True)

            reconstruction_loss = tf.reduce_mean(keras.losses.mean_squared_error(x, reconstructed))
            kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            total_loss = reconstruction_loss + beta * kl_loss

        trainable_vars = self.trainable_variables
        gradients = tape.gradient(total_loss, trainable_vars)
        gradients = [tf.clip_by_norm(g, 1.0) for g in gradients]
        self.optimizer.apply_gradients(zip(gradients, trainable_vars))

        return {"loss": total_loss, "reconstruction_loss": reconstruction_loss, "kl_loss": kl_loss}

    def test_step(self, data):
        if isinstance(data, tuple):
            x = data[0]
        else:
            x = data

        z_mean, z_log_var, z = self.encoder(x, training=False)
        reconstructed = self.decoder(z, training=False)

        reconstruction_loss = tf.reduce_mean(keras.losses.mean_squared_error(x, reconstructed))
        kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
        total_loss = reconstruction_loss + beta * kl_loss

        return {"loss": total_loss, "reconstruction_loss": reconstruction_loss, "kl_loss": kl_loss}



# Initialize models
encoder = build_encoder((ni, nj, nz), latent_dim)
decoder = build_decoder(latent_dim)
vae = VAE(encoder, decoder)

# Callbacks
optimizer = keras.optimizers.Adam(learning_rate=lr, beta_1=0.9, beta_2=0.999, epsilon=1e-07)
vae.compile(optimizer=optimizer)

enhanced_metric_callback = EnhancedMetricCallback(vae, x_test, metric_interval=metric_interval)

reduce_lr_callback = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=20, min_delta=0.0005, restore_best_weights=True, verbose=1
)

# Train the model
print(f"\n{'=' * 60}")
print("STARTING TRAINING WITH METRICS")
print("=" * 60)
print(f"Dataset: {name}")
print(f"Training samples: {len(x_train)}")
print(f"Test samples: {len(x_test)}")
print(f"Image shape: {ni}x{nj}x{nz}")
print(f"Latent dimension: {latent_dim}")
print(f"Metrics will be computed every {metric_interval} epochs")
print("=" * 60)

history = vae.fit(
    x_train, x_train,
    epochs=epochs,
    batch_size=batch_size,
    validation_data=(x_test, x_test),
    callbacks=[enhanced_metric_callback, reduce_lr_callback, early_stopping],
    verbose=1
)


# Create output directory
os.makedirs('training_outputs', exist_ok=True)

# Save models
encoder.save_weights('training_outputs/encoder_weights.h5')
decoder.save_weights('training_outputs/decoder_weights.h5')
encoder.save('training_outputs/encoder_model.h5')
decoder.save('training_outputs/decoder_model.h5')

# Final analysis with metrics
print(f"\n{'=' * 60}")
print("FINAL ANALYSIS WITH METRICS")
print("=" * 60)

# Generate final samples
size = min(500, len(x_test))
noise = np.random.normal(0, 1, (size, latent_dim))
fake_data = vae.decoder.predict(noise, verbose=0)

# Compute final metrics
final_metrics = StaticMetrics.compute_all_metrics(x_test[:size], fake_data)

print(f"\nFINAL METRICS:")
print(f"  Variogram MSE: {final_metrics['variogram_mse']:.6f}")
print(f"  Connectivity MSE: {final_metrics['connectivity_mse']:.6f}")
print(f"  Histogram KL: {final_metrics['hist_kl']:.6f}")
print(f"  PCA Correlation: {final_metrics['pca_correlation']:.6f}")
print(f"  MDS MMD: {final_metrics['mds_mmd']:.6f}")

# Save final metrics
np.save('training_outputs/final_metrics.npy', final_metrics)




def plot_metrics_comparison(metrics_dict, save_path='training_outputs/metrics_comparison'):
    """Plot comparison of all metrics."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Static Metrics Comparison', fontsize=16, fontweight='bold')

    # 1. Variograms
    ax = axes[0, 0]
    lags = metrics_dict['variogram_lags']
    ax.plot(lags, metrics_dict['variogram_real'], 'b-', linewidth=2, label='Real')
    ax.plot(lags, metrics_dict['variogram_fake'], 'r--', linewidth=2, label='Generated')
    ax.set_xlabel('Lag Distance')
    ax.set_ylabel('Variogram')
    ax.set_title(f'Variogram (MSE: {metrics_dict["variogram_mse"]:.4f})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 2. Connectivity
    ax = axes[0, 1]
    ax.plot(lags, metrics_dict['connectivity_real'], 'b-', linewidth=2, label='Real')
    ax.plot(lags, metrics_dict['connectivity_fake'], 'r--', linewidth=2, label='Generated')
    ax.set_xlabel('Lag Distance')
    ax.set_ylabel('Connectivity')
    ax.set_title(f'Connectivity (MSE: {metrics_dict["connectivity_mse"]:.4f})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 3. Histograms
    ax = axes[0, 2]
    bin_centers = (metrics_dict['hist_bin_edges'][:-1] + metrics_dict['hist_bin_edges'][1:]) / 2
    bar_width = bin_centers[1] - bin_centers[0] if len(bin_centers) > 1 else 0.1
    ax.bar(bin_centers, metrics_dict['hist_real'], width=bar_width,
           alpha=0.6, label='Real', color='blue', edgecolor='black')
    ax.plot(bin_centers, metrics_dict['hist_fake'], 'r-', linewidth=2, label='Generated')
    ax.set_xlabel('Value')
    ax.set_ylabel('Density')
    ax.set_title(f'Histogram (KL: {metrics_dict["hist_kl"]:.4f})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 4. PCA
    ax = axes[1, 0]
    ax.scatter(metrics_dict['pca_real'][:, 0], metrics_dict['pca_real'][:, 1],
               alpha=0.6, label='Real', s=30, color='blue', edgecolor='black')
    ax.scatter(metrics_dict['pca_fake'][:, 0], metrics_dict['pca_fake'][:, 1],
               alpha=0.6, label='Generated', s=30, color='red', edgecolor='black')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title(f'PCA (Correlation: {metrics_dict["pca_correlation"]:.4f})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 5. MDS
    ax = axes[1, 1]
    ax.scatter(metrics_dict['mds_real'][:, 0], metrics_dict['mds_real'][:, 1],
               alpha=0.6, label='Real', s=30, color='blue', edgecolor='black')
    ax.scatter(metrics_dict['mds_fake'][:, 0], metrics_dict['mds_fake'][:, 1],
               alpha=0.6, label='Generated', s=30, color='red', edgecolor='black')
    ax.set_xlabel('MDS Dimension 1')
    ax.set_ylabel('MDS Dimension 2')
    ax.set_title(f'MDS (MMD: {metrics_dict["mds_mmd"]:.4f})')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 6. Summary metrics
    ax = axes[1, 2]
    summary_metrics = ['Variogram\nMSE', 'Connectivity\nMSE', 'Histogram\nKL', 'PCA\nCorrelation', 'MDS\nMMD']
    summary_values = [
        metrics_dict['variogram_mse'],
        metrics_dict['connectivity_mse'],
        metrics_dict['hist_kl'],
        metrics_dict['pca_correlation'],
        metrics_dict['mds_mmd']
    ]
    colors = ['blue', 'green', 'orange', 'red', 'purple']
    bars = ax.bar(summary_metrics, summary_values, color=colors, alpha=0.7)
    ax.set_ylabel('Value')
    ax.set_title('Summary of Metrics')
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, val in zip(bars, summary_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                f'{val:.4f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()

    # Save figure
    saved_files = save_figure_multiple_formats(fig, save_path)
    plt.close(fig)

    return saved_files


# Plot final metrics comparison
saved_files = plot_metrics_comparison(final_metrics, 'training_outputs/final_metrics_comparison')
print(f"\nSaved metrics comparison plots: {len(saved_files)} files")

print(f"\n{'=' * 60}")
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)
