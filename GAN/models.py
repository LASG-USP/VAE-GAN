import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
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
from sklearn.decomposition import PCA
from sklearn.manifold import MDS
from scipy.spatial.distance import pdist, squareform, cdist
import gc
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import psutil
from scipy.stats import entropy

# Import custom metrics module (make sure metrics.py is in the same directory)
try:
    from metrics import *
except ImportError:
    print("Warning: metrics.py not found. Some metrics will not be available.")


    # Define placeholder functions if metrics.py is not available
    def frechet_distance(*args, **kwargs):
        return 0.0


    def kernel_distance(*args, **kwargs):
        return 0.0


# -----------------------------------------------------------------------------
# UTILITY FUNCTIONS
# -----------------------------------------------------------------------------

def get_classifier(filepath):
    """
    Load a pre-trained classifier for feature extraction.

    Parameters:
    -----------
    filepath : str
        Path to the saved Keras model file

    Returns:
    --------
    Model
        Feature extraction model
    """
    RC_full = tf.keras.models.load_model(filepath)
    # Extract features from the second-to-last layer
    f_extraction = Model(inputs=RC_full.input,
                         outputs=layers.GlobalAveragePooling2D()(RC_full.layers[-5].output))
    return f_extraction


def get_inception(shape):
    """
    Load InceptionV3 model for feature extraction.

    Parameters:
    -----------
    shape : tuple
        Input shape (height, width, channels)

    Returns:
    --------
    Model
        InceptionV3 feature extractor
    """
    # Load InceptionV3 without the classification head
    iv3 = InceptionV3(include_top=False, pooling='avg', input_shape=(shape[0], shape[1], 3))
    return iv3


def dense_block_gen(x, filters, size, type='FC'):
    """
    Dense block for generator architecture.

    Parameters:
    -----------
    x : tensor
        Input tensor
    filters : int
        Number of output filters/channels
    size : tuple
        Output spatial dimensions (height, width)
    type : str
        Type of dense block: 'FC' (fully connected) or 'AVG' (average pooling)

    Returns:
    --------
    tensor
        Output tensor
    """
    if type == 'FC':
        # Calculate required size for fully connected layer
        total_elements = size[0] * size[1] * filters
        x = layers.Dense(total_elements,
                         use_bias=True, kernel_initializer=RandomNormal(stddev=0.1))(x)
        x = layers.Reshape((size[0], size[1], filters))(x)
        x = layers.Activation('linear')(x)
    elif type == 'AVG':
        # Resize to shape (1, 1, filters) first
        if len(x.shape) == 2:  # If it's (batch_size, latent_dim)

            x = layers.Dense(filters,
                             kernel_initializer=RandomNormal(stddev=0.1))(x)
        x = layers.Reshape((1, 1, filters))(x)
        x = tf.image.resize(x, size=[size[0], size[1]], method='bilinear')
    return x


def up_block(x, filters, k_size, norm='batch_norm', redim=None):
    """
    Upsampling block for generator.

    Parameters:
    -----------
    x : tensor
        Input tensor
    filters : int
        Number of output filters
    k_size : tuple
        Kernel size (height, width)
    norm : str or None
        Normalization type: 'batch_norm' or None
    redim : tuple or None
        Target dimensions for resizing (height, width)

    Returns:
    --------
    tensor
        Output tensor
    """
    if redim is not None:
        x = tf.image.resize(x, size=(redim[0], redim[1]), method='bilinear')

    if norm == 'batch_norm':
        x = layers.Conv2D(filters, k_size, padding='same', use_bias=False,
                          kernel_initializer=RandomNormal(stddev=0.02))(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
    elif norm is None:
        x = layers.Conv2D(filters, k_size, padding='same',
                          use_bias=True, bias_initializer=constant(0.),
                          kernel_initializer=RandomNormal(stddev=0.02))(x)
    x = layers.ReLU()(x)
    return x


def down_block(x, filters, k_size, norm='batch_norm', redim=None):
    """
    Downsampling block for discriminator.

    Parameters:
    -----------
    x : tensor
        Input tensor
    filters : int
        Number of output filters
    k_size : tuple
        Kernel size (height, width)
    norm : str or None
        Normalization type: 'batch_norm', 'layer_norm', or None
    redim : tuple or str or None
        Target dimensions for resizing (height, width) or 'last' for global pooling

    Returns:
    --------
    tensor
        Output tensor
    """
    if norm == 'batch_norm':
        x = layers.Conv2D(filters, k_size, padding='same', use_bias=False,
                          kernel_initializer=RandomNormal(stddev=0.02))(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
    elif norm == 'layer_norm':
        x = layers.Conv2D(filters, k_size, padding='same',
                          use_bias=True, bias_initializer=constant(0.),
                          kernel_initializer=RandomNormal(stddev=0.02))(x)
        x = layers.LayerNormalization()(x)
    elif norm is None:
        x = layers.Conv2D(filters, k_size, padding='same',
                          use_bias=True, bias_initializer=constant(0.),
                          kernel_initializer=RandomNormal(stddev=0.02))(x)
    x = layers.LeakyReLU(0.2)(x)

    if redim is not None:
        if redim == 'last':
            x = layers.GlobalAveragePooling2D()(x)
        else:
            x = layers.AveragePooling2D((2, 2), strides=(2, 2), padding='same')(x)
    return x


# -----------------------------------------------------------------------------
# MEMORY OPTIMIZATION CLASS
# -----------------------------------------------------------------------------

class MemoryOptimizer:
    """
    Class for memory optimization during training.
    Provides utilities to monitor and manage memory usage.
    """

    @staticmethod
    def memory_usage():
        """
        Get current memory usage in MB.

        Returns:
        --------
        float
            Memory usage in megabytes
        """
        process = psutil.Process()
        return process.memory_info().rss / 1024 ** 2

    @staticmethod
    def clear_memory():
        """
        Clear TensorFlow and Python memory.
        Helps prevent memory leaks during long training sessions.
        """
        tf.keras.backend.clear_session()
        gc.collect()

    @staticmethod
    def batch_generator(data, batch_size):
        """
        Generator for batch processing to save memory.

        Parameters:
        -----------
        data : array
            Input data array
        batch_size : int
            Size of each batch

        Yields:
        -------
        array
            Batch of data
        """
        n_samples = len(data)
        for i in range(0, n_samples, batch_size):
            yield data[i:i + batch_size]

    @staticmethod
    def check_memory(threshold_mb=8000):
        """
        Check if memory usage exceeds threshold and clear if necessary.

        Parameters:
        -----------
        threshold_mb : float
            Memory threshold in megabytes

        Returns:
        --------
        bool
            True if memory was cleared, False otherwise
        """
        current_memory = MemoryOptimizer.memory_usage()
        if current_memory > threshold_mb:
            MemoryOptimizer.clear_memory()
            print(f"Memory cleared. Current usage: {current_memory:.2f} MB")
            return True
        return False


# -----------------------------------------------------------------------------
# STATIC METRICS CLASS
# -----------------------------------------------------------------------------

class StaticMetrics:
    """
    Class for calculating static geostatistical metrics.
    These metrics evaluate the quality of generated geological models.
    """

    @staticmethod
    def variogram_2d(data, lag_distances=None, max_lag=None):
        """
        Calculate 2D variogram for spatial correlation analysis.

        Parameters:
        -----------
        data : array
            Input data [batch, height, width, channels]
        lag_distances : array or None
            Specific lag distances to compute
        max_lag : int or None
            Maximum lag distance (if lag_distances not provided)

        Returns:
        --------
        tuple
            (lag_distances, variogram_values)
        """
        if len(data.shape) == 4:  # [batch, height, width, channels]
            data = data[..., 0]  # Use first channel

        n_samples, height, width = data.shape[:3]

        if lag_distances is None:
            if max_lag is None:
                max_lag = min(height, width) // 2
            lag_distances = np.arange(1, max_lag + 1)

        variogram = np.zeros(len(lag_distances))
        counts = np.zeros(len(lag_distances))

        # Calculate variogram for each lag distance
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

        # Normalize by counts
        variogram = variogram / (2 * counts)
        variogram[counts == 0] = 0

        return lag_distances, variogram

    @staticmethod
    def connectivity_function(data, threshold, lag_distances=None):
        """
        Calculate connectivity function for pore network analysis.

        Parameters:
        -----------
        data : array
            Input data [batch, height, width, channels]
        threshold : float
            Threshold for binarization
        lag_distances : array or None
            Specific lag distances to compute

        Returns:
        --------
        tuple
            (lag_distances, connectivity_values)
        """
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

        Parameters:
        -----------
        real_data : array
            Real data samples
        fake_data : array
            Generated data samples
        bins : int
            Number of histogram bins
        epsilon : float
            Small value to avoid division by zero

        Returns:
        --------
        tuple
            (kl_divergence, hist_real, hist_fake, bin_edges)
        """
        if len(real_data.shape) == 4:
            real_flat = real_data[..., 0].flatten()
            fake_flat = fake_data[..., 0].flatten()
        else:
            real_flat = real_data.flatten()
            fake_flat = fake_data.flatten()

        # Define bins based on combined range
        min_val = min(real_flat.min(), fake_flat.min())
        max_val = max(real_flat.max(), fake_flat.max())

        # Create histograms with fixed bins
        hist_real, bin_edges = np.histogram(real_flat, bins=bins, range=(min_val, max_val), density=True)
        hist_fake, _ = np.histogram(fake_flat, bins=bin_edges, density=True)

        # Add epsilon to avoid zeros
        hist_real = hist_real + epsilon
        hist_fake = hist_fake + epsilon

        # Normalize to sum = 1
        hist_real = hist_real / hist_real.sum()
        hist_fake = hist_fake / hist_fake.sum()

        # Calculate KL divergence
        kl_div = entropy(hist_real, hist_fake)

        return kl_div, hist_real, hist_fake, bin_edges

    @staticmethod
    def calculate_pca_correlation(real_data, fake_data, n_components=50):
        """
        Calculate correlation between PCA representations of real and fake data.

        Parameters:
        -----------
        real_data : array
            Real data samples
        fake_data : array
            Generated data samples
        n_components : int
            Number of PCA components to use

        Returns:
        --------
        tuple
            (avg_correlation, real_pca, fake_pca, explained_variance_ratio)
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

        # Calculate correlations between the first n components
        correlations = []
        for i in range(min(n_components, real_pca.shape[1], fake_pca.shape[1])):
            if np.std(real_pca[:, i]) > 0 and np.std(fake_pca[:, i]) > 0:
                corr = np.corrcoef(real_pca[:, i], fake_pca[:, i])[0, 1]
                correlations.append(corr)

        # Average of absolute correlations
        avg_correlation = np.mean(np.abs(correlations)) if correlations else 0

        return avg_correlation, real_pca, fake_pca, pca.explained_variance_ratio_

    @staticmethod
    def calculate_mds_mmd(real_data, fake_data, subsample=500, kernel='rbf', gamma=None):
        """
        Calculate Maximum Mean Discrepancy (MMD) between MDS embeddings.

        Parameters:
        -----------
        real_data : array
            Real data samples
        fake_data : array
            Generated data samples
        subsample : int
            Number of samples to use (for efficiency)
        kernel : str
            Kernel type (only 'rbf' implemented)
        gamma : float or None
            RBF kernel gamma parameter

        Returns:
        --------
        tuple
            (mmd_value, real_mds, fake_mds)
        """
        # Subsample for efficiency
        n_real = min(subsample, real_data.shape[0])
        n_fake = min(subsample, fake_data.shape[0])

        real_subsample = real_data[:n_real]
        fake_subsample = fake_data[:n_fake]

        # Flatten data
        real_flat = real_subsample.reshape(n_real, -1)
        fake_flat = fake_subsample.reshape(n_fake, -1)

        # Apply MDS to reduce dimensionality
        if n_real + n_fake > 100:
            # Use PCA first for efficiency
            pca = PCA(n_components=min(50, real_flat.shape[1]))
            combined = np.vstack([real_flat, fake_flat])
            combined_pca = pca.fit_transform(combined)
            real_mds = combined_pca[:n_real]
            fake_mds = combined_pca[n_real:]
        else:
            # Direct MDS for small datasets
            mds = MDS(n_components=2, random_state=42, n_jobs=-1)
            combined = np.vstack([real_flat, fake_flat])
            combined_mds = mds.fit_transform(combined)
            real_mds = combined_mds[:n_real]
            fake_mds = combined_mds[n_real:]

        # Calculate MMD with RBF kernel
        def rbf_kernel(X, Y, gamma=None):
            if gamma is None:
                gamma = 1.0 / X.shape[1]

            XX = np.sum(X ** 2, axis=1)[:, np.newaxis]
            YY = np.sum(Y ** 2, axis=1)[:, np.newaxis]
            XY = np.dot(X, Y.T)

            distances = XX + YY.T - 2 * XY
            return np.exp(-gamma * distances)

        # Calculate MMD terms
        K_XX = rbf_kernel(real_mds, real_mds, gamma)
        K_YY = rbf_kernel(fake_mds, fake_mds, gamma)
        K_XY = rbf_kernel(real_mds, fake_mds, gamma)

        mmd_squared = (K_XX.mean() + K_YY.mean() - 2 * K_XY.mean())
        mmd = np.sqrt(max(mmd_squared, 0))  # Ensure non-negative

        return mmd, real_mds, fake_mds

    @staticmethod
    def compute_all_metrics(real_data, fake_data, threshold=0.5, max_lag=25):
        """
        Calculate all static metrics at once.

        Parameters:
        -----------
        real_data : array
            Real data samples
        fake_data : array
            Generated data samples
        threshold : float
            Threshold for connectivity function
        max_lag : int
            Maximum lag distance for variogram and connectivity

        Returns:
        --------
        dict
            Dictionary containing all computed metrics
        """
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


# -----------------------------------------------------------------------------
# NETWORK ARCHITECTURES CLASS
# -----------------------------------------------------------------------------

class Networks(object):
    """
    Class containing network architectures for GAN.
    Provides both high-resolution and baseline architectures.
    """

    @staticmethod
    def build_high_res_discriminator(img_shape, nfilters=64, norm=None, summary=True):
        """
        Build discriminator for high resolution images.

        Parameters:
        -----------
        img_shape : tuple
            Input image shape (height, width, channels)
        nfilters : int
            Base number of filters
        norm : str or None
            Normalization type
        summary : bool
            Whether to print model summary

        Returns:
        --------
        Model
            Discriminator model
        """
        ni, nj = img_shape[0], img_shape[1]
        input_layer = layers.Input(shape=img_shape)

        # Progressive downsampling
        d = down_block(input_layer, nfilters, (3, 3), norm=norm, redim=None)
        d = down_block(d, nfilters * 2, (3, 3), norm=norm,
                       redim=(ni // 2, nj // 2))
        d = down_block(d, nfilters * 4, (3, 3), norm=norm,
                       redim=(ni // 4, nj // 4))
        d = down_block(d, nfilters * 8, (3, 3), norm=norm,
                       redim=(ni // 8, nj // 8))
        d = down_block(d, nfilters * 8, (3, 3), norm=norm,
                       redim=(ni // 16, nj // 16))

        # Final layers
        d = down_block(d, nfilters * 16, (3, 3), norm=norm, redim=None)
        d = layers.GlobalAveragePooling2D()(d)

        out = layers.Dense(1, activation='linear',
                           kernel_initializer=RandomNormal(stddev=0.02))(d)
        discriminator = Model(inputs=[input_layer], outputs=[out], name='Discriminator')

        if summary:
            discriminator.summary()
        return discriminator

    @staticmethod
    def build_high_res_generator(latent_dim, img_shape, nfilters=64, norm='batch_norm', summary=True):
        """
        Build generator for high resolution images.

        Parameters:
        -----------
        latent_dim : int
            Dimension of latent space
        img_shape : tuple
            Output image shape (height, width, channels)
        nfilters : int
            Base number of filters
        norm : str or None
            Normalization type
        summary : bool
            Whether to print model summary

        Returns:
        --------
        Model
            Generator model
        """
        ni, nj = img_shape[0], img_shape[1]
        nchannels = img_shape[2]

        input_layer = layers.Input(shape=(latent_dim,))

        # Initial projection to lower resolution
        initial_size = (ni // 16, nj // 16)

        # Calculate total number of required elements
        total_elements = initial_size[0] * initial_size[1] * (nfilters * 16)

        # Use dense layer to project to correct size
        x = layers.Dense(total_elements,
                         kernel_initializer=RandomNormal(stddev=0.02))(input_layer)
        x = layers.Reshape((initial_size[0], initial_size[1], nfilters * 16))(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.ReLU()(x)

        # Progressive upsampling with higher resolutions
        x = up_block(x, nfilters * 8, (3, 3), norm=norm,
                     redim=(ni // 8, nj // 8))
        x = up_block(x, nfilters * 4, (3, 3), norm=norm,
                     redim=(ni // 4, nj // 4))
        x = up_block(x, nfilters * 2, (3, 3), norm=norm,
                     redim=(ni // 2, nj // 2))
        x = up_block(x, nfilters, (3, 3), norm=norm,
                     redim=(ni, nj))

        # Final layers for fine tuning
        x = layers.Conv2D(nfilters // 2, (3, 3), padding='same', activation='relu')(x)
        x = layers.Conv2D(nfilters // 4, (3, 3), padding='same', activation='relu')(x)

        # Output layer
        image = layers.Conv2D(nchannels, (1, 1), padding='same',
                              activation='tanh', name='last_conv')(x)

        generator = Model(inputs=[input_layer], outputs=[image], name='Generator')

        if summary:
            generator.summary()
        return generator

    @staticmethod
    def build_baseline_generator(latent_dim, img_shape, nfilters=32, norm=None, summary=True):
        """
        Build original baseline generator for smaller images.

        Parameters:
        -----------
        latent_dim : int
            Dimension of latent space
        img_shape : tuple
            Output image shape (height, width, channels)
        nfilters : int
            Base number of filters
        norm : str or None
            Normalization type
        summary : bool
            Whether to print model summary

        Returns:
        --------
        Model
            Generator model
        """
        ni, nj = img_shape[0], img_shape[1]
        nchannels = img_shape[2]

        input_layer = layers.Input(shape=(latent_dim,))

        # Calculate size for first dense layer
        initial_size = (np.ceil(ni / 8).astype(int), np.ceil(nj / 8).astype(int))
        total_elements = initial_size[0] * initial_size[1] * (8 * nfilters)

        # Initial projection
        g = layers.Dense(total_elements,
                         use_bias=True,
                         kernel_initializer=RandomNormal(stddev=0.02))(input_layer)
        g = layers.Reshape((initial_size[0], initial_size[1], 8 * nfilters))(g)
        g = layers.BatchNormalization(momentum=0.9)(g) if norm == 'batch_norm' else g
        g = layers.ReLU()(g)

        g = up_block(g, 8 * nfilters, (4, 4), norm=norm, redim=None)  # 6 x 6 x 256

        g = up_block(g, 4 * nfilters, (3, 3), norm=norm,
                     redim=(np.ceil(ni / 4).astype(int), np.ceil(nj / 4).astype(int)))  # 12 x 12 x 128

        g = up_block(g, 2 * nfilters, (3, 3), norm=norm,
                     redim=(np.ceil(ni / 2).astype(int), np.ceil(nj / 2).astype(int)))  # 24 x 24 x 64

        g = up_block(g, 1 * nfilters, (3, 3), norm=norm,
                     redim=(np.ceil(ni / 1).astype(int), np.ceil(nj / 1).astype(int)))  # 48 x 48 x 32

        image = layers.Conv2D(nchannels, (1, 1), padding='same', activation='tanh', name='last_conv')(g)
        image = tf.image.resize(image, size=img_shape[0:2])  # assert correct output shape
        generator = Model(inputs=[input_layer], outputs=[image], name='Generator')
        if summary is True:
            generator.summary()
        return generator

    @staticmethod
    def build_baseline_discriminator(img_shape, nfilters=32, norm=None, summary=True):
        """
        Build original baseline discriminator for smaller images.

        Parameters:
        -----------
        img_shape : tuple
            Input image shape (height, width, channels)
        nfilters : int
            Base number of filters
        norm : str or None
            Normalization type
        summary : bool
            Whether to print model summary

        Returns:
        --------
        Model
            Discriminator model
        """
        ni, nj = img_shape[0], img_shape[1]

        input_layer = layers.Input(shape=img_shape)  # input layer from the img shape

        d = down_block(input_layer, 1 * nfilters, (1, 1), norm=norm, redim=None)

        d = down_block(d, 2 * nfilters, (3, 3), norm=norm,
                       redim=(np.ceil(ni / 2).astype(int), np.ceil(nj / 2).astype(int)))  # 24 x 24 x 64

        d = down_block(d, 4 * nfilters, (3, 3), norm=norm,
                       redim=(np.ceil(ni / 4).astype(int), np.ceil(nj / 4).astype(int)))  # 12 x 12 x 128

        d = down_block(d, 8 * nfilters, (3, 3), norm=norm,
                       redim=(np.ceil(ni / 8).astype(int), np.ceil(nj / 8).astype(int)))  # 6 x 6 x 256

        d = down_block(d, 8 * nfilters, (4, 4), norm=norm, redim='last')
        out = layers.Dense(1, activation='linear', kernel_initializer=RandomNormal(stddev=0.02))(d)
        discriminator = Model(inputs=[input_layer], outputs=[out], name='Discriminator')
        if summary is True:
            discriminator.summary()
        return discriminator


# -----------------------------------------------------------------------------
# BASE GAN NETWORKS CLASS
# -----------------------------------------------------------------------------

class GanNetworks(object):
    """
    Base class for GAN networks.
    Provides common functionality for GAN training and evaluation.
    """

    def __init__(self, img_shape, latent_dim, g_lr, d_lr, metric_interval):
        """
        Initialize GAN networks.

        Parameters:
        -----------
        img_shape : tuple
            Image shape (height, width, channels)
        latent_dim : int
            Dimension of latent space
        g_lr : float
            Generator learning rate
        d_lr : float
            Discriminator learning rate
        metric_interval : int
            Interval for computing metrics during training
        """
        self.latent_dim = latent_dim
        self.img_shape = img_shape
        self.n_channels = img_shape[2]
        self.g_lr = g_lr
        self.d_lr = d_lr
        self.metric_interval = metric_interval

        self.generator = None
        self.ema_generator = None  # Exponential Moving Average generator
        self.discriminator = None
        self.gen_opt = None
        self.dis_opt = None

        # Loss history tracking
        self.losses = {'D': [], 'Dreal': [], 'Dfake': [], 'G': []}

        # Metrics history
        if metric_interval is not None:
            self.metrics = dict()
            # Traditional metrics
            self.metrics['FID_10k'] = []
            self.metrics['FRD_10k'] = []
            self.metrics['KID_10k'] = []
            self.metrics['KRD_10k'] = []
            self.metrics['FID_500'] = []
            self.metrics['FRD_500'] = []
            self.metrics['KID_500'] = []
            self.metrics['KRD_500'] = []

            # New static metrics
            self.metrics['Variogram_MSE'] = []
            self.metrics['Connectivity_MSE'] = []
            self.metrics['Histogram_KL'] = []
            self.metrics['PCA_Correlation'] = []
            self.metrics['MDS_MMD'] = []

    def save_checkpoint(self, model):
        """
        Save model weights to disk.

        Parameters:
        -----------
        model : str
            Model identifier: 'D', 'G', 'G_ema', or 'best'
        """
        # Ensure output directory exists
        os.makedirs('training_outputs', exist_ok=True)

        if model == 'D':
            self.discriminator.save_weights('training_outputs/{}'.format(model))
        elif model == 'G':
            self.generator.save_weights('training_outputs/{}'.format(model))
        elif model == 'G_ema':
            self.ema_generator.save_weights('training_outputs/{}'.format(model))
        elif model == 'best':
            self.generator.save_weights('training_outputs/{}_G'.format(model))
            self.ema_generator.save_weights('training_outputs/{}_G_ema'.format(model))
            self.discriminator.save_weights('training_outputs/{}_D'.format(model))

    def load_checkpoint(self, model):
        """
        Load model weights from disk.

        Parameters:
        -----------
        model : str
            Model identifier: 'D', 'G', or 'G_ema'
        """
        if model == 'D':
            self.discriminator.load_weights('training_outputs/{}'.format(model))
        elif model == 'G':
            self.generator.load_weights('training_outputs/{}'.format(model))
        elif model == 'G_ema':
            self.ema_generator.load_weights('training_outputs/{}'.format(model))

    def display_batch(self, r=5, c=5, noise=None, save=None):
        """
        Display a batch of generated images.

        Parameters:
        -----------
        r : int
            Number of rows
        c : int
            Number of columns
        noise : array or None
            Latent noise vectors (if None, random noise is generated)
        save : str or None
            Filename to save the figure (if None, just display)

        Returns:
        --------
        array
            Generated images
        """
        plt.close('all')
        plt.ion()
        if noise is None:
            noise = np.random.normal(0, 1, (r * c, self.latent_dim))

        gen_imgs = self.ema_generator.predict(noise, verbose=0)

        # Determine colormap and limits based on number of channels
        if gen_imgs.shape[-1] == 3:  # case with three channels
            gen_imgs = (gen_imgs * 127.5 + 127.5).astype('int')
            mapc = 'jet'
            limits = (0, 255)
        elif gen_imgs.shape[-1] == 2:  # case with two channels
            gen_imgs = np.argmin(gen_imgs, axis=-1)
            mapc = 'jet'
            limits = (-1, 1)
        else:  # case with one channel
            mapc = 'viridis'
            limits = (-1, 1)

        # Create subplot grid
        fig, axs = plt.subplots(r, c, figsize=(c * 2, r * 2))
        cnt = 0
        for i in range(r):
            for j in range(c):
                if gen_imgs.ndim == 4:  # images with multiple channels
                    axs[i, j].imshow(gen_imgs[cnt, :, :, 0], aspect='equal',
                                     cmap=mapc, interpolation='none', clim=limits)
                else:  # 2D images
                    axs[i, j].imshow(gen_imgs[cnt], aspect='equal',
                                     cmap=mapc, interpolation='none', clim=limits)
                axs[i, j].axis('off')
                cnt += 1

        plt.subplots_adjust(wspace=0.1, hspace=0.1)
        plt.tight_layout()
        fig.canvas.draw()
        fig.canvas.flush_events()
        time.sleep(0.1)

        if save is not None:
            plt.savefig('training_outputs/display_{}.png'.format(save),
                        dpi=150, bbox_inches='tight')

        return gen_imgs

    def display_losses(self, moving=100):
        """
        Display loss plots with smoothing.

        Parameters:
        -----------
        moving : int
            Window size for moving average smoothing
        """
        fig, axs = plt.subplots(2, 2, figsize=(10, 8))

        # Raw losses
        axs[0, 0].plot(self.losses['D'], 'b', label='D', alpha=0.5)
        axs[0, 0].plot(self.losses['G'], 'r', label='G', alpha=0.5)
        axs[0, 0].legend()
        axs[0, 0].set_xlabel('Iterations')
        axs[0, 0].set_ylabel('Loss')
        axs[0, 0].set_title('Raw Losses')
        axs[0, 0].grid(True, alpha=0.3)

        # Smoothed losses
        axs[0, 1].plot(np.convolve(self.losses['D'], np.ones(moving), mode='valid') / moving,
                       'b', label='D', linewidth=2)
        axs[0, 1].plot(np.convolve(self.losses['G'], np.ones(moving), mode='valid') / moving,
                       'r', label='G', linewidth=2)
        axs[0, 1].legend()
        axs[0, 1].set_xlabel('Iterations')
        axs[0, 1].set_ylabel('Loss (smoothed)')
        axs[0, 1].set_title(f'Smoothed Losses (window={moving})')
        axs[0, 1].grid(True, alpha=0.3)

        # Discriminator losses (real/fake)
        axs[1, 0].plot(self.losses['Dreal'], 'g', label='Real', alpha=0.5)
        axs[1, 0].plot(self.losses['Dfake'], 'c', label='Fake', alpha=0.5)
        axs[1, 0].legend()
        axs[1, 0].set_xlabel('Iterations')
        axs[1, 0].set_ylabel('Loss')
        axs[1, 0].set_title('Discriminator Real vs Fake')
        axs[1, 0].grid(True, alpha=0.3)

        # Smoothed discriminator losses
        axs[1, 1].plot(np.convolve(self.losses['Dreal'], np.ones(moving), mode='valid') / moving,
                       'g', label='Real', linewidth=2)
        axs[1, 1].plot(np.convolve(self.losses['Dfake'], np.ones(moving), mode='valid') / moving,
                       'c', label='Fake', linewidth=2)
        axs[1, 1].legend()
        axs[1, 1].set_xlabel('Iterations')
        axs[1, 1].set_ylabel('Loss (smoothed)')
        axs[1, 1].set_title(f'Discriminator Smoothed (window={moving})')
        axs[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def compute_static_metrics(self, real_data, fake_data):
        """
        Calculate static geostatistical metrics.

        Parameters:
        -----------
        real_data : array
            Real data samples
        fake_data : array
            Generated data samples

        Returns:
        --------
        dict
            Dictionary of computed metrics
        """
        print("\n" + "=" * 60)
        print("Calculating Static Geostatistical Metrics")
        print("=" * 60)

        # Use subset for memory efficiency
        n_samples = min(500, len(real_data), len(fake_data))
        real_subset = real_data[:n_samples]
        fake_subset = fake_data[:n_samples]


        metrics = StaticMetrics.compute_all_metrics(
            real_subset, fake_subset, threshold=0.5, max_lag=25
        )

        # Update metrics history
        self.metrics['Variogram_MSE'].append(metrics['variogram_mse'])
        self.metrics['Connectivity_MSE'].append(metrics['connectivity_mse'])
        self.metrics['Histogram_KL'].append(metrics['hist_kl'])
        self.metrics['PCA_Correlation'].append(metrics['pca_correlation'])
        self.metrics['MDS_MMD'].append(metrics['mds_mmd'])

        # Save metrics
        for metric_name, values in self.metrics.items():
            if metric_name in ['Variogram_MSE', 'Connectivity_MSE',
                               'Histogram_KL', 'PCA_Correlation', 'MDS_MMD']:
                np.save(f'training_outputs/{metric_name}.npy', values)

       # Print results
        print(f"Variogram MSE: {metrics['variogram_mse']:.6f}")
        print(f"Connectivity MSE: {metrics['connectivity_mse']:.6f}")
        print(f"Histogram KL: {metrics['hist_kl']:.6f}")
        print(f"PCA Correlation: {metrics['pca_correlation']:.6f}")
        print(f"MDS MMD: {metrics['mds_mmd']:.6f}")
        print("=" * 60)

        return metrics

    def compute_metrics(self, X_test):
        """
        Calculate all metrics (traditional + static).

        Parameters:
        -----------
        X_test : array
            Real test data

        Returns:
        --------
        dict
            Dictionary containing all computed metrics
        """
        print('Computing validation metrics...')
        size = min(10000, X_test.shape[0])

        # Generate synthetic data
        print(f'Generating {size} validation samples...')
        X_pred = self.ema_generator.predict(
            np.random.normal(0, 1, (size, self.latent_dim)),
            verbose=1,
            batch_size=32)

        # Traditional metrics calculation
        f_extract_iv3 = get_inception(shape=(75, 75))
        act_train_iv3 = f_extract_iv3.predict(tf.image.resize(np.repeat(X_test, 3, axis=3), [75, 75]))
        act_gen_iv3 = f_extract_iv3.predict(tf.image.resize(np.repeat(X_pred, 3, axis=3), [75, 75]))

        f_extract_RC = get_classifier('Reservoir_classifier.h5')
        act_train_rc = f_extract_RC.predict(X_test)
        act_gen_rc = f_extract_RC.predict(X_pred)

        # Calculate metrics
        fid_10k = frechet_distance(act_train_iv3, act_gen_iv3)
        self.metrics['FID_10k'].append(fid_10k)
        np.save('training_outputs/FID_10k.npy', self.metrics['FID_10k'])
        fid_500 = frechet_distance(act_train_iv3[:500], act_gen_iv3[:500])
        self.metrics['FID_500'].append(fid_500)
        np.save('training_outputs/FID_500.npy', self.metrics['FID_500'])

        frd_10k = frechet_distance(act_train_rc, act_gen_rc)
        self.metrics['FRD_10k'].append(frd_10k)
        np.save('training_outputs/FRD_10k.npy', self.metrics['FRD_10k'])
        frd_500 = frechet_distance(act_train_rc[:500], act_gen_rc[:500])
        self.metrics['FRD_500'].append(frd_500)
        np.save('training_outputs/FRD_500.npy', self.metrics['FRD_500'])

        kid_10k = kernel_distance(act_train_iv3, act_gen_iv3, num_blocks=100, max_block_size=1000)
        self.metrics['KID_10k'].append(kid_10k)
        np.save('training_outputs/KID_10k.npy', self.metrics['KID_10k'])
        kid_500 = kernel_distance(act_train_iv3[:500], act_gen_iv3[:500], num_blocks=100, max_block_size=1000)
        self.metrics['KID_500'].append(kid_500)
        np.save('training_outputs/KID_500.npy', self.metrics['KID_500'])

        krd_10k = kernel_distance(act_train_rc, act_gen_rc, num_blocks=100, max_block_size=1000)
        self.metrics['KRD_10k'].append(krd_10k)
        np.save('training_outputs/KRD_10k.npy', self.metrics['KRD_10k'])
        krd_500 = kernel_distance(act_train_rc[:500], act_gen_rc[:500], num_blocks=100, max_block_size=1000)
        self.metrics['KRD_500'].append(krd_500)
        np.save('training_outputs/KRD_500.npy', self.metrics['KRD_500'])

        # Format output string
        output_str = (
            f"FID(10K): {fid_10k:.2f}\n"
            f"FID(500): {fid_500:.2f}\n"
            f"KID(10K): {kid_10k:.2f}\n"
            f"KID(500): {kid_500:.2f}\n"
            f"FRD(10K): {frd_10k:.2f}\n"
            f"FRD(500): {frd_500:.2f}\n"
            f"KRD(10K): {krd_10k:.2f}\n"
            f"KRD(500): {krd_500:.2f}\n"
            f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            "----------------------------------------"
        )

        # Print to console
        print(output_str)

        # Save to text file
        with open('training_outputs/metrics_GAN.txt', 'a') as f:
            f.write(output_str + '\n\n')

        # Check memory usage
        MemoryOptimizer.check_memory(threshold_mb=8000)

        # Static metrics
        static_metrics = self.compute_static_metrics(X_test[:1000], X_pred[:1000])

        # Format output with metrics
        final_output = (
            f"\nValidation Metrics at {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"{'=' * 40}\n"
            f"Static Geostatistical Metrics:\n"
            f"  Variogram MSE: {static_metrics['variogram_mse']:.6f}\n"
            f"  Connectivity MSE: {static_metrics['connectivity_mse']:.6f}\n"
            f"  Histogram KL: {static_metrics['hist_kl']:.6f}\n"
            f"  PCA Correlation: {static_metrics['pca_correlation']:.6f}\n"
            f"  MDS MMD: {static_metrics['mds_mmd']:.6f}\n"
            f"{'=' * 40}"
        )

        print(final_output)

        # Save to file
        with open('training_outputs/metrics_log.txt', 'a') as f:
            f.write(final_output + '\n\n')

        return {
            'traditional': {
                'FID_10k': fid_10k,
                'FID_500': fid_500,
                'FRD_10k': frd_10k,
                'FRD_500': frd_500,
                'KID_10k': kid_10k,
                'KID_500': kid_500,
                'KRD_10k': krd_10k,
                'KRD_500': krd_500
            },
            'static': static_metrics,
            'output_string': output_str + "\n" + final_output
        }


# -----------------------------------------------------------------------------
# DCGAN IMPLEMENTATION WITH EARLY STOPPING
# -----------------------------------------------------------------------------

class DCGAN(GanNetworks):
    """
    DCGAN implementation with early stopping.
    This is the main class for training the GAN.
    """

    def __init__(self, img_shape=(48, 48, 1), latent_dim=500,
                 g_lr=0.001, d_lr=0.001, metric_interval=500, use_high_res=False):
        """
        Initialize DCGAN.

        Parameters:
        -----------
        img_shape : tuple
            Image shape (height, width, channels)
        latent_dim : int
            Dimension of latent space
        g_lr : float
            Generator learning rate
        d_lr : float
            Discriminator learning rate
        metric_interval : int
            Interval for computing metrics during training
        use_high_res : bool
            Whether to use high-resolution architecture
        """
        super().__init__(img_shape, latent_dim, g_lr, d_lr, metric_interval)
        self.use_high_res = use_high_res
        self.build_model()

        # Early stopping parameters
        self.early_stopping_patience = 20  # Number of epochs to wait before stopping
        self.early_stopping_counter = 0
        self.best_metrics = {
            'variogram_mse': float('inf'),
            'connectivity_mse': float('inf'),
            'frd_500': float('inf')
        }
        self.early_stopping_metric = 'variogram_mse'  # Primary metric for early stopping
        self.early_stopping_min_delta = 0.001  # Minimum improvement required
        self.should_stop = False

    def build_model(self):
        """
        Build generator and discriminator models.
        Chooses architecture based on use_high_res flag.
        """
        print(f"Building models for {self.img_shape} images...")

        if self.use_high_res:
            # Use high resolution architecture
            self.generator = Networks.build_high_res_generator(
                latent_dim=self.latent_dim,
                img_shape=self.img_shape,
                norm='batch_norm',
                nfilters=64
            )

            self.discriminator = Networks.build_high_res_discriminator(
                img_shape=self.img_shape,
                norm=None,
                nfilters=64
            )
        else:
            # Use original baseline architecture
            self.generator = Networks.build_baseline_generator(
                latent_dim=self.latent_dim,
                img_shape=self.img_shape,
                norm='batch_norm',
                nfilters=64
            )

            self.discriminator = Networks.build_baseline_discriminator(
                img_shape=self.img_shape,
                norm=None,
                nfilters=64
            )

        # Create EMA generator for stable evaluation
        self.ema_generator = tf.keras.models.clone_model(self.generator)

        # Initialize optimizers
        self.gen_opt = tf.keras.optimizers.Adam(
            learning_rate=self.g_lr, beta_1=0.5, beta_2=0.9
        )
        self.dis_opt = tf.keras.optimizers.Adam(
            learning_rate=self.d_lr, beta_1=0.5, beta_2=0.9
        )

        print("Models built successfully!")

    def check_early_stopping(self, metrics, epoch):
        """
        Check if early stopping criteria are met.

        Parameters:
        -----------
        metrics : dict
            Current metrics dictionary
        epoch : int
            Current epoch number

        Returns:
        --------
        bool
            True if training should stop, False otherwise
        """
        if not metrics:
            return False

        # Extract current metric values
        current_variogram_mse = metrics.get('static', {}).get('variogram_mse', float('inf'))
        current_connectivity_mse = metrics.get('static', {}).get('connectivity_mse', float('inf'))
        current_frd_500 = metrics.get('traditional', {}).get('FRD_500', float('inf'))

        # Check improvement for primary metric
        if self.early_stopping_metric == 'variogram_mse':
            current_metric = current_variogram_mse
            best_metric = self.best_metrics['variogram_mse']
        elif self.early_stopping_metric == 'connectivity_mse':
            current_metric = current_connectivity_mse
            best_metric = self.best_metrics['connectivity_mse']
        elif self.early_stopping_metric == 'frd_500':
            current_metric = current_frd_500
            best_metric = self.best_metrics['frd_500']
        else:
            # Default to variogram MSE
            current_metric = current_variogram_mse
            best_metric = self.best_metrics['variogram_mse']

        # Check if current metric is better (lower is better for these metrics)
        improvement = best_metric - current_metric

        if improvement > self.early_stopping_min_delta:
            # Improvement detected, reset counter and update best metrics
            self.early_stopping_counter = 0
            self.best_metrics['variogram_mse'] = current_variogram_mse
            self.best_metrics['connectivity_mse'] = current_connectivity_mse
            self.best_metrics['frd_500'] = current_frd_500

            print(f"✓ Improvement detected: {self.early_stopping_metric} = {current_metric:.4f} "
                  f"(improvement: {improvement:.4f})")
            return False
        else:
            # No improvement, increment counter
            self.early_stopping_counter += 1
            print(f"✗ No improvement for {self.early_stopping_counter} epoch(s). "
                  f"Current {self.early_stopping_metric}: {current_metric:.4f}, "
                  f"Best: {best_metric:.4f}")

            # Check if patience exceeded
            if self.early_stopping_counter >= self.early_stopping_patience:
                print(f"\n{'=' * 60}")
                print(f"Early stopping triggered at epoch {epoch}!")
                print(f"No improvement in {self.early_stopping_metric} for "
                      f"{self.early_stopping_patience} consecutive epochs.")
                print(f"Best {self.early_stopping_metric}: {best_metric:.4f}")
                print(f"Current {self.early_stopping_metric}: {current_metric:.4f}")
                print("=" * 60)
                return True

        return False

    def train_gan(self, X_train, epochs=50000, method='random', batch_size=32,
                  plot=None, sampling_noise=None, dis_reg=None, start=0):
        """
        Train GAN with early stopping.

        Parameters:
        -----------
        X_train : array
            Training data
        epochs : int
            Maximum number of training epochs
        method : str
            Sampling method (currently only 'random' supported)
        batch_size : int
            Batch size for training
        plot : int or None
            Interval for saving plots (if None, no plots are saved)
        sampling_noise : array or None
            Fixed noise for consistent sample generation
        dis_reg : float or None
            R1 regularization weight for discriminator
        start : int
            Starting epoch (for resuming training)
        """

        @tf.function
        def train_step(batch, b_size, reg=None):
            """
            Single training step.

            Parameters:
            -----------
            batch : tensor
                Batch of real images
            b_size : int
                Batch size
            reg : float or None
                R1 regularization weight

            Returns:
            --------
            tuple
                (gen_loss, dis_loss_total, dis_loss_r, dis_loss_f)
            """
            noise = tf.random.normal([b_size, self.latent_dim])

            # Discriminator training
            with tf.GradientTape() as dis_tape:
                generated = self.generator(noise, training=True)
                r_logits = self.discriminator(batch, training=True)
                f_logits = self.discriminator(generated, training=True)

                # Non-saturating loss with softplus
                dis_loss_f = tf.reduce_mean(tf.nn.softplus(f_logits))
                dis_loss_r = tf.reduce_mean(tf.nn.softplus(-r_logits))
                dis_loss_total = dis_loss_r + dis_loss_f

                # R1 regularization (gradient penalty)
                if reg is not None:
                    r1_grads = tf.gradients(tf.reduce_sum(r_logits), [batch])[0]
                    r1_penalty = tf.reduce_sum(tf.square(r1_grads), axis=[1, 2, 3])
                    gp = tf.reduce_mean(r1_penalty) * (reg * 0.5)
                    dis_loss_total += tf.cast(gp, dtype='float32')

            # Update discriminator
            dis_grad = dis_tape.gradient(dis_loss_total, self.discriminator.trainable_variables)
            self.dis_opt.apply_gradients(zip(dis_grad, self.discriminator.trainable_variables))

            # Generator training
            with tf.GradientTape() as gen_tape:
                generated = self.generator(noise, training=True)
                f_logits = self.discriminator(generated, training=True)
                gen_loss = tf.reduce_mean(tf.nn.softplus(-f_logits))

            # Update generator
            gen_grad = gen_tape.gradient(gen_loss, self.generator.trainable_variables)
            self.gen_opt.apply_gradients(zip(gen_grad, self.generator.trainable_variables))

            return gen_loss, dis_loss_total, dis_loss_r, dis_loss_f

        # Ensure output directory exists
        os.makedirs('training_outputs', exist_ok=True)

        best_variogram = float('inf')
        current_metrics = None

        # Main training loop
        for epoch in range(start, epochs):
            # Check if early stopping should be triggered
            if self.should_stop:
                print("\nTraining stopped by early stopping criteria.")
                break

            # Select random batch
            idx = np.random.choice(X_train.shape[0], batch_size, replace=False)
            train_batch = X_train[idx]

            # Training step
            gen_loss, dis_loss, d_loss_r, d_loss_f = train_step(
                train_batch, batch_size, reg=dis_reg
            )

            # Store losses
            self.losses['D'].append(dis_loss.numpy())
            self.losses['Dreal'].append(d_loss_r.numpy())
            self.losses['Dfake'].append(d_loss_f.numpy())
            self.losses['G'].append(gen_loss.numpy())

            # Update generator EMA (Exponential Moving Average)
            if epoch < 2500:
                rampup_length = 0.99 * (epoch + 1) / 2500
            else:
                rampup_length = 0.99

            for weight, ema_weight in zip(self.generator.weights, self.ema_generator.weights):
                ema_weight.assign(rampup_length * ema_weight + (1 - rampup_length) * weight)

            # Progress log
            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}/{epochs} - D: {dis_loss:.4f}, G: {gen_loss:.4f}")

            # Periodic metric calculation
            if self.metric_interval and (epoch % self.metric_interval == 0) and (epoch != 0):
                print(f"\n{'=' * 50}")
                print(f"Computing metrics at epoch {epoch}")
                print('=' * 50)

                idx_test = np.random.choice(X_train.shape[0], 2000, replace=False)
                X_test = X_train[idx_test]

                current_metrics = self.compute_metrics(X_test=X_test)

                # Save best model based on variogram MSE
                if current_metrics['static']['variogram_mse'] < best_variogram:
                    best_variogram = current_metrics['static']['variogram_mse']
                    self.save_checkpoint('best')
                    print(f"New best model saved! Variogram MSE: {best_variogram:.4f}")

                # Check early stopping
                self.should_stop = self.check_early_stopping(current_metrics, epoch)

                # If early stopping triggered, save final model
                if self.should_stop:
                    self.save_checkpoint('early_stop_final')
                    print("Final model saved as 'early_stop_final'")

            # Periodic visualization and saving
            if plot and (epoch % plot == 0):
                print(f"\nSaving checkpoints and visualizations at epoch {epoch}")

                # Save weights
                self.save_checkpoint('D')
                self.save_checkpoint('G')
                self.save_checkpoint('G_ema')

                # Generate and save samples
                if sampling_noise is None:
                    sampling_noise = np.random.normal(0, 1, (25, self.latent_dim))

                X_samples = self.generator.predict(sampling_noise, verbose=0)
                np.save(f'training_outputs/samples_epoch_{epoch}.npy', X_samples)

                # Display batch
                self.display_batch(save=f'epoch_{epoch}', noise=sampling_noise)

        print("\nTraining completed!")


    def plot_real_vs_fake_side_by_side(self, X_real, sample_idx=0, save_path=None,
                                       min_val=None, max_val=None):
        """
        Plot comparison between real and generated sample with original permeability values.

        Parameters:
        -----------
        X_real : np.array
            Normalized real data (shape: [N, H, W, C])
        sample_idx : int
            Index of real sample to compare
        save_path : str
            Path to save figure (optional)
        min_val : float
            Original minimum value for denormalization
        max_val : float
            Original maximum value for denormalization
        """
        # Check if limits were provided
        if min_val is None or max_val is None:
            raise ValueError("min_val and max_val must be provided for denormalization")

        # Figure setup
        plt.figure(figsize=(16, 6))

        # =============================================
        # 1. REAL SAMPLE (DENORMALIZED)
        # =============================================
        real_sample_normalized = X_real[sample_idx]
        # Denormalize: invert tanh transformation [-1,1] -> [min_val, max_val]
        permeability_real = real_sample_normalized[..., 0].flatten()  # Channel 0 = permeability

        # Subplot 1: Real image
        plt.subplot(2, 3, 1)
        plt.imshow(real_sample_normalized[..., 0], cmap='viridis')
        plt.colorbar(label='Permeability')
        plt.title(f"Real Sample", fontsize=12)
        plt.axis('off')

        # Subplot 2: Real histogram
        plt.subplot(2, 3, 4)
        plt.hist(permeability_real, bins=30, density=True, alpha=0.6, color='blue')
        kde_real = gaussian_kde(permeability_real)
        x_grid_real = np.linspace(min_val, max_val, 1000)
        plt.plot(x_grid_real, kde_real(x_grid_real), 'b-', linewidth=2)
        plt.axis([min_val, max_val, 0, 10])
        plt.xlabel("Permeability (mD)", fontsize=10)
        plt.ylabel("Density", fontsize=10)
        plt.grid(True, alpha=0.3)

        # =============================================
        # 2. GENERATED SAMPLE (FAKE) - DENORMALIZED
        # =============================================
        # FIXED: Generate fake sample using the generator instead of taking it as parameter
        fixed_noise = np.random.normal(0, 1, (1, self.latent_dim))
        fake_sample_normalized = self.ema_generator.predict(fixed_noise)[0]
        permeability_fake = fake_sample_normalized[..., 0].flatten()

        # Subplot 3: Fake image
        plt.subplot(2, 3, 2)
        plt.imshow(fake_sample_normalized[..., 0], cmap='viridis')
        plt.colorbar(label='Permeability')
        plt.title("Generated Sample", fontsize=12)
        plt.axis('off')

        # Subplot 4: Fake histogram
        plt.subplot(2, 3, 5)
        plt.hist(permeability_fake, bins=30, density=True, alpha=0.6, color='orange')
        kde_fake = gaussian_kde(permeability_fake)
        x_grid_fake = np.linspace(min_val, max_val, 1000)
        plt.plot(x_grid_fake, kde_fake(x_grid_fake), 'r-', linewidth=2)
        plt.axis([min_val, max_val, 0, 10])
        plt.xlabel("Permeability (mD)", fontsize=10)
        plt.ylabel("Density", fontsize=10)
        plt.grid(True, alpha=0.3)

        # =============================================
        # 3. DISTRIBUTION COMPARISON
        # =============================================
        plt.subplot(1, 3, 3)
        plt.plot(x_grid_real, kde_real(x_grid_real), 'b-', label='Real', linewidth=2)
        plt.plot(x_grid_fake, kde_fake(x_grid_fake), 'r-', label='Generated', linewidth=2)
        plt.xlabel("Permeability (mD)", fontsize=10)
        plt.ylabel("Density", fontsize=10)
        plt.title("Comparison of Distributions", fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            print(f"Figure saved to: {save_path}")
        else:
            plt.show()


    def save_model_summary(self, model, filename='model_summary.txt'):
        """
        Save model summary to file.

        Parameters:
        -----------
        model : Model
            Keras model to summarize
        filename : str
            Output filename
        """
        with open(filename, 'w') as f:
            model.summary(print_fn=lambda x: f.write(x + '\n'))
        print(f"Summary saved to: {filename}")

    def save_model_plot(self, model, filename='model_plot.png'):
        """
        Save model architecture diagram.

        Parameters:
        -----------
        model : Model
            Keras model to plot
        filename : str
            Output filename
        """
        tf.keras.utils.plot_model(
            model,
            to_file=filename,
            show_shapes=True,
            show_layer_names=True,
            dpi=70
        )
        print(f"Diagram saved to: {filename}")

    def save_all_summaries(self, prefix='gan_model'):
        """
        Save all model summaries and architecture diagrams.

        Parameters:
        -----------
        prefix : str
            Prefix for output filenames
        """
        self.save_model_summary(self.generator, f'{prefix}_generator_summary.txt')
        self.save_model_summary(self.discriminator, f'{prefix}_discriminator_summary.txt')
        self.save_model_summary(self.ema_generator, f'{prefix}_ema_generator_summary.txt')

        self.save_model_plot(self.generator, f'{prefix}_generator_plot.png')
        self.save_model_plot(self.discriminator, f'{prefix}_discriminator_plot.png')

    def plot_static_metrics_comparison(self, X_real, save_path=None):
        """
        Plot complete static metrics comparison.

        Parameters:
        -----------
        X_real : array
            Real data samples
        save_path : str
            Path to save figure (optional)

        Returns:
        --------
        dict
            Computed metrics
        """
        # Generate synthetic data
        n_samples = min(500, len(X_real))
        noise = np.random.normal(0, 1, (n_samples, self.latent_dim))
        X_fake = self.ema_generator.predict(noise, verbose=0)

        # Calculate metrics
        metrics = StaticMetrics.compute_all_metrics(X_real[:n_samples], X_fake)

        # Create figure
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Static Geostatistical Metrics Comparison', fontsize=16, y=1.02)

        # 1. Variograms
        ax = axes[0, 0]
        lags = metrics['variogram_lags']
        ax.plot(lags, metrics['variogram_real'], 'b-', linewidth=2, label='Real')
        ax.plot(lags, metrics['variogram_fake'], 'r--', linewidth=2, label='Generated')
        ax.set_xlabel('Lag Distance', fontsize=12)
        ax.set_ylabel('Variogram', fontsize=12)
        ax.set_title(f'Variogram (MSE: {metrics["variogram_mse"]:.4f})', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2. Connectivity functions
        ax = axes[0, 1]
        ax.plot(lags, metrics['connectivity_real'], 'b-', linewidth=2, label='Real')
        ax.plot(lags, metrics['connectivity_fake'], 'r--', linewidth=2, label='Generated')
        ax.set_xlabel('Lag Distance', fontsize=12)
        ax.set_ylabel('Connectivity', fontsize=12)
        ax.set_title(f'Connectivity Function (MSE: {metrics["connectivity_mse"]:.4f})', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 3. Histograms
        ax = axes[0, 2]
        bin_centers = (metrics['hist_bin_edges'][:-1] + metrics['hist_bin_edges'][1:]) / 2
        bar_width = bin_centers[1] - bin_centers[0] if len(bin_centers) > 1 else 0.1

        ax.bar(bin_centers, metrics['hist_real'], width=bar_width,
               alpha=0.6, label='Real', color='blue', edgecolor='black')
        ax.plot(bin_centers, metrics['hist_fake'], 'r-', linewidth=2, label='Generated')
        ax.set_xlabel('Value', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(f'Histogram (KL: {metrics["hist_kl"]:.4f})', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 4. PCA
        ax = axes[1, 0]
        ax.scatter(metrics['pca_real'][:, 0], metrics['pca_real'][:, 1],
                   alpha=0.6, label='Real', s=20, color='blue')
        ax.scatter(metrics['pca_fake'][:, 0], metrics['pca_fake'][:, 1],
                   alpha=0.6, label='Generated', s=20, color='red')
        ax.set_xlabel('PC1', fontsize=12)
        ax.set_ylabel('PC2', fontsize=12)
        ax.set_title(f'PCA (Correlation: {metrics["pca_correlation"]:.4f})', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 5. MDS
        ax = axes[1, 1]
        ax.scatter(metrics['mds_real'][:, 0], metrics['mds_real'][:, 1],
                   alpha=0.6, label='Real', s=20, color='blue')
        ax.scatter(metrics['mds_fake'][:, 0], metrics['mds_fake'][:, 1],
                   alpha=0.6, label='Generated', s=20, color='red')
        ax.set_xlabel('MDS Dimension 1', fontsize=12)
        ax.set_ylabel('MDS Dimension 2', fontsize=12)
        ax.set_title(f'MDS (MMD: {metrics["mds_mmd"]:.4f})', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 6. PCA explained variance
        ax = axes[1, 2]
        n_components = min(20, len(metrics['pca_var_ratio']))
        components = np.arange(1, n_components + 1)
        ax.plot(components, metrics['pca_var_ratio'][:n_components],
                'b-', linewidth=2, label='Combined PCA')
        ax.set_xlabel('Principal Component', fontsize=12)
        ax.set_ylabel('Explained Variance Ratio', fontsize=12)
        ax.set_title('PCA Explained Variance', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Static metrics plot saved to: {save_path}")
        else:
            plt.show()

        return metrics


# -----------------------------------------------------------------------------
# MAIN EXECUTION BLOCK (EXAMPLE USAGE)
# -----------------------------------------------------------------------------
if __name__ == "__main__":


    # Example data loading (you need to implement this based on your data)
    print("Loading data...")
    # X_train = load_your_data_here()  # Shape: [N, H, W, C]
    # For this example, we'll create dummy data
    X_train = np.random.randn(1000, 48, 48, 1)  # 1000 samples of 48x48 permeability fields

    # Initialize DCGAN
    print("Initializing DCGAN...")
    gan = DCGAN(
        img_shape=(48, 48, 1),  # Image dimensions
        latent_dim=512,  # Latent space dimension
        g_lr=0.001,  # Generator learning rate
        d_lr=0.001,  # Discriminator learning rate
        metric_interval=1000,  # Compute metrics every 1000 epochs
        use_high_res=True  # Use high-resolution architecture
    )

    # Build models
    gan.build_model()

    # Save model architectures
    gan.save_all_summaries()

    # Train GAN (uncomment to train)
    # print("Starting training...")
    # gan.train_gan(
    #     X_train=X_train,
    #     epochs=10000,
    #     batch_size=32,
    #     plot=1000,
    #     dis_reg=10.0
    # )


    print("\nGenerating comparison plot...")
    gan.plot_real_vs_fake_side_by_side(
        X_real=X_train,
        sample_idx=0,
        min_val=0.0,  # Original min permeability value
        max_val=1000.0  # Original max permeability value
    )

    print("Script completed successfully!")