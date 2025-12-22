from tensorflow.keras.models import load_model
import numpy as np
import tensorflow as tf


def sampling(args):
    z_mean, z_log_var = args
    epsilon = tf.keras.backend.random_normal(shape=tf.shape(z_mean))
    return z_mean + tf.exp(0.5 * z_log_var) * epsilon

# Carregue o encoder e o decoder
encoder = load_model('training_outputs/encoder_model.h5', custom_objects={'sampling': sampling})
decoder = load_model('training_outputs/decoder_model.h5')

# Função para o ES-MDA
def es_mda(encoder, decoder, observations, ensemble, n_iterations=4, alpha=1.0):
    latent_dim = encoder.output[0].shape[-1]  # Dimensão do espaço latente
    n_ensemble = ensemble.shape[0]  # Número de membros do ensemble
    n_obs = observations.shape[0]  # Número de observações

    # Mapeia o ensemble para o espaço latente
    latent_ensemble = np.array([encoder.predict(member[np.newaxis, ...])[2][0] for member in ensemble])

    for i in range(n_iterations):
        # Perturba as observações
        perturbed_obs = observations + np.random.normal(0, alpha, (n_ensemble, n_obs))

        # Atualiza o ensemble no espaço latente (aqui você implementaria a lógica do ES-MDA)
        # Exemplo simplificado:
        latent_ensemble = latent_ensemble + np.random.normal(0, 0.1, latent_ensemble.shape)

    # Mapeia o ensemble ajustado de volta ao espaço original
    updated_ensemble = np.array([decoder.predict(member[np.newaxis, ...])[0] for member in latent_ensemble])
    return updated_ensemble

# Dados de exemplo (substitua pelos seus dados reais)
observations = np.random.rand(10)  # 10 observações
ensemble = np.random.rand(100, 64, 64, 1)  # 100 membros do ensemble (64x64x1)

# Aplique o ES-MDA
updated_ensemble = es_mda(encoder, decoder, observations, ensemble)

# Resultado
print("Ensemble atualizado:", updated_ensemble.shape)


# Suponha que você tenha um conjunto de vetores latentes atualizados após o ES-MDA
updated_latent_ensemble = np.random.rand(100, 10)  # 100 membros do ensemble, cada um com 10 dimensões latentes

# Use o decoder para reconstruir os parâmetros no espaço original
updated_ensemble = np.array([decoder.predict(member[np.newaxis, ...])[0] for member in updated_latent_ensemble])

# Resultado
print("Formato do ensemble atualizado no espaço original:", updated_ensemble.shape)