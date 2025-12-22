import numpy as np
from models import DCGAN
import time

load = False
start_it = 0
total_it = 200001
zdim = 512                  # dimension for the latent vector
d_lr = 0.0001               # discriminator learning rate
g_lr = 0.0001               # generator learning rate
metric_interval = 5000      # metric interval definition
d_reg = 5
name = 'unisim_ii_cropped'  # name of case

if name == 'channel2d_large':
    X_train = np.load().astype('float')

elif name == '3facies_2d_80k':
    X_train = np.load('datasets/Three_facies_2d.npy').astype('float')

elif name == 'unisim_ii_cropped':
    X_train = np.load('D:/PycharmProjects/GAN/simfiles/Perm_ensemble_cropped.npy')
    X_train[X_train<1] = 1
    X_train = np.log(X_train)
    X_train = 2 * (X_train - X_train.min()) / (X_train.max() - X_train.min()) -1
    X_train = X_train[..., np.newaxis]

noise = np.random.normal(0, 1, (5 * 5, zdim))
ni = X_train.shape[1]
nj = X_train.shape[2]
nz = X_train.shape[3]


# -------------------------- GAN -------------------------------------
start = time.perf_counter()

gn = DCGAN(img_shape=(ni, nj, nz), latent_dim=zdim, d_lr=d_lr, g_lr=g_lr, metric_interval=metric_interval)
gn.train_gan(X_train, epochs=total_it, plot=1000, method='random', sampling_noise=noise, batch_size=32, dis_reg=d_reg, start=start_it)

end = time.perf_counter()

with open('execution_time.txt', 'a') as file:
    file.write(f"[{time.ctime()}] Tempo: {end - start:.6f} seconds\n")

gn.ema_generator.load_weights('training_outputs/best_G_ema')
gn.ema_generator.save(f'gan_{name}.h5')



gn.plot_real_vs_fake_side_by_side(
    X_train,
    sample_idx=0,
    save_path='comparison_distributions.png',
    min_val=-1,
    max_val=1)
