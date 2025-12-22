import matplotlib.pyplot as plt
from matplotlib import rcParams
import numpy as np
import pickle
from main import run_assimilation, run_true_case
from processing import parameter_mapping, vectorization


# High resolution settings for matplotlib
def setup_high_res_plots():
    """Configure matplotlib for high quality plots"""
    rcParams.update({
        'figure.dpi': 300,  # High resolution
        'savefig.dpi': 300,  # Resolution when saving
        'savefig.bbox': 'tight',  # Remove white borders
        'font.size': 10,  # Font size
        'axes.titlesize': 12,  # Title size
        'axes.labelsize': 10,  # Axis label size
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.figsize': (12, 6),  # Figure size (width, height)
        'figure.autolayout': False,  # Disable auto layout
        'figure.constrained_layout.use': True,  # Use controlled layout
    })


# Call configuration before creating plots
setup_high_res_plots()

N = 500
ptype = 'gan_3f'
import tensorflow as tf

GAN = tf.keras.models.load_model('gan_3facies_2d_80k.h5')
prior_ensemble = np.random.normal(0, 1, (N, GAN.layers[0].output.shape[-1])).T
# true_model = np.random.normal(0, 1, (1, GAN.layers[0].output.shape[-1])).T
true_model = np.load('datasets/Three_facies_2d.npy')[0:1][..., 0]
true_model = vectorization(true_model, 'vec', (48, 48))
true_model[true_model == -1] = 100  # purple
true_model[true_model == 0] = 1000  # green
true_model[true_model == 1] = 9000  # yellow

name_case = 'disc_32_nonloc'         # case study name
n_iter = 32                          # number of iterations
tapering = None                      # None, 'adaptive_furrer' or 'scaling' for localization methods

D_true, D_measurements = run_true_case(parameter_mapping(true_model, type=None, additional=None))
# D_true, D_measurements = run_true_case(parameter_mapping(true_model, type=ptype, additional=GAN))
Result = run_assimilation(prior_ensemble, true_model, D_measurements, n_iter, 12,
                          tapering=tapering, ptype=ptype, additional=GAN, metric_space='latent')

with open(f'./outputs/Results_{name_case}.pickle', 'wb') as fp:  # save true measurements
    pickle.dump(Result, fp)

with open(f'./outputs/Results_{name_case}.pickle', 'rb') as fp:  # load
    Result = pickle.load(fp)

    # if you want to save the mean of each iteration in .txt
    np.savetxt(f'dm_{name_case}.txt', np.array(Result[0]).mean(-1))

# Check and adjust each metric
with open(f'./outputs/DM_{name_case}.txt', 'w') as f:
    for i, dm_values in enumerate(Result[0]):
        if isinstance(dm_values, (list, np.ndarray)):
            f.write(f"Iteration {i}: " + " ".join(map(str, dm_values)) + "\n")
        else:
            f.write(f"Iteration {i}: {dm_values}\n")

with open(f'./outputs/RMSE_{name_case}.txt', 'w') as f:
    for i, rsme_values in enumerate(Result[1]):
        if isinstance(rsme_values, (list, np.ndarray)):
            f.write(f"Iteration {i}: " + " ".join(map(str, rsme_values)) + "\n")
        else:
            f.write(f"Iteration {i}: {rsme_values}\n")

with open(f'./outputs/Spread_{name_case}.txt', 'w') as f:
    for i, spread_values in enumerate(Result[2]):
        if isinstance(spread_values, (list, np.ndarray)):
            f.write(f"Iteration {i}: " + " ".join(map(str, spread_values)) + "\n")
        else:
            f.write(f"Iteration {i}: {spread_values}\n")

with open(f'./outputs/BA_{name_case}.txt', 'w') as f:
    for i, ba_values in enumerate(Result[7]):
        if isinstance(ba_values, (list, np.ndarray)):
            f.write(f"Iteration {i}: " + " ".join(map(str, ba_values)) + "\n")
        else:
            f.write(f"Iteration {i}: {ba_values}\n")

###########################################################################################################
# Plot 1: Measurements comparison
fig, axs = plt.subplots(3, 9, figsize=(18, 5))
prop_names = ['OPR', 'WPR', 'BHP']
for _1 in range(3):
    for _2 in range(9):
        axs[_1, _2].plot(np.arange(90, 3000, 90), Result[5][0][_1][:, _2, :], 'xkcd:gray', alpha=0.35)
        axs[_1, _2].plot(np.arange(90, 3000, 90), Result[5][-1][_1][:, _2, :], 'b', alpha=0.35)
        axs[_1, _2].plot(np.arange(90, 3000, 90), D_measurements[_1][:, _2], 'or', markersize=2)
for _2 in range(9):
    axs[0, _2].set_ylabel('OPR (m³/day)')
    axs[1, _2].set_ylabel('WPR (m³/day)')
    axs[2, _2].set_ylabel('BHP (kgf/cm²)')
    [[axs[_1, _2].set_xlabel('Time (day)') for _1 in range(3)] for _2 in range(9)]
plt.tight_layout()

# Save plot 1 in multiple formats
plt.savefig(f'./outputs/measurements_comparison_{name_case}.png')
plt.savefig(f'./outputs/measurements_comparison_{name_case}.svg')
plt.savefig(f'./outputs/measurements_comparison_{name_case}.pdf')
plt.show()

# Plot 2: Metrics boxplots
fig, axs = plt.subplots(1, 4, figsize=(8, 3))
axs[0].boxplot(Result[0], showfliers=False)
axs[1].boxplot(Result[1], showfliers=False)
axs[2].boxplot(Result[2], showfliers=False)
axs[3].boxplot(Result[7], showfliers=False)
[axs[_].set_xlabel('iteration') for _ in range(4)]
ynames = ['DM', 'RMSE', 'Spread', 'Balanced Accuracy']
[axs[_].set_ylabel(ynames[_]) for _ in range(4)]
[axs[_].set_xticks(np.linspace(0 + 1, n_iter + 1, 5), np.linspace(0, n_iter, 5, dtype='int')) for _ in range(4)]
plt.tight_layout()

# Save plot 2 in multiple formats
plt.savefig(f'./outputs/metrics_boxplots_{name_case}.png')
plt.savefig(f'./outputs/metrics_boxplots_{name_case}.svg')
plt.savefig(f'./outputs/metrics_boxplots_{name_case}.pdf')

# Plot 3: Facies maps -
fig, axs = plt.subplots(1, 7, figsize=(14, 2))
if GAN:
    # Revert facies values for plotting
    true_model[true_model == 100] = -1  # purple
    true_model[true_model == 1000] = 0  # green
    true_model[true_model == 9000] = 1  # yellow

    # Plot images
    axs[0].imshow(true_model.reshape(48, 48), vmin=-1, vmax=1)
    axs[1].imshow(GAN.predict(Result[3][0].T).mean(0), vmin=-1, vmax=1)
    axs[2].imshow(GAN.predict(Result[3][-1].T).mean(0), vmin=-1, vmax=1)
    axs[3].imshow(GAN.predict(Result[3][0].T).std(0), vmin=0, vmax=0.7)
    axs[4].imshow(GAN.predict(Result[3][-1].T).std(0), vmin=0, vmax=0.7)
    axs[5].imshow(GAN.predict(Result[3][0].T)[0], vmin=-1, vmax=1)
    axs[6].imshow(GAN.predict(Result[3][-1].T)[0], vmin=-1, vmax=1)

    # Turn off axes
    [axs[_].axis('off') for _ in range(7)]

    # Set titles directly on the axes
    cols = ['True', 'Prior\n mean', 'Posterior\n mean', 'Prior\n std', 'Posterior\n std', 'Prior\n Member 1',
            'Posterior\n Member 1']
    for i in range(len(cols)):
        axs[i].set_title(cols[i], fontsize=8, pad=5)  # Usando set_title diretamente

else:
    axs[0].imshow(true_model.reshape(48, 48), vmin=0, vmax=10)
    axs[1].imshow(Result[3][0].mean(-1).reshape(48, 48), vmin=0, vmax=10)
    axs[2].imshow(Result[3][-1].mean(-1).reshape(48, 48), vmin=0, vmax=10)
    axs[3].imshow(Result[3][0].std(-1).reshape(48, 48), vmin=0, vmax=1.5)
    axs[4].imshow(Result[3][-1].std(-1).reshape(48, 48), vmin=0, vmax=1.5)

    # Turn off axes
    [axs[_].axis('off') for _ in range(5)]

    # Set titles directly on the axes
    cols = ['True', 'Prior mean', 'Posterior mean', 'Prior std', 'Posterior std']
    for i in range(len(cols)):
        axs[i].set_title(cols[i], fontsize=8, pad=5)

plt.tight_layout()

# Save plot 3 in multiple formats
plt.savefig(f'./outputs/facies_maps_{name_case}.png')
plt.savefig(f'./outputs/facies_maps_{name_case}.svg')
plt.savefig(f'./outputs/facies_maps_{name_case}.pdf')
plt.show()

# Plot 4: Additional realizations (if GAN exists)
if GAN:
    realizations = GAN.predict(Result[3][-1].T)
    fig2, axs2 = plt.subplots(1, 7, figsize=(14, 2))
    for j in range(7):
        axs2[j].imshow(realizations[j], vmin=-1, vmax=1)
        axs2[j].axis('off')
        axs2[j].set_title(f'Member {j + 1}', fontsize=8, pad=5)

    plt.tight_layout()

    # Save plot 4 in multiple formats
    plt.savefig(f'./outputs/additional_realizations_{name_case}.png')
    plt.savefig(f'./outputs/additional_realizations_{name_case}.svg')
    plt.savefig(f'./outputs/additional_realizations_{name_case}.pdf')
    plt.show()