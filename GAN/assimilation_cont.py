import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import pickle
import tensorflow as tf
import os
# Import your custom modules
from processing_old import parameter_mapping, vectorization
from main_old import run_assimilation, run_true_case


# High-resolution settings for matplotlib
def setup_high_res_plots():
    """Configure matplotlib for high-quality plots"""
    rcParams.update({
        'figure.dpi': 300,  # High resolution
        'savefig.dpi': 300,  # Resolution when saving
        'font.size': 10,  # Font size
        'axes.titlesize': 12,  # Axis title size
        'axes.labelsize': 10,  # Axis label size
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.figsize': (12, 6),  # Figure size (width, height)
        'figure.autolayout': False,  # Disable automatic layout
        'figure.constrained_layout.use': True,  # Use controlled layout
        'savefig.bbox': 'tight',  # Bbox tight when saving
        'savefig.pad_inches': 0.1,  # Padding when saving
    })


# Call configuration before creating plots
setup_high_res_plots()

# Create output directory if it doesn't exist
os.makedirs('./outputs', exist_ok=True)

# Parameters
ens_size = 500  # ensemble size
ptype = 'gan_uii'
GAN = tf.keras.models.load_model('gan_unisim_ii_cropped.h5')

# Prior of latent vectors
prior_ensemble = np.random.normal(0, 1, (ens_size, GAN.layers[0].output.shape[-1])).T

# True model
true_model = np.load('simfiles/Perm_ensemble_cropped.npy')[0:1]
true_model[true_model < 1] = 1
true_model = vectorization(np.log(true_model), 'vec', (48, 48))

# Case configuration
name_case = 'cont_32_nonloc'  # case study name
n_iter = 32  # number of iterations
tapering = None  # None, 'adaptive_furrer' or 'scaling' for localization methods

# Run true case and get measurements
D_true, D_measurements = run_true_case(parameter_mapping(true_model, type='log', additional=None))

# Run assimilation
Result = run_assimilation(prior_ensemble, true_model, D_measurements, n_iter, 12,
                          tapering=tapering, ptype=ptype, additional=GAN, metric_space='latent')

# Save results
with open(f'./outputs/Results_{name_case}.pickle', 'wb') as fp:
    pickle.dump(Result, fp)

# Load results (optional, if you want to reload)
with open(f'./outputs/Results_{name_case}.pickle', 'rb') as fp:
    Result = pickle.load(fp)

# Save the mean of each iteration in .txt
np.savetxt(f'./outputs/dm_{name_case}.txt', np.array(Result[0]).mean(-1))

# Save metrics to text files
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


# Function to save plots in multiple formats
def save_plot_figures(fig, filename_base):
    """Save figure in PNG, SVG, and PDF formats"""
    # Ensure the directory exists
    os.makedirs(os.path.dirname(filename_base), exist_ok=True)

    # Save in multiple formats
    fig.savefig(f'{filename_base}.png', bbox_inches='tight', dpi=300)
    fig.savefig(f'{filename_base}.svg', bbox_inches='tight')
    fig.savefig(f'{filename_base}.pdf', bbox_inches='tight')
    print(f"Plots saved at: {filename_base}.[png/svg/pdf]")


# Plot 1: Production and injection wells OPR/WPR
fig1, axs = plt.subplots(2, 9, figsize=(18, 5))
for _1 in range(2):
    for _2 in range(9):
        axs[_1, _2].plot(np.arange(90, 3000, 90), Result[5][0][_1][:, _2, :], color='xkcd:gray', alpha=0.35)
        axs[_1, _2].plot(np.arange(90, 3000, 90), Result[5][-1][_1][:, _2, :], color='blue', alpha=0.35)
        axs[_1, _2].plot(np.arange(90, 3000, 90), D_measurements[_1][:, _2], 'or', markersize=2)
for _2 in range(9):
    axs[0, _2].set_ylabel('OPR (m³/day)')
    axs[1, _2].set_ylabel('WPR (m³/day)')
    [[axs[_1, _2].set_xlabel('Time (day)') for _1 in range(2)] for _2 in range(9)]
plt.tight_layout()
save_plot_figures(fig1, f'./outputs/production_injection_wells_{name_case}')
plt.close(fig1)  # Close the figure after saving to free memory

# Plot 2: WIR and BHP
fig2, axs = plt.subplots(2, 4, figsize=(8, 5))
for _1 in range(2):
    for _2 in range(4):
        axs[_1, _2].plot(np.arange(90, 3000, 90), Result[5][0][_1 + 3][:, _2, :], color='xkcd:gray', alpha=0.35)
        axs[_1, _2].plot(np.arange(90, 3000, 90), Result[5][-1][_1 + 3][:, _2, :], color='blue', alpha=0.35)
        axs[_1, _2].plot(np.arange(90, 3000, 90), D_measurements[_1 + 3][:, _2], 'or', markersize=2)
for _2 in range(4):
    axs[0, _2].set_ylabel('WIR (m³/day)')
    axs[1, _2].set_ylabel('BHP (kgf/cm²)')
    [[axs[_1, _2].set_xlabel('Time (day)') for _1 in range(2)] for _2 in range(4)]
plt.tight_layout()
save_plot_figures(fig2, f'./outputs/WIR_BHP_{name_case}')
plt.close(fig2)  # Close the figure after saving to free memory

# Plot 3: Metrics boxplots
fig3, axs = plt.subplots(1, 3, figsize=(8, 3))
axs[0].boxplot(Result[0], showfliers=False)
axs[1].boxplot(Result[1], showfliers=False)
axs[2].boxplot(Result[2], showfliers=False)
[axs[_].set_xlabel('Iterations') for _ in range(3)]
ynames = ['DM', 'RMSE', 'Spread']
[axs[_].set_ylabel(ynames[_]) for _ in range(3)]
[axs[_].set_xticks(np.linspace(0 + 1, n_iter + 1, 4), np.linspace(0, n_iter, 4, dtype='int')) for _ in range(3)]
plt.tight_layout()
save_plot_figures(fig3, f'./outputs/metrics_boxplots_{name_case}')
plt.close(fig3)  # Close the figure after saving to free memory

# Plot 4: Parameter maps
fig4, axs = plt.subplots(1, 7, figsize=(14, 3))
if GAN:
    # Set titles directly on each subplot
    axs[0].imshow(true_model.reshape(48, 48), vmin=0, vmax=9)
    axs[0].set_title('True', fontsize=10)

    axs[1].imshow(GAN.predict(Result[3][0].T, verbose=0).mean(0), vmin=-1, vmax=1)
    axs[1].set_title('Prior\n mean', fontsize=10)

    axs[2].imshow(GAN.predict(Result[3][-1].T, verbose=0).mean(0), vmin=-1, vmax=1)
    axs[2].set_title('Posterior\n mean', fontsize=10)

    axs[3].imshow(GAN.predict(Result[3][0].T, verbose=0).std(0), vmin=0, vmax=0.7)
    axs[3].set_title('Prior\n std', fontsize=10)

    axs[4].imshow(GAN.predict(Result[3][-1].T, verbose=0).std(0), vmin=0, vmax=0.7)
    axs[4].set_title('Posterior\n std', fontsize=10)

    axs[5].imshow(GAN.predict(Result[3][0].T, verbose=0)[0], vmin=-1, vmax=1)
    axs[5].set_title('Prior\n Member 1', fontsize=10)

    axs[6].imshow(GAN.predict(Result[3][-1].T, verbose=0)[0], vmin=-1, vmax=1)
    axs[6].set_title('Posterior\n Member 1', fontsize=10)

    [axs[_].axis('off') for _ in range(7)]
else:
    # Set titles directly on each subplot
    axs[0].imshow(true_model.reshape(48, 48), vmin=0, vmax=10)
    axs[0].set_title('True', fontsize=10)

    axs[1].imshow(Result[3][0].mean(-1).reshape(48, 48), vmin=0, vmax=10)
    axs[1].set_title('Prior mean', fontsize=10)

    axs[2].imshow(Result[3][-1].mean(-1).reshape(48, 48), vmin=0, vmax=10)
    axs[2].set_title('Posterior mean', fontsize=10)

    axs[3].imshow(Result[3][0].std(-1).reshape(48, 48), vmin=0, vmax=1.5)
    axs[3].set_title('Prior std', fontsize=10)

    axs[4].imshow(Result[3][-1].std(-1).reshape(48, 48), vmin=0, vmax=1.5)
    axs[4].set_title('Posterior std', fontsize=10)

    [axs[_].axis('off') for _ in range(5)]

plt.tight_layout()
save_plot_figures(fig4, f'./outputs/parameter_maps_{name_case}')
plt.close(fig4)  # Close the figure after saving to free memory

print("All plots were successfully saved in the 'outputs/' folder")