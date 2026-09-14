# VAE-GAN - Parameterization for Data Assimilation
This research is the improvement the generation of image facies with geologic realism in the same time with better data assimilation, trough the VAE-GAN hybrid model, combining the GAN's ability to generate high-quality images with the VAE network's capacity to produce higher-quality latent space for data assimilation.

VAE-GAN is a python3 project providing tools for the parameterization of reservoir properties for data assimilation using ESMDA.


Version 1.0 - December 2025 

<img src="https://github.com/LASG-USP/VAE-GAN/blob/main/Fig.15.png" width="1200">

<img src="https://github.com/LASG-USP/VAE-GAN/blob/main/Fig.28.png" width="1200">


## Installation from github

If you want to access the source code and potentially contribute. You should follow the following steps.

### 1. Download

Download VAE-GAN from the [Github repository](https://github.com/LASG-USP/VAE-GAN): green button "clone or download". Then, unzip it on your computer. 


### 2. Go in the directory

Once this has been done, open a Python prompt (like the Anaconda prompt), and go to your directory location (ex: 
`cd C:\Users\YourName\Documents\VAE-GAN`).

### 3. Launch the local installation

After downloading and opening the folder on your computer, you will have three folders: GAN, VAE, VAE-GAN.

1 - Inside the GAN folder, if you want to train the model, simply run the following for each of the created cases:

a - Discrete Case: run GAN_disc.py

b - Continuous Case: run GAN_cont.py

*Note: For this, you will need to install the libraries listed in the code's imports.

After training, to perform data assimilation using ESMDA: run assimilation_disc.py (discrete case) or assimilation_cont.py (continuous case).

*Note: For this, you will need to install the IMEX simulator of CMG (Computer Modelling Group).


2 - For the VAE model, within the VAE folder, simply repeat the previous steps, only changing the model name:

Training: VAE_disc.py or VAE_cont.py

Assimilation: assimilation_disc.py or assimilation_cont.py


3 - And for the VAE-GAN model, within the VAE-GAN folder:

Training: VAE_GAN_disc.py or VAE_GAN_cont.py

Assimilation: assimilation_disc.py or assimilation_cont.py


### 4. Download of datasets

https://drive.google.com/drive/folders/1zYR8KPVr0mY-MfObsjGaod0iMbWD5swn?usp=sharing


### 5. Download of simulation files
https://drive.google.com/drive/folders/18b5SooLqCjMeTuYGJQXmROEnnuttsMQO?usp=sharing


### OBS. 
Don't forget to place the datasets and simfiles folders inside each folder before running!


## Documentation

These models were implemented to perform a comparison and verify which one results in better image generation with geological realism and an better history matching.

Several metrics were used for this purpose. 

To measure the quality of the generated images: Fréchet Inception Distance (FID) and Fréchet Reservoir Distance (FRD). 

To verify the quality and geological realism of the generated samples: variogram (MSE), connectivity (MSE), histogram KL, PCA correlation, and MDS MMD (Maximum Mean Discrepancy).


## Reference

The VAE-GAN package implements three deep learning models (DCGAN, DCVAE and VAE-GAN) for parameterization and data assimilation that were
investigated and discussed in:

SAMPAIO, M. A.; RANAZZI, P. H.; BLUNT, M. J., Enhancing the Parameterization of Reservoir Properties for Data Assimilation Using Deep VAE-GAN, Computers & Geosciences. Volume 214, August 2026, 106196. https://doi.org/10.1016/j.cageo.2026.106196
