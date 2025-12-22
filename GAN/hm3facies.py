import matplotlib.pyplot as plt
import pickle

from methods import esmda
import numpy as np

from reader_v2 import *
from cmg.forwardensemble import run
from math_utils import normalized_data_mismatch as ndm

mrun = 18
N = 500
Ni = 8
alpha = Ni

ond = np.zeros((N, Ni + 1))
for i in range(Ni):
    print('Iteration {}'.format(i+1))
    if i == 0:  # load initial ensemble and history
        H_en, dobs = dataensemble(1, n_p=9, n_i=4, type='history')
        Z = np.random.normal(0, 1, (512, N))  # load initial ensemble (all properties normalized and scaled between -1 and 1)
    else:
        Z = Za.copy()

    np.save('esmda_results/Z_{}'.format(i), Z)

    run(Z, N, mrun)  # run ensemble (mrun = maxruns)

    D_en, D = dataensemble(N, n_p=9, n_i=4)  # assembly data ensembles D

    with open('./esmda_results/D_en_{}'.format(i), 'wb') as fp:  # save ensemble at iteration i
        pickle.dump(D_en, fp)
    np.save('./esmda_results/D_{}.npy'.format(i), D)

    # create Cd matrix
    merror = (dobs * 0.10 / 3)
    merror = (merror < 1).choose(merror, 1)

    dobs_noise = np.random.normal(dobs[:,0], merror[:,0])
    dobs_noise = np.expand_dims(dobs_noise,1)

    Cd = np.diag(merror[:, 0])**2

    ond[:, i] = ndm(D, dobs_noise, Cd)  # compute obj
    np.save('./esmda_results/ond_{}.npy'.format(i), ond)  # save ond

    print('assimilating')
    Za = esmda(Z, D, dobs_noise, Cd).subspace(alpha, energy= 0.99, loc=None)

# last forward
i += 1
print('last forward')
Z = Za.copy()

# save M and z
np.save('esmda_results/Z_{}'.format(i), Z)

run(Z, N, mrun)  # run ensemble (mrun = maxruns)

D_en, D = dataensemble(N, n_p=9, n_i=4)  # assembly data ensembles D

with open('./esmda_results/D_en_{}'.format(i), 'wb') as fp:  # save ensemble at iteration i
    pickle.dump(D_en, fp)
np.save('./esmda_results/D_{}.npy'.format(i), D)

ond[:, i] = ndm(D, dobs_noise, Cd)  # compute obj
# save ond
np.save('./esmda_results/ond_{}.npy'.format(i), ond)

print('done')

plt.boxplot(ond), plt.xlabel('iterations'), plt.ylabel('$O_{N_{d}}$'), plt.show(), plt.yscale('log')

with open('./esmda_results/D_en_0', 'rb') as fp:  # save ensemble at iteration i
    D_en_0 = pickle.load(fp)

plt.figure()
well_id = 0
plt.plot(D_en_0[0], D_en_0[2][:,well_id,:], color=(0.5,0.5,0.5))
plt.plot(D_en[0], D_en[2][:,well_id,:], color='b')
plt.plot(H_en[0], H_en[2][:,well_id,:], 'or')


