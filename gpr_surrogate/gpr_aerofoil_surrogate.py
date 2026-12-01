#AERO40041 - Coursework 1 - GPR surrogates of aerofoil CL, CD and CD/CL
#Data: 20 LHS samples of (p, t) with CFD results, columns = sample, m, p, t, CD, CL

# Gaussian Process   
    
import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF

#load data 
data = np.loadtxt("doeList.dat")

q1 = data[:, 2]   # p̄p = q1
q2 = data[:, 3]   # t̄t = q2
CD = data[:, 4]
CL = data[:, 5]
ratio = CD / CL


qTrain = np.column_stack((q1, q2))
fTrain_CD = CD
fTrain_CL = CL
fTrain_R  = ratio

#Define GP and train 
kernel = 1 * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2))

gpr_CD = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10)
gpr_CL = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10)
gpr_R  = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10)

gpr_CD.fit(qTrain, fTrain_CD)
gpr_CL.fit(qTrain, fTrain_CL)
gpr_R.fit(qTrain,  fTrain_R)

# Create test points qTest and predict the mean and standard deviation 
# 50x50 grid over the admissible range
q1_min, q1_max = 1.5, 5.0
q2_min, q2_max = 12.0, 25.0
nq1 = nq2 = 50

Q1Test, Q2Test = np.meshgrid(np.linspace(q1_min, q1_max, nq1),np.linspace(q2_min, q2_max, nq2))
qTest = np.column_stack((Q1Test.ravel(), Q2Test.ravel()))

f_CD_mean, f_CD_sdev = gpr_CD.predict(qTest, return_std=True)
f_CL_mean, f_CL_sdev = gpr_CL.predict(qTest, return_std=True)
f_R_mean,  f_R_sdev  = gpr_R.predict(qTest,  return_std=True)

#Reshape to grid for contour plotting
def grid(Z):
    return Z.reshape(nq2, nq1)

CD_mean = grid(f_CD_mean); CD_std = grid(f_CD_sdev)
CL_mean = grid(f_CL_mean); CL_std = grid(f_CL_sdev)
R_mean  = grid(f_R_mean ); R_std  = grid(f_R_sdev )

# plotting each contour plot as a function 
def plot_qoi(meanZ, stdZ, title_prefix):
    plt.figure(figsize=(11,4))
    # Mean
    plt.subplot(1,2,1)
    plt.title(f'{title_prefix} – Mean')
    cs1 = plt.contourf(Q1Test, Q2Test, meanZ, levels=50)
    plt.colorbar(cs1)
    plt.plot(q1, q2, 'or', ms=3)  # training points
    plt.xlabel('$q_1$'); plt.ylabel('$q_2$')
    # Std
    plt.subplot(1,2,2)
    plt.title(f'{title_prefix} – Standard deviation')
    cs2 = plt.contourf(Q1Test, Q2Test, stdZ, levels=50)
    plt.colorbar(cs2)
    plt.plot(q1, q2, 'or', ms=3)
    plt.xlabel('$q_1$'); plt.ylabel('$q_2$')
    plt.tight_layout()

plot_qoi(CL_mean, CL_std, 'CL (GPR)')
plot_qoi
plot_qoi(CD_mean, CD_std, 'CD (GPR)')
plot_qoi
plot_qoi(R_mean, R_std, 'CD/CL (GPR)')
plot_qoi

plt.show()
