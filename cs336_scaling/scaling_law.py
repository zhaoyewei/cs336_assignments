#scaling_laws

from scipy
import math
from scipy.optimize import curve_fit
import numpy as np
C_total = 2e18
def train_api(num_layer,d_model):
	raise NotImplementedError()

def get_leagel_params(N):
	num_layers = 12
	d_model = int(math.sqrt(N/num_layers/12))
    actual_N = 12 * num_layers * d_model ** 2
	return num_layers,d_model, actual_N

CN_list = []
for C_i in [1e16,5*1e15, 1e17, 5*1e17, 1e18]:
	# Train under C_i
	loss_min = float("inf")
	N_best = None
    N_start = C_i/120
	for N_i in [0.5 * N_start, 0.75 * N_start, N_start,1.25 * N_start, 1.5*N_start]:
		# Train Under C_i and N_i
        num_layers,d_model,actual_N = get_leagel_params(N_i)
		N_i_min_loss = train_api(num_layer=num_layers,d_model=d_model,compute_budge=C_i)
		if loss_min > N_i_min_loss:
			loss_min = N_i_min_loss
			N_best = N_i
	CN_list.append((C_i,N_best,loss_min))
Cs = np.array([C_i for (C_i,N_i,loss_min) in CN_list])
Ns = np.array([N_i for (C_i, N_i,loss_min) in CN_list])
Ls = np.array([loss_min for (C_i,N_i,loss_min) in CN_list])
def power_law(x,k,alpha):
	return k * x ** alpha
k,alpha = curve_fit(power_law,Cs,Ns)[0]
loss_k,loss_alpha = curve_fit(power_law,Cs,Ls)[0]
N_total = power_law(C_total,k,alpha)
target_loss = power_law(C_total,loss_k,loss_alpha)
# N_total = 12 * num_layer * d_model ** 2
