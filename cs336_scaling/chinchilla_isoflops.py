import numpy as np
import scipy
from scipy.optimize import curve_fit
import json
with open('data/isoflops_curves.json','r') as f:
    data = json.load(f)

#budge:{parameters,loss}
NCL_dict = {}
for data_line in data:
    parameters = data_line["parameters"]
    compute_budget = data_line["compute_budget"]
    final_loss = data_line["final_loss"]
    if compute_budget not in NCL_dict:
        NCL_dict[compute_budget] = (parameters,final_loss)
    else:
        saved_parameters,saved_final_loss = NCL_dict[compute_budget] 
        if saved_final_loss > final_loss:
            NCL_dict[compute_budget] = (parameters,final_loss)

Ns = np.array([parameters for compute_budget,(parameters,final_loss) in NCL_dict.items()])
Cs = np.array([compute_budget for compute_budget,(parameters,final_loss)in NCL_dict.items()])
Ds = Cs/(6*Ns)

def power_law(x,k,alpha): return k * (x ** alpha)
kc,alpha = curve_fit(power_law,Cs,Ns)[0]
kd,beta = curve_fit(power_law,Cs,Ds)[0]

def NC(x): return power_law(x,kc,alpha)
def DC(x): return power_law(x,kd,beta)

N_flops = 1e23
print(f"Compute Budge:{N_flops}, corresponding Paraemeters: {NC(N_flops)}, corresponding dataset tokens {DC(N_flops)}")
N_flops = 1e24
print(f"Compute Budge:{N_flops}, corresponding Parameters: {NC(N_flops)}, corresponding dataset tokens {DC(N_flops)}")