import numpy as np 
import matplotlib.pyplot as plt
from scipy.stats import norm
#### ADDDDD HISTOGRAM 
#BSM inputs 
S_0 = 100 #Current Stock Price
K = 110 #Strike Price 
T = 1 #Time to Maturity, in years 

r = 0.03 #risk-free interest rate 
sigma = 0.8 #volatility of the stock, annualized 
N_steps = 252 # number of steps 
N_paths = 10000 # number of runs
paths_graphed = 10000 #number of price paths graphed 


#Monte-Carlo simulation of the stock price based on the BSM assumptions
def simulate_stock_price(S_0, T, N_paths, N_steps, r, sigma, paths_graphed):
    dt = T/N_steps #step size
    S = np.zeros((N_paths, N_steps)) #[paths, time]
    S[:, 0] = S_0

    for t in range(0, N_steps-1):
        Z = np.random.normal(loc=0.0, scale=1.0, size=N_paths)
        S[:, t+1] = S[:, t] * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)
    
    S_graph = S[:paths_graphed, :]
    S_final = S[:, N_steps-1]
    return S, S_graph, S_final

#Simulation of the Stock Price 
S_simulated, S_graphed, S_final_simulated = simulate_stock_price(S_0, T, N_paths, N_steps, r, sigma, paths_graphed)
print(f"mean price: {np.mean(S_final_simulated)}")
#
#Option Payoff Computation
def european_option_price_mc(S_final, K):
    call_payoff = np.maximum(S_final - K, 0)
    put_payoff = np.maximum(K - S_final, 0)
    call_price = np.mean(call_payoff) * np.exp(-r*T) #rate adjusted mean payoff from all paths for a call
    put_price = np.mean(put_payoff) * np.exp(-r*T)  #rate adjusted mean payoff from all paths for a put

    num_call_ITM = np.sum(S_final > K)
    call_ITM_factor = num_call_ITM/len(S_final)
    num_put_ITM = np.sum(S_final < K)
    put_ITM_factor = num_put_ITM/len(S_final)

    return call_price, put_price, call_ITM_factor, put_ITM_factor

mc_call_price, mc_put_price, call_fraction, put_fraction = european_option_price_mc(S_final_simulated, K)

print(f"Monte-Carlo Call Price: {mc_call_price}")
print(f"Monte-Carlo Put Price: {mc_put_price}")
print(f"Fraction of Call Options In-The-Money: {call_fraction*100:.2f}%")
print(f"Fraction of Put Options In-The-Money: {put_fraction*100:.2f}%")

#Price Paths Plot
plt.figure(figsize=(10, 6))
plt.plot(S_graphed.T, color='blue', alpha=0.1)  # Transpose to plot each simulation
plt.title('Monte Carlo Simulation of Stock Price Movement')
plt.xlabel('Days')
plt.ylabel('Stock Price')
plt.show()


#Convergence Analysis
def bsm_call_price(S, K, T, r, sigma):
    """Analytical Black-Scholes-Merton Call Price"""
    d1 = (np.log(S/K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return call_price

C_true = bsm_call_price(S_0, K, T, r, sigma)
print(f"Analytical BSM Call Price: {C_true}")

N_paths_list = [100, 500, 1000, 5000, 10000, 50000, 100000, 500000, 1000000]
def convergence_analysis(S_0, K, T, r, sigma, N_steps, N_paths_list):
    errors = []
    estimates = []
    C_true = bsm_call_price(S_0, K, T, r, sigma)

    for N_paths in N_paths_list:
        _, _, S_final = simulate_stock_price(S_0, T, N_paths, N_steps, r, sigma, paths_graphed=0)
        mc_call_price,_,_,_ = european_option_price_mc(S_final, K)
        estimates.append(mc_call_price)
        error = abs(mc_call_price - C_true)
        errors.append(error)
    return np.array(estimates), np.array(errors)

#Graphing Convergence Results
estimates, errors = convergence_analysis(S_0, K, T, r, sigma, N_steps, N_paths_list)
plt.figure(figsize=(10, 6))
plt.loglog(N_paths_list, errors, marker='o')
plt.xlabel('Number of Monte Carlo Paths')
plt.ylabel('Absolute Error in Call Price')
plt.title('Convergence of Monte Carlo Call Price Estimate')
plt.grid(True, which="both", ls="--")
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(N_paths_list, estimates, marker='o', label='MC Estimate')
plt.axhline(y=C_true, color='r', linestyle='--', label='Analytical BSM Price')
plt.xscale('log')      
plt.xlabel('Number of Monte Carlo Paths')
plt.ylabel('Call Price Estimate')
plt.title('Monte Carlo Call Price Estimate vs Analytical BSM Price')
plt.legend()
plt.grid(True, which="both", ls="--")
plt.show()


