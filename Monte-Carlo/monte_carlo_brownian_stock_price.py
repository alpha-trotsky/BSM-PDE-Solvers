import numpy as np
import matplotlib.pyplot as plt

# Define the parameters for the simulation
initial_price = 100   # Initial stock price
mu = 0.0005           # Daily expected return (mean of log-returns)
sigma = 0.03        # Daily volatility (std of log-returns)
days = 100        # Number of trading days in a year
simulations = 10000    # Number of Monte Carlo simulations
paths_graphed = 1000
#np.random.seed(42)    # For reproducibility (optional)

# Function to simulate stock price using Geometric Brownian Motion (GBM)
def simulate_stock_price(initial_price, mu, sigma, days, simulations):
    price_paths = np.zeros((simulations, days))
    price_paths[:, 0] = initial_price
    drift = (mu - 0.5 * sigma**2)
    price_paths_graph = np.zeros((simulations, days))
    for i in range(1, days):
        z = np.random.normal(loc=0.0, scale=1.0, size=simulations)
        # Discrete-time GBM update: S_t+1 = S_t * exp(drift + sigma * z)
        price_paths[:, i] = price_paths[:, i - 1] * np.exp(drift + sigma * z)
    
    final_prices = price_paths[:, days-1]
    price_paths_graph = price_paths[:1000, :]
    return price_paths, final_prices, price_paths_graph

# Run the simulation
simulated_prices, sim_final_prices, simulated_prices_graph = simulate_stock_price(initial_price, mu, sigma, days, simulations)

# Plotting the results
plt.figure(figsize=(10, 6))
plt.plot(simulated_prices_graph.T, color='blue', alpha=0.1)  # Transpose to plot each simulation
plt.title('Monte Carlo Simulation of Stock Price Movement')
plt.xlabel('Days')
plt.ylabel('Stock Price')
plt.show()

#final price 
max_price = np.max(sim_final_prices)
mean_final_price = np.mean(sim_final_prices)
median_final = np.median(sim_final_prices)
print(f"mean final price: {mean_final_price}")
print(f"median final price: {median_final}")
mean_expected = initial_price * np.exp(mu * days)
print(f"mean expected price: {mean_expected}")
twice_initial = 2*initial_price
# plotting the histogram 
plt.figure(figsize=(10,6))
plt.hist(sim_final_prices, bins = max(16, round(max_price/twice_initial)), color='skyblue', edgecolor = 'black', alpha = 0.7)
plt.title("Histogram of Final Price Distribution")
plt.xlabel('Final Price')
plt.ylabel('Frequency')
plt.grid(axis = "y", alpha = 0.5)
plt.show()