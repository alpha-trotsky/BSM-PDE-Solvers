import numpy as np
from scipy.stats import norm

def analytical_solution_BSM(S, K, T, r, sigma, option_type):
    """BSM Inputs:
    S: stock price
    K: strike price
    T: time to maturity
    r: risk-free rate
    sigma: volatility
    
    
    Formula:
    --------
    C(S,t) = S₀N(d₁) - Ke^(-rT)N(d₂)
    
    Where:
    d₁ = [ln(S₀/K) + (r + σ²/2)T] / (sigma√T)
    d₂ = d₁ - sigma√T"""
    S = np.asarray(S)
    K = np.asarray(K)
    T = np.asarray(T)
    r = np.asarray(r)
    sigma = np.asarray(sigma)
    option_type = option_type.lower()

    # Handle edge cases
    if np.any(T <= 0):
        raise ValueError("Time to maturity must be positive")
    if np.any(sigma <= 0):
        raise ValueError("Volatility must be positive")
    if np.any(S <= 0):
        raise ValueError("Stock price must be positive")
    if np.any(K <= 0):
        raise ValueError("Strike price must be positive")
    if np.any(r < 0):
        raise ValueError("Risk-free rate must be non-negative")
    
    
    # calculate d1 and d2
    d1 = (np.log(S/K) + (r + 0.5 * sigma**2) * (T)) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    # calculate BSM price
    if option_type == 'call':
        BSM_price = S * norm.cdf(d1) - K * np.exp(-r * (T)) * norm.cdf(d2)
    elif option_type == 'put':
        BSM_price = K * np.exp(-r * (T)) * norm.cdf(-d2) - S * norm.cdf(-d1)
    else:
        raise ValueError("Invalid option type")


    return BSM_price 

def implied_volatility_BSM(S, K, T, r, price, option_type):
    """Implied Volatility Inputs:
    S: stock price
    K: strike price
    T: time to maturity
    r: risk-free rate
    price: option price
    option_type: 'call' or 'put'
    """
    S = np.asarray(S)
    K = np.asarray(K)
    price = np.asarray(price)
    T = np.asarray(T)
    r = np.asarray(r)
    option_type = option_type.lower()


    return IV
