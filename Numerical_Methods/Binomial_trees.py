"""
Cox–Ross–Rubinstein binomial tree solver for the Black–Scholes–Merton model.

Builds a recombining price lattice with risk-neutral up/down factors
u = exp(σ√dt), d = 1/u, and backward-induction option valuation.
Supports European and American exercise for both calls and puts.

Common parameters across all functions:
  S     : current asset price
  K     : strike price
  r     : continuously compounded risk-free rate
  sigma : annualised volatility
  T     : time to expiration (years)
  N     : number of time steps in the tree
  option_type : 'call' or 'put'
  exercise    : 'european' or 'american'
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from time import perf_counter


def binomial_tree(S, K, r, sigma, T, N, option_type='call', exercise='european'):
    """
    Build and price an option using a Cox-Ross-Rubinstein binomial tree.

    Inputs:
    - S: spot price
    - K: strike
    - r: risk-free rate
    - sigma: volatility
    - T: time to maturity (years)
    - N: number of time steps in the tree
    - option_type: 'call' or 'put'
    - exercise: 'european' or 'american'

    Returns a dict with keys:
    - 'price': option price at t=0
    - 'stock_tree': (N+1)x(N+1) array of stock prices
    - 'option_tree': (N+1)x(N+1) array of option values
    - 'params': dict with u, d, p, dt used
    """

    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)

    #Stock Price Tree
    stock_tree = np.zeros((N+1, N+1))
    for i in range(N+1):
        for j in range(i+1):
            stock_tree[j, i] = S * (u ** (i-j)) * (d ** j)

    #Option Value Tree
    option_tree = np.zeros((N+1, N+1))
    
    #Final Payoff
    if option_type == 'call':
        option_tree[:, N] = np.maximum(stock_tree[:, N] - K, 0)
    else:  # put
        option_tree[:, N] = np.maximum(K - stock_tree[:, N], 0)

    #Working Backwards to Current Option
    for i in range(N-1, -1, -1):
        for j in range(i+1):
            hold_value = np.exp(-r * dt) * (p * option_tree[j, i+1] + (1-p) * option_tree[j+1, i+1])
            
            if exercise == 'american':
                if option_type == 'call':
                    exercise_value = stock_tree[j, i] - K
                else:  # put
                    exercise_value = K - stock_tree[j, i]
                option_tree[j, i] = max(hold_value, exercise_value)
            else:  # european
                option_tree[j, i] = hold_value

    return {
        'price': option_tree[0, 0],
        'stock_tree': stock_tree,
        'option_tree': option_tree,
        'params': {'u': u, 'd': d, 'p': p, 'dt': dt}
    }

    #Plotting the Binomial Tree
def plot_tree(tree, title="Binomial Tree", max_steps=10):
    """
    Plot a binomial tree matrix (stock or option values) for visual inspection.

    - `tree` should be a square (N+1)x(N+1) array produced by `binomial_tree`.
    - `max_steps` limits the horizontal depth shown to keep figures readable.
    """
    N = tree.shape[1] - 1
    display_N = min(N, max_steps)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
        #Plot nodes and edges
    for i in range(display_N + 1):
        for j in range(i + 1):
            x = i
            y = i - 2*j  # Center the tree vertically
            
            # Plot node
            ax.scatter(x, y, s=500, c='lightblue', edgecolors='black', zorder=3)
            ax.text(x, y, f'{tree[j, i]:.2f}', ha='center', va='center', fontsize=8, zorder=4)
            
            # Plot edges to next nodes
            if i < display_N:
                # Up move
                ax.plot([x, x+1], [y, y+1], 'g-', alpha=0.5, zorder=1)
                # Down move
                ax.plot([x, x+1], [y, y-1], 'r-', alpha=0.5, zorder=1)
    
    ax.set_title(title)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Up - Down Moves')
    ax.set_xlim(-0.5, display_N + 0.5)
    plt.tight_layout()
    plt.show()


#Plotting option prices
def plot_option_prices(S, K, r, sigma, T, N, option_type='call', exercise='european'):
    """
    Compute option price via binomial tree across a range of stock prices and plot.

    Useful to visualize how the option price depends on S and compare to intrinsic.
    """
    stock_prices = np.linspace(S * 0.5, S * 1.5, 50)
    option_prices = []
    
    for s in stock_prices:
        result = binomial_tree(s, K, r, sigma, T, N, option_type, exercise)
        option_prices.append(result['price'])
    
    #Comparison
    if option_type == 'call':
        intrinsic = np.maximum(stock_prices - K, 0)
    else:
        intrinsic = np.maximum(K - stock_prices, 0)
    
    plt.figure(figsize=(10, 6))
    plt.plot(stock_prices, option_prices, 'b-', linewidth=2, label='Option Price')
    plt.plot(stock_prices, intrinsic, 'r--', linewidth=1.5, label='Intrinsic Value')
    plt.axvline(x=K, color='gray', linestyle=':', alpha=0.7, label=f'Strike (K={K})')
    plt.xlabel('Stock Price')
    plt.ylabel('Option Price')
    plt.title(f'{exercise.capitalize()} {option_type.capitalize()} Option Price vs Stock Price')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

#Analytical Solution for Comparsion 
def black_scholes(S, K, r, sigma, T, option_type='call'):
    """
    Closed-form Black–Scholes price for European call/put (vectorized).
    """
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    
    if option_type == 'call':
        price = S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    else:
        price = K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
    return price

def binomial_convergence_analysis(S, K, r, sigma, T, option_type='call', max_N=300,
                                  repeats=5, warmup=True):
    """Analyze how binomial tree converges to Black-Scholes as N increases"""
    bs_price = black_scholes(S, K, r, sigma, T, option_type)
    
    # Warmup: one call to reduce first-run timing noise
    if warmup:
        _ = binomial_tree(S, K, r, sigma, T, 10, option_type, 'european')

    steps = list(range(10, max_N+1, 5))
    bt_prices = []
    errors = []
    times = []

    
    for n in steps:
        run_times = []
        run_prices = []

        for _ in range(repeats):
            t0 = perf_counter()
            result = binomial_tree(S, K, r, sigma, T, n, option_type, 'european')
            t1 = perf_counter()

            run_times.append(t1 - t0)
            run_prices.append(result['price'])

        t_med = float(np.median(run_times))
        p_med = float(np.median(run_prices))

        times.append(t_med)
        bt_prices.append(p_med)
        errors.append(p_med - bs_price)

    # Plot convergence
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    #Price convergence
    axes[0, 0].plot(steps, bt_prices, 'b-', linewidth=1.5, label='Binomial Tree')
    axes[0, 0].axhline(y=bs_price, color='r', linestyle='--', label=f'Black-Scholes: {bs_price:.4f}')
    axes[0, 0].set_xlabel('Number of Steps (N)')
    axes[0, 0].set_ylabel('Option Price')
    axes[0, 0].set_title('Price Convergence')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    #Error vs N
    axes[0, 1].plot(steps, errors, 'b-', linewidth=1.5)
    axes[0, 1].axhline(y=0, color='r', linestyle='--')
    axes[0, 1].set_xlabel('Number of Steps (N)')
    axes[0, 1].set_ylabel('Error (BT - BS)')
    axes[0, 1].set_title('Pricing Error')
    axes[0, 1].grid(True, alpha=0.3)
    
    #Absolute error vs N
    abs_errors = np.abs(errors)
    axes[1, 0].loglog(steps, abs_errors, 'b-', linewidth=1.5)
    axes[1, 0].set_xlabel('Number of Steps (N)')
    axes[1, 0].set_ylabel('|Error|')
    axes[1, 0].set_title('Absolute Error (Log-Log Scale)')
    axes[1, 0].grid(True, alpha=0.3)
    
    #Error statistics table
    axes[1, 1].axis('off')
    stats_text = f"""
    Error Analysis Summary
    ----------------------
    Black-Scholes Price: {bs_price:.6f}
    
    Binomial Tree (N={steps[-1]}): {bt_prices[-1]:.6f}
    Final Error: {errors[-1]:.6f}
    Final |Error|: {abs_errors[-1]:.6f}
    Final % Error: {100*abs_errors[-1]/bs_price:.4f}%
    
    Min |Error|: {min(abs_errors):.6f} (N={steps[np.argmin(abs_errors)]})
    Max |Error|: {max(abs_errors):.6f} (N={steps[np.argmax(abs_errors)]})
    
    Convergence Rate: O(1/N)
    """
    axes[1, 1].text(0.1, 0.5, stats_text, fontsize=11, family='monospace', va='center')
    
    plt.suptitle(f'Convergence Analysis: European {option_type.capitalize()}', fontsize=14)
    plt.tight_layout()
    plt.show()

    N_list = steps
    estimates = bt_prices
    abs_errs = np.abs(errors)

    return (
        np.array(N_list, dtype=float),
        np.array(times, dtype=float),
        np.array(abs_errs, dtype=float),
        np.array(estimates, dtype=float),
    )


#Table for Error Analysis 
def error_analysis_table(S, K, r, sigma, T):
    """
    Print a small tabular summary comparing Binomial and Black–Scholes prices
    for a range of `N` values and both calls and puts.
    """
    print("\n" + "="*80)
    print("ERROR ANALYSIS: Binomial Tree vs Black-Scholes")
    print("="*80)
    print(f"Parameters: S={S}, K={K}, r={r}, sigma={sigma}, T={T}")
    print("="*80)
    
    for opt_type in ['call', 'put']:
        bs_price = black_scholes(S, K, r, sigma, T, opt_type)
        print(f"\n{opt_type.upper()} OPTION (Black-Scholes = {bs_price:.6f})")
        print("-"*60)
        print(f"{'N':>8} {'BT Price':>12} {'Error':>12} {'|Error|':>12} {'% Error':>10}")
        print("-"*60)
        
        for n in [10, 25, 50, 100, 200, 500]:
            result = binomial_tree(S, K, r, sigma, T, n, opt_type, 'european')
            error = result['price'] - bs_price
            abs_err = abs(error)
            pct_err = 100 * abs_err / bs_price
            print(f"{n:>8} {result['price']:>12.6f} {error:>12.6f} {abs_err:>12.6f} {pct_err:>9.4f}%")

#Looking at American VS European 
def american_vs_european(S, K, r, sigma, T, N=100):
    """
    Compare option prices (and American premium) between American and European
    exercise for calls and puts using a binomial tree with `N` steps.

    Returns a dict with `{ 'call': {...}, 'put': {...} }` containing numeric results.
    """
    results = {}
    for opt_type in ['call', 'put']:
        euro = binomial_tree(S, K, r, sigma, T, N, opt_type, 'european')
        amer = binomial_tree(S, K, r, sigma, T, N, opt_type, 'american')
        bs = black_scholes(S, K, r, sigma, T, opt_type)
        results[opt_type] = {'european': euro['price'], 'american': amer['price'], 'bs': bs}
    
    print("\n" + "="*70)
    print("AMERICAN vs EUROPEAN COMPARISON")
    print("="*70)
    print(f"Parameters: S={S}, K={K}, r={r}, sigma={sigma}, T={T}, N={N}")
    print("-"*70)
    print(f"{'Type':>6} {'European':>12} {'American':>12} {'Premium':>12} {'B-S':>12}")
    print("-"*70)
    for opt_type in ['call', 'put']:
        r_dict = results[opt_type]
        premium = r_dict['american'] - r_dict['european']
        print(f"{opt_type:>6} {r_dict['european']:>12.6f} {r_dict['american']:>12.6f} {premium:>12.6f} {r_dict['bs']:>12.6f}")
    print("-"*70)
    print("Note: American call premium = 0 for non-dividend stocks")
    
    return results

##Binomial Greeks
def binomial_delta_gamma(S, K, r, sigma, T, N, option_type='call'):
    """
    Estimate delta and gamma from the binomial tree using the first two time columns.

    This uses finite differences on the early nodes of the tree and returns (delta, gamma).
    """
    tree = binomial_tree(S, K, r, sigma, T, N, option_type, exercise='european')

    V = tree['option_tree']
    S_tree = tree['stock_tree']

    # First step values
    V_up = V[0, 1]
    V_down = V[1, 1]

    S_up = S_tree[0, 1]
    S_down = S_tree[1, 1]

    # Delta
    delta = (V_up - V_down) / (S_up - S_down)

    # Second step values (for Gamma)
    V_uu = V[0, 2]
    V_ud = V[1, 2]
    V_dd = V[2, 2]

    S_uu = S_tree[0, 2]
    S_ud = S_tree[1, 2]
    S_dd = S_tree[2, 2]

    delta_up = (V_uu - V_ud) / (S_uu - S_ud)
    delta_down = (V_ud - V_dd) / (S_ud - S_dd)

    gamma = (delta_up - delta_down) / ((S_uu - S_dd) / 2)

    return delta, gamma

#Vega
def binomial_vega(S, K, r, sigma, T, N, option_type='call', vol_bump=1e-3):
    """
    Estimate vega via symmetric bump-and-reprice on `sigma`.

    Builds two binomial trees at sigma ± vol_bump and returns
    the central-difference approximation of dV/dsigma.
    """
    price_up = binomial_tree(S, K, r, sigma + vol_bump, T, N, option_type, exercise='european')['price']
    price_down = binomial_tree(S, K, r, sigma - vol_bump, T, N, option_type, exercise='european')['price']

    vega = (price_up - price_down) / (2 * vol_bump)
    return vega


def binomial_greeks(S, K, r, sigma, T, N, option_type='call', vol_bump=1e-3):
    """
    Compute price, Delta, Gamma, and Vega for a European option using the
    binomial tree. Delta and Gamma come from early-node finite differences;
    Vega from bump-and-reprice.

    Returns a dict with keys 'price', 'delta', 'gamma', 'vega'.
    """
    result = binomial_tree(S, K, r, sigma, T, N, option_type, exercise='european')

    price = result['price']
    delta, gamma = binomial_delta_gamma(S, K, r, sigma, T, N, option_type)
    vega = binomial_vega(S, K, r, sigma, T, N, option_type, vol_bump)

    return {
        'price': price,
        'delta': delta,
        'gamma': gamma,
        'vega': vega
    }

#Black-Scholes Greeks over an array
def bs_greeks_arrays(S_array, K, T, r, sigma, option_type='call'):
    """
    Vectorized closed-form BSM Delta, Gamma, and Vega over an array of spot prices.

    Returns (delta, gamma, vega) arrays matching the shape of S_array.
    Vega is per unit volatility.
    """
    S_array = np.array(S_array)
    d1 = (np.log(S_array/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)

    if option_type == 'call':
        delta = norm.cdf(d1)
    else:
        delta = norm.cdf(d1) - 1

    gamma = norm.pdf(d1) / (S_array * sigma * np.sqrt(T))
    vega = S_array * norm.pdf(d1) * np.sqrt(T)

    return delta, gamma, vega

#Greek arrays vs S for coarse and fine binomial grids ----
def binomial_greeks_arrays_vs_S(S_min, S_max, K, T, r, sigma,
                                N_coarse=100, N_fine=300, option_type='call', vol_bump=1e-3):
    """
    Compute Delta, Gamma, and Vega across a range of spot prices using two
    tree resolutions (coarse and fine) for comparison.

    Returns an 8-tuple:
      (S_grid_coarse, delta_c, gamma_c, vega_c,
       S_grid_fine,   delta_f, gamma_f, vega_f)
    """
    # Grids
    S_grid_coarse = np.linspace(S_min, S_max, N_coarse)
    S_grid_fine = np.linspace(S_min, S_max, N_fine)

    #Arrays
    delta_c, gamma_c, vega_c = [], [], []
    delta_f, gamma_f, vega_f = [], [], []

    #Coarse 
    for S in S_grid_coarse:
        g = binomial_greeks(S, K, r, sigma, T, N_coarse, option_type, vol_bump)
        delta_c.append(g['delta'])
        gamma_c.append(g['gamma'])
        vega_c.append(g['vega'])

    #Fine 
    for S in S_grid_fine:
        g = binomial_greeks(S, K, r, sigma, T, N_fine, option_type, vol_bump)
        delta_f.append(g['delta'])
        gamma_f.append(g['gamma'])
        vega_f.append(g['vega'])

    return (S_grid_coarse, np.array(delta_c), np.array(gamma_c), np.array(vega_c),
            S_grid_fine, np.array(delta_f), np.array(gamma_f), np.array(vega_f))

def plot_binomial_greeks_vs_bs(S_min, S_max, K, T, r, sigma,
                               N_coarse=100, N_fine=300, option_type='call', vol_bump=1e-3):
    """
    Three-panel figure comparing binomial tree Greeks (coarse and fine grids)
    against closed-form BSM values across the spot-price range [S_min, S_max].

    Panels: Delta vs S, Gamma vs S, Vega vs S.
    """
    #Compute Greeks arrays
    S_c, d_c, g_c, v_c, S_f, d_f, g_f, v_f = binomial_greeks_arrays_vs_S(
        S_min, S_max, K, T, r, sigma,
        N_coarse=N_coarse, N_fine=N_fine, option_type=option_type, vol_bump=vol_bump
    )

    d_bs_c, g_bs_c, v_bs_c = bs_greeks_arrays(S_c, K, T, r, sigma, option_type)
    d_bs_f, g_bs_f, v_bs_f = bs_greeks_arrays(S_f, K, T, r, sigma, option_type)

    #3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    #Delta
    axes[0].plot(S_c, d_c, label=f"Binomial coarse (N={N_coarse})")
    axes[0].plot(S_f, d_f, label=f"Binomial fine (N={N_fine})")
    axes[0].plot(S_f, d_bs_f, '--', label="BSM truth")
    axes[0].set_title("Delta vs S")
    axes[0].set_xlabel("S")
    axes[0].set_ylabel("Delta")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    #Gamma
    axes[1].plot(S_c, g_c, label=f"Binomial coarse (N={N_coarse})")
    axes[1].plot(S_f, g_f, label=f"Binomial fine (N={N_fine})")
    axes[1].plot(S_f, g_bs_f, '--', label="BSM truth")
    axes[1].set_title("Gamma vs S")
    axes[1].set_xlabel("S")
    axes[1].set_ylabel("Gamma")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    #Vega
    axes[2].plot(S_c, v_c, label=f"Binomial coarse (N={N_coarse})")
    axes[2].plot(S_f, v_f, label=f"Binomial fine (N={N_fine})")
    axes[2].plot(S_f, v_bs_f, '--', label="BSM truth")
    axes[2].set_title("Vega vs S")
    axes[2].set_xlabel("S")
    axes[2].set_ylabel("Vega")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    plt.show()

# Example usage
if __name__ == "__main__":

    S = 130
    K = 100
    r = 0.03
    sigma = 0.2
    T = 1.0
    N = 100

    print("\n=== Running Deep ITM Call ===")
    result = binomial_tree(S, K, r, sigma, T, N, option_type='put', exercise='american')
    print(f"Option Price: {result['price']:.4f}")


    small_result = binomial_tree(S, K, r, sigma, T, 5, option_type='put', exercise='american')
    plot_tree(small_result['stock_tree'], title="Stock Price Tree (Deep ITM Call)")
    plot_tree(small_result['option_tree'], title="Option Value Tree (Deep ITM Call)")
    plot_option_prices(S, K, r, sigma, T, N, option_type='call', exercise='european')

    error_analysis_table(S, K, r, sigma, T)
    binomial_convergence_analysis(S, K, r, sigma, T, option_type='call', max_N=200)
    american_vs_european(S, K, r, sigma, T, N=N)

    greeks = binomial_greeks(S, K, r, sigma, T, N, option_type='call')
    print("EUROPEAN BINOMIAL GREEKS")
    print("-" * 40)
    print(f"Price : {greeks['price']:.6f}")
    print(f"Delta : {greeks['delta']:.6f}")
    print(f"Gamma : {greeks['gamma']:.6f}")
    print(f"Vega  : {greeks['vega']:.6f}")

    S_min = 50
    S_max = 200
    plot_binomial_greeks_vs_bs(S_min, S_max, K, T, r, sigma, N_coarse=100, N_fine=300, option_type='call')



    binomial_convergence_analysis(S, K, r, sigma, T, 'call', max_N=200,repeats=5, warmup=True)
    american_vs_european(S, K, r, sigma, T, N)

    #Plotting error against time for convergence analysis 
    _, times, errors, _ = binomial_convergence_analysis(S, K, r, sigma, T, option_type='call', max_N=300,
                                  repeats=5, warmup=True)
    plt.figure(figsize=(10,6))
    plt.loglog(times, errors, 'b-', linewidth=1.5)
    plt.xlabel('Computation Time (seconds)')
    plt.ylabel('Absolute Error')
    plt.title('Binomial Tree: Error vs Computation Time')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
