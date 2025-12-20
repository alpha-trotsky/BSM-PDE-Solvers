import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

'''
Input Variables:
S - current asset price
K - Strike Price
r - Risk Free Interest Rate
sigma - Volatility 
T - Time to Expiration (years)
N - number of steps of the tree
option_type - 'call' or 'put'
exercise - 'european' or 'american'
'''

def binomial_tree(S, K, r, sigma, T, N, option_type='call', exercise='european'):
    
    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)

    # Generate the stock price tree
    stock_tree = np.zeros((N+1, N+1))
    for i in range(N+1):
        for j in range(i+1):
            stock_tree[j, i] = S * (u ** (i-j)) * (d ** j)

    # Generate the option value tree
    option_tree = np.zeros((N+1, N+1))
    
    # Terminal payoff
    if option_type == 'call':
        option_tree[:, N] = np.maximum(stock_tree[:, N] - K, 0)
    else:  # put
        option_tree[:, N] = np.maximum(K - stock_tree[:, N], 0)

    # Backward induction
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


def plot_tree(tree, title="Binomial Tree", max_steps=10):
    """Plot a binomial tree. Use max_steps to limit display for large trees."""
    N = tree.shape[1] - 1
    display_N = min(N, max_steps)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot nodes and edges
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


def plot_option_prices(S, K, r, sigma, T, N, option_type='call', exercise='european'):
    """Plot option price vs stock price."""
    stock_prices = np.linspace(S * 0.5, S * 1.5, 50)
    option_prices = []
    
    for s in stock_prices:
        result = binomial_tree(s, K, r, sigma, T, N, option_type, exercise)
        option_prices.append(result['price'])
    
    # Intrinsic value for comparison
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


def black_scholes(S, K, r, sigma, T, option_type='call'):
    """Analytical Black-Scholes price for European options."""
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    
    if option_type == 'call':
        price = S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    else:
        price = K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)
    return price


def convergence_analysis(S, K, r, sigma, T, option_type='call', max_N=200):
    """Analyze how binomial tree converges to Black-Scholes as N increases."""
    bs_price = black_scholes(S, K, r, sigma, T, option_type)
    
    steps = list(range(10, max_N+1, 5))
    bt_prices = []
    errors = []
    
    for n in steps:
        result = binomial_tree(S, K, r, sigma, T, n, option_type, 'european')
        bt_prices.append(result['price'])
        errors.append(result['price'] - bs_price)
    
    # Plot convergence
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Price convergence
    axes[0, 0].plot(steps, bt_prices, 'b-', linewidth=1.5, label='Binomial Tree')
    axes[0, 0].axhline(y=bs_price, color='r', linestyle='--', label=f'Black-Scholes: {bs_price:.4f}')
    axes[0, 0].set_xlabel('Number of Steps (N)')
    axes[0, 0].set_ylabel('Option Price')
    axes[0, 0].set_title('Price Convergence')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Error vs N
    axes[0, 1].plot(steps, errors, 'b-', linewidth=1.5)
    axes[0, 1].axhline(y=0, color='r', linestyle='--')
    axes[0, 1].set_xlabel('Number of Steps (N)')
    axes[0, 1].set_ylabel('Error (BT - BS)')
    axes[0, 1].set_title('Pricing Error')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Absolute error vs N
    abs_errors = np.abs(errors)
    axes[1, 0].loglog(steps, abs_errors, 'b-', linewidth=1.5)
    axes[1, 0].set_xlabel('Number of Steps (N)')
    axes[1, 0].set_ylabel('|Error|')
    axes[1, 0].set_title('Absolute Error (Log-Log Scale)')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Error statistics table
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
    
    return {'bs_price': bs_price, 'steps': steps, 'bt_prices': bt_prices, 'errors': errors}


def error_analysis_table(S, K, r, sigma, T):
    """Print a table comparing binomial tree to Black-Scholes for various N."""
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


def american_vs_european(S, K, r, sigma, T, N=100):
    """Compare American vs European option prices."""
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
    print("Note: American call premium ≈ 0 for non-dividend stocks")
    
    return results

##Binomial Greeks

def binomial_delta_gamma(S, K, r, sigma, T, N, option_type='call'):
    """
    Delta and Gamma for EUROPEAN options from the binomial tree.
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

def binomial_vega(S, K, r, sigma, T, N, option_type='call', vol_bump=1e-3):
    """
    Vega via bump-and-reprice (EUROPEAN).
    """
    price_up = binomial_tree(S, K, r, sigma + vol_bump, T, N, option_type, exercise='european')['price']
    price_down = binomial_tree(S, K, r, sigma - vol_bump, T, N, option_type, exercise='european')['price']

    vega = (price_up - price_down) / (2 * vol_bump)
    return vega

def binomial_greeks(S, K, r, sigma, T, N, option_type='call', vol_bump=1e-3):
    """
    Returns price, delta, gamma, vega for EUROPEAN options.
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

# ---- Black-Scholes Greeks over an array of stock prices ----
def bs_greeks_arrays(S_array, K, T, r, sigma, option_type='call'):
    """
    Returns arrays of Delta, Gamma, Vega for a vector of stock prices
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

# ---- Greeks arrays vs S for coarse and fine binomial grids ----
def binomial_greeks_arrays_vs_S(S_min, S_max, K, T, r, sigma,
                                N_coarse=100, N_fine=300, option_type='call', vol_bump=1e-3):
    """
    Compute European Binomial Greeks arrays vs S for coarse and fine grids.
    Returns:
        S_grid, delta_coarse, gamma_coarse, vega_coarse,
        delta_fine, gamma_fine, vega_fine
    """
    # Grids
    S_grid_coarse = np.linspace(S_min, S_max, N_coarse)
    S_grid_fine = np.linspace(S_min, S_max, N_fine)

    # Initialize arrays
    delta_c, gamma_c, vega_c = [], [], []
    delta_f, gamma_f, vega_f = [], [], []

    # Coarse grid
    for S in S_grid_coarse:
        g = binomial_greeks(S, K, r, sigma, T, N_coarse, option_type, vol_bump)
        delta_c.append(g['delta'])
        gamma_c.append(g['gamma'])
        vega_c.append(g['vega'])

    # Fine grid
    for S in S_grid_fine:
        g = binomial_greeks(S, K, r, sigma, T, N_fine, option_type, vol_bump)
        delta_f.append(g['delta'])
        gamma_f.append(g['gamma'])
        vega_f.append(g['vega'])

    return (S_grid_coarse, np.array(delta_c), np.array(gamma_c), np.array(vega_c),
            S_grid_fine, np.array(delta_f), np.array(gamma_f), np.array(vega_f))

# ---- Plotting function ----
def plot_binomial_greeks_vs_bs(S_min, S_max, K, T, r, sigma,
                               N_coarse=100, N_fine=300, option_type='call', vol_bump=1e-3):
    """
    Plot 3-panel figure: Delta, Gamma, Vega vs S
    for Binomial (coarse & fine) vs Black–Scholes
    """
    # Compute Greeks arrays
    S_c, d_c, g_c, v_c, S_f, d_f, g_f, v_f = binomial_greeks_arrays_vs_S(
        S_min, S_max, K, T, r, sigma,
        N_coarse=N_coarse, N_fine=N_fine, option_type=option_type, vol_bump=vol_bump
    )

    # BS Greeks
    d_bs_c, g_bs_c, v_bs_c = bs_greeks_arrays(S_c, K, T, r, sigma, option_type)
    d_bs_f, g_bs_f, v_bs_f = bs_greeks_arrays(S_f, K, T, r, sigma, option_type)

    # ---- Plot 3-panel figure ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    # Delta
    axes[0].plot(S_c, d_c, label=f"Binomial coarse (N={N_coarse})")
    axes[0].plot(S_f, d_f, label=f"Binomial fine (N={N_fine})")
    axes[0].plot(S_f, d_bs_f, '--', label="BSM truth")
    axes[0].set_title("Delta vs S")
    axes[0].set_xlabel("S")
    axes[0].set_ylabel("Delta")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Gamma
    axes[1].plot(S_c, g_c, label=f"Binomial coarse (N={N_coarse})")
    axes[1].plot(S_f, g_f, label=f"Binomial fine (N={N_fine})")
    axes[1].plot(S_f, g_bs_f, '--', label="BSM truth")
    axes[1].set_title("Gamma vs S")
    axes[1].set_xlabel("S")
    axes[1].set_ylabel("Gamma")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # Vega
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

def plot_option_prices_rate_sweep(S, K, rates, sigma, T, N,
                                  option_type='call', exercise='european'):
    """
    Overlay option price vs stock price for multiple interest rates r
    """
    stock_prices = np.linspace(S * 0.5, S * 1.5, 60)

    plt.figure(figsize=(10, 6))

    for r in rates:
        option_prices = []
        for s in stock_prices:
            price = binomial_tree(
                s, K, r, sigma, T, N,
                option_type=option_type,
                exercise=exercise
            )['price']
            option_prices.append(price)

        plt.plot(stock_prices, option_prices, linewidth=2, label=f"r = {r}")

    # Intrinsic value
    if option_type == 'call':
        intrinsic = np.maximum(stock_prices - K, 0)
    else:
        intrinsic = np.maximum(K - stock_prices, 0)

    plt.plot(stock_prices, intrinsic, 'k--', alpha=0.7, label="Intrinsic Value")
    plt.axvline(K, linestyle=':', alpha=0.7, label=f"K = {K}")

    plt.xlabel("Stock Price S")
    plt.ylabel("Option Price")
    plt.title(f"{exercise.capitalize()} {option_type.capitalize()} Option\nRate Sweep")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# Example usage
if __name__ == "__main__":
    S = 100
    K = 100
    r = 0.03
    sigma = 0.2
    N_vis = 5 

    # Time sweep values
    T_list = [1/6, 5]  # in years
    
    fig, axes = plt.subplots(len(T_list), 2, figsize=(12, 3*len(T_list)))
    fig.suptitle("Time Sweep: Stock & Option Trees", fontsize=16)

    for i, T in enumerate(T_list):
        result = binomial_tree(S, K, r, sigma, T, N_vis, option_type='call', exercise='european')
        stock_tree = result['stock_tree']
        option_tree = result['option_tree']

        # --- Stock Tree Plot ---
        ax = axes[i, 0]
        N = stock_tree.shape[1] - 1
        for t in range(N + 1):
            for j in range(t + 1):
                x = t
                y = t - 2*j
                ax.scatter(x, y, s=200, c='lightblue', edgecolors='black', zorder=3)
                ax.text(x, y, f'{stock_tree[j, t]:.1f}', ha='center', va='center', fontsize=8, zorder=4)
                if t < N:
                    ax.plot([x, x+1], [y, y+1], 'g-', alpha=0.5, zorder=1)
                    ax.plot([x, x+1], [y, y-1], 'r-', alpha=0.5, zorder=1)
        ax.set_title(f"Stock Tree (T={T*365:.0f} days)")
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Up - Down Moves")
        ax.grid(True, alpha=0.3)

        # --- Option Tree Plot ---
        ax = axes[i, 1]
        for t in range(N + 1):
            for j in range(t + 1):
                x = t
                y = t - 2*j
                ax.scatter(x, y, s=200, c='lightgreen', edgecolors='black', zorder=3)
                ax.text(x, y, f'{option_tree[j, t]:.1f}', ha='center', va='center', fontsize=8, zorder=4)
                if t < N:
                    ax.plot([x, x+1], [y, y+1], 'g-', alpha=0.5, zorder=1)
                    ax.plot([x, x+1], [y, y-1], 'r-', alpha=0.5, zorder=1)
        ax.set_title(f"Option Tree (T={T*365:.0f} days)")
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Up - Down Moves")
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()