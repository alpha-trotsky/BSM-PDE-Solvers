import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from time import perf_counter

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

    N_list = steps
    estimates = bt_prices
    abs_errs = np.abs(errors)

    return (
        np.array(N_list, dtype=float),
        np.array(times, dtype=float),
        np.array(abs_errs, dtype=float),
        np.array(estimates, dtype=float),
    )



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
    print("Note: American call premium = 0 for non-dividend stocks")
    
    return results


# Example usage
if __name__ == "__main__":
    S = 100
    K = 100
    r = 0.05
    sigma = 0.2
    T = 1.0
    N = 100

    # Get results
    result = binomial_tree(S, K, r, sigma, T, N, 'put', 'american')
    print(f"Option Price: {result['price']:.4f}")
    print(f"u = {result['params']['u']:.4f}, d = {result['params']['d']:.4f}, p = {result['params']['p']:.4f}")

    # Plot the tree (use small N for visualization)
    small_result = binomial_tree(S, K, r, sigma, T, 5, 'put', 'american')
    plot_tree(small_result['stock_tree'], title="Stock Price Tree")
    plot_tree(small_result['option_tree'], title="Option Value Tree")

    # Plot option price vs stock price
    plot_option_prices(S, K, r, sigma, T, N, 'call', 'european')
    
    # Error analysis
    error_analysis_table(S, K, r, sigma, T)
    binomial_convergence_analysis(S, K, r, sigma, T, 'call', max_N=200)
    american_vs_european(S, K, r, sigma, T, N)

    #Plotting error against time for convergence analysis 
    _, times, errors, _ = binomial_convergence_analysis(S, K, r, sigma, T, option_type='call', max_N=300,
                                  repeats=20, warmup=True)
    plt.figure(figsize=(10,6))
    plt.loglog(times, errors, 'b-', linewidth=1.5)
    plt.xlabel('Computation Time (seconds)')
    plt.ylabel('Absolute Error')
    plt.title('Binomial Tree: Error vs Computation Time')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
