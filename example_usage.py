#!/usr/bin/env python3
"""
Example usage of the RealWorldOptionsAnalyzer to compare BSM with real market data.
"""

from Solutions_data import RealWorldOptionsAnalyzer

def main():
    print("Apple Options BSM Analysis Example")
    print("=" * 50)
    
    # Create analyzer for Apple
    analyzer = RealWorldOptionsAnalyzer("AAPL")
    
    # Get available expiration dates
    print(" Getting available expiration dates...")
    expirations = analyzer.get_available_expirations()
    
    if not expirations:
        print(" No expiration dates available")
        return
    
    # Let's analyze the first few expiration dates
    for i, expiration in enumerate(expirations[:3]):  # Analyze first 3 expirations
        print(f"\n Analysis {i+1}/3: Options expiring {expiration}")
        print("-" * 50)
        
        # Run complete analysis
        results_df = analyzer.run_complete_analysis(
            expiration_date=expiration,
            save_data=True,
            save_plot=True
        )
        
        if results_df is not None:
            print(f" Analysis complete! Processed {len(results_df)} options")
            
            # Show some key statistics
            calls = results_df[results_df['option_type'] == 'call']
            puts = results_df[results_df['option_type'] == 'put']
            
            print(f" Summary:")
            print(f"   Calls: {len(calls)} contracts")
            print(f"   Puts: {len(puts)} contracts")
            print(f"   Avg Market Price: ${results_df['lastPrice'].mean():.2f}")
            print(f"   Avg BSM Price: ${results_df['bsm_theoretical_price'].mean():.2f}")
            print(f"   Avg Difference: ${results_df['price_difference'].mean():.2f}")
            
            # Show most expensive options
            print(f"\nMost Expensive Options (Market Price):")
            expensive = results_df.nlargest(5, 'lastPrice')[['option_type', 'strike', 'lastPrice', 'bsm_theoretical_price']]
            print(expensive.to_string(index=False))
            
        else:
            print("Analysis failed")
        
        print("\n" + "="*60)

if __name__ == "__main__":
    main()