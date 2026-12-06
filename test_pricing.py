import time
import numpy as np
from pricing_models import PricingModels

def run_tests():
    print("==================================================")
    print("Running Pricing Models Verification & Benchmark")
    print("==================================================")

    # Test cases: spot, strike, time, risk-free rate, vol
    test_cases = [
        {"S": 90.0, "K": 100.0, "T": 0.5, "r": 0.1, "sigma": 0.15, "option_type": "call"},
        {"S": 100.0, "K": 100.0, "T": 0.5, "r": 0.1, "sigma": 0.25, "option_type": "call"},
        {"S": 110.0, "K": 100.0, "T": 0.5, "r": 0.1, "sigma": 0.35, "option_type": "call"},
        {"S": 90.0, "K": 100.0, "T": 0.5, "r": 0.1, "sigma": 0.15, "option_type": "put"},
        {"S": 100.0, "K": 100.0, "T": 0.5, "r": 0.1, "sigma": 0.25, "option_type": "put"},
        {"S": 110.0, "K": 100.0, "T": 0.5, "r": 0.1, "sigma": 0.35, "option_type": "put"},
    ]

    for idx, tc in enumerate(test_cases, 1):
        print(f"\nTest Case {idx}: {tc['option_type'].upper()} | S={tc['S']}, K={tc['K']}, T={tc['T']}, r={tc['r']}, sigma={tc['sigma']}")
        
        pm = PricingModels(S=tc['S'], K=tc['K'], T=tc['T'], r=tc['r'], sigma=tc['sigma'])
        
        # 1. American Option Proxy (Bjerksund-Stensland)
        t0 = time.perf_counter()
        bs_price = pm.american_option_proxy(tc['option_type'])
        t_bs = (time.perf_counter() - t0) * 1000.0
        
        # 2. Binomial Tree (200 steps)
        t0 = time.perf_counter()
        tree_price = pm.binomial_tree(tc['option_type'], steps=200)
        t_tree = (time.perf_counter() - t0) * 1000.0
        
        diff = abs(bs_price - tree_price)
        pct_diff = (diff / tree_price) * 100.0 if tree_price > 0 else 0
        
        print(f"  Bjerksund-Stensland (2002): {bs_price:.6f} ({t_bs:.3f} ms)")
        print(f"  Binomial Tree (200 steps) : {tree_price:.6f} ({t_tree:.3f} ms)")
        print(f"  Absolute Difference        : {diff:.6f} ({pct_diff:.3f}%)")
        
        # Verify correctness (Bjerksund-Stensland is an approximation, usually within 1-2% of a 200-step tree)
        assert diff < 0.25 or pct_diff < 3.0, f"Significant difference detected: {diff}"

    # Benchmark Speedup on 1000 evaluations
    print("\n================ Benchmark (1,000 Evaluations) ================")
    pm_bench = PricingModels(S=100.0, K=100.0, T=0.5, r=0.05, sigma=0.25)
    
    # Warm up numba for binomial tree first
    pm_bench.binomial_tree('call', steps=200)
    
    t0 = time.perf_counter()
    for _ in range(1000):
        pm_bench.binomial_tree('call', steps=200)
    t_tree_total = time.perf_counter() - t0
    
    t0 = time.perf_counter()
    for _ in range(1000):
        pm_bench.bjerksund_stensland_2002('call')
    t_bs_total = time.perf_counter() - t0
    
    print(f"Binomial Tree Total Time (1000 runs)       : {t_tree_total:.4f} seconds")
    print(f"Bjerksund-Stensland Total Time (1000 runs) : {t_bs_total:.4f} seconds")
    print(f"Speedup Factor                             : {t_tree_total / t_bs_total:.1f}x faster!")

    # Greeks Calculation check
    print("\n================ Greeks Verification ================")
    delta, gamma, theta = pm_bench.calculate_greeks('call')
    print(f"Calculated Call Greeks:")
    print(f"  Delta: {delta:.6f}")
    print(f"  Gamma: {gamma:.6f}")
    print(f"  Theta: {theta:.6f}")
    
    assert delta > 0.0 and delta < 1.0, "Delta out of bounds"
    print("Greeks calculations completed successfully!")

if __name__ == "__main__":
    run_tests()
