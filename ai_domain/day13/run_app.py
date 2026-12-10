from app import run_calculation

if __name__ == "__main__":
    results, elapsed, output = run_calculation()
    print(f"Calculated {len(results['inventory_values'])} products in {elapsed:.6f} seconds")
    print(f"Saved results to {output}")
