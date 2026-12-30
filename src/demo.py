"""Demo: run the paper simulation and print risk metrics."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hedge_fund import DISCLAIMER, run_simulation  # noqa: E402

if __name__ == "__main__":
    print(DISCLAIMER)
    result = run_simulation(seed=39, days=252)
    print("\nSimulated metrics (synthetic data, simulated money):")
    for key, value in result["metrics"].items():
        print(f"  {key}: {value}")
    equity = result["equity"]
    print("\nEquity curve (every 21 simulated days):")
    for i in range(0, len(equity), 21):
        print(f"  day {i:>3}  {'#' * int(equity[i] / 4)} {equity[i]:.1f}")
    print("\nNote: on random synthetic data the committee roughly "
      "breaks even - exactly what honest simulation should show.")
print(DISCLAIMER)
