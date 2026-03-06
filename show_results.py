"""
Print sweep results as a summary table.
Example usage:
    python show_results.py
"""

import json
import sys
from pathlib import Path


def main():
    """
    Reads the sweep results from a JSON file and prints a summary table of the results, including:
    - Seed: The random seed used for the experiment.
    - Best Exact: The best exact value achieved.
    - Best Step: The step at which the best exact value was achieved.
    - Time (min): The elapsed time in minutes.
    - Grok?: Whether the experiment grokked.
    """
    path = Path("results/sweep_cheb_d4ff8r3K24/sweep_results.json")
    if not path.exists():
        print(f"Not found: {path}")
        sys.exit(1)

    data = json.loads(path.read_text(encoding="utf-8"))
    results = sorted(data["results"], key=lambda r: -r["best_val_exact"])
    grokked = set(data.get("grokked_seeds", []))

    print(f"Completed: {data['completed']} / {data['total']}")
    print(f"Grokked:   {len(grokked)} / {data['completed']}")
    print()
    print(f"{'Seed':>4}  {'Best Exact':>10}  {'Best Step':>9}  {'Time (min)':>10}  {'Grok?'}")
    print("-" * 52)
    for r in results:
        mins = r["elapsed_sec"] / 60
        tag = "  *" if r["seed"] in grokked else ""
        print(
            f"{r['seed']:>4}  {r['best_val_exact']:>10.4f}  {r['best_step']:>9}  {mins:>10.1f}{tag}"
        )


if __name__ == "__main__":
    main()
