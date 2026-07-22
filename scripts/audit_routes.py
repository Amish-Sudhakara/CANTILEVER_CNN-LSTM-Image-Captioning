"""Print and verify the Flask application's public URL map."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app  # noqa: E402


def main() -> None:
    rules = sorted(app.url_map.iter_rules(), key=lambda rule: (rule.rule, rule.endpoint))
    print("Complete Flask URL map")
    print("----------------------")
    for rule in rules:
        methods = ",".join(sorted(rule.methods - {"HEAD", "OPTIONS"}))
        print(f"{rule.rule:<28} {methods:<12} -> {rule.endpoint}")

    predict_methods = {
        method
        for rule in rules
        if rule.rule == "/predict"
        for method in rule.methods - {"HEAD", "OPTIONS"}
    }
    if predict_methods != {"GET", "POST"}:
        raise SystemExit(
            f"Expected GET and POST at /predict; found {sorted(predict_methods)}"
        )
    print("\nPrediction endpoint verified: POST /predict (GET redirects to /).")


if __name__ == "__main__":
    main()
