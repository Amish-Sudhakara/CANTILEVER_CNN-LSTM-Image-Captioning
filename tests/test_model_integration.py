from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
def test_genuine_models_load_and_infer_in_fresh_process():
    completed = subprocess.run(
        [sys.executable, "scripts/model_smoke.py", "--inference"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=240,
        check=True,
    )
    payload = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload["loaded"] is True
    assert payload["encoder_output_shape"] == [None, 2048]
    assert payload["decoder_output_shape"] == [None, 38, 5000]
    assert payload["decoder_finite"] is True
    assert payload["probability_sum_error"] < 1e-4
    assert payload["inference"]["caption"]
