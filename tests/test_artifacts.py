from pathlib import Path

from src.artifact_loader import load_artifact_bundle, verify_artifact_manifest


ROOT = Path(__file__).resolve().parents[1]


def test_required_artifacts_exist():
    required = {
        "inception_v3_encoder.keras",
        "caption_decoder.keras",
        "config.json",
        "decoding_config.json",
        "vocabulary.json",
        "artifact_manifest.json",
    }
    assert required <= {path.name for path in (ROOT / "artifacts").iterdir()}


def test_artifact_hash_manifest_verifies():
    verified = verify_artifact_manifest(ROOT / "artifacts")
    assert len(verified) == 11
    assert "caption_decoder.keras" in verified


def test_exact_vocabulary_ids(artifact_bundle):
    assert len(artifact_bundle.vocabulary) == 5000
    assert artifact_bundle.vocabulary[:5] == ("", "[UNK]", "a", "startseq", "endseq")
    assert artifact_bundle.token_to_id["startseq"] == 3
    assert artifact_bundle.token_to_id["endseq"] == 4
    assert artifact_bundle.decoding["blocked_token_ids"] == [0, 1, 3]
