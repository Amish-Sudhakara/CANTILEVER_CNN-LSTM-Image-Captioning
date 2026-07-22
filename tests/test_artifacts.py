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


def test_models_are_real_keras_archives_not_lfs_pointers():
    for name in ("inception_v3_encoder.keras", "caption_decoder.keras"):
        path = ROOT / "artifacts" / name
        assert path.stat().st_size > 1024 * 1024
        with path.open("rb") as handle:
            assert handle.read(4) == b"PK\x03\x04"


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
    assert artifact_bundle.project["max_caption_length"] == 39
    assert artifact_bundle.decoding["beam_width"] == 3


def test_decoding_parameters_come_from_saved_config(artifact_bundle):
    from src.caption_generator import DecodingParameters

    parameters = DecodingParameters.from_bundle(artifact_bundle)
    assert parameters.blocked_token_ids == tuple(artifact_bundle.decoding["blocked_token_ids"])
    assert parameters.minimum_words == artifact_bundle.decoding["minimum_generated_words"]
    assert parameters.trigram_blocking == artifact_bundle.decoding["trigram_blocking"]
    assert parameters.length_normalization_alpha == artifact_bundle.decoding["beam_length_normalization_alpha"]
