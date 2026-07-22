import numpy as np


FEATURE = np.zeros((1, 2048), dtype=np.float32)


def test_decoder_output_shape(generator):
    decoder_inputs = np.zeros((1, 7), dtype=np.int32)
    output = generator.decoder([FEATURE, decoder_inputs], training=False)
    assert output.shape == (1, 7, 9)


def test_raw_greedy_decoding(generator):
    assert generator.generate(FEATURE, "raw_greedy") == "dog dog in park"


def test_constrained_greedy_decoding(generator):
    assert generator.generate(FEATURE, "constrained_greedy") == "dog runs in park"


def test_beam_search_decoding(generator):
    caption = generator.generate(FEATURE, "beam_search")
    assert caption
    assert not any(a == b for a, b in zip(caption.split(), caption.split()[1:]))


def test_special_tokens_removed(generator):
    tokens = generator.ids_to_tokens([3, 0, 1, 5, 4, 8])
    assert tokens == ["dog"]


def test_generated_token_ids_are_available(generator):
    assert generator.generate_token_ids(FEATURE, "raw_greedy") == [5, 5, 7, 8, 4]


def test_repeated_trigram_is_blocked(generator):
    history = [3, 2, 5, 6, 2, 5]
    assert generator.token_is_allowed(6, history) is False


def test_cannot_end_before_minimum_words(generator):
    assert generator.token_is_allowed(4, [3, 5, 6]) is False
    assert generator.token_is_allowed(4, [3, 5, 6, 7]) is True
