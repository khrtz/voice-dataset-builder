import math

import numpy as np
import pytest

from voice_dataset_builder.loudness import integrated_loudness, k_weighting, normalize_gain_db
from voice_dataset_builder.metrics import clip_ratio, effective_bandwidth, estimate_snr, silence_ratio

from synth import add_noise, brickwall, voiced


def test_k_weighting_matches_bs1770_coefficients_at_48k():
    (b1, a1), (b2, a2) = k_weighting(48000)
    np.testing.assert_allclose(b1, [1.53512485958697, -2.69169618940638, 1.19839281085285], atol=1e-8)
    np.testing.assert_allclose(a1, [1.0, -1.69065929318241, 0.73248077421585], atol=1e-8)
    np.testing.assert_allclose(a2, [1.0, -1.99004745483398, 0.99007225036621], atol=1e-8)


@pytest.mark.parametrize("sr", [16000, 44100, 48000])
def test_full_scale_997hz_sine_is_minus_3_lufs(sr):
    t = np.arange(10 * sr) / sr
    x = np.sin(2 * np.pi * 997 * t)
    assert integrated_loudness(x, sr) == pytest.approx(-3.01, abs=0.05)


def test_loudness_of_silence_is_minus_inf_and_gain_respects_peak():
    assert integrated_loudness(np.zeros(48000), 48000) == float("-inf")
    assert normalize_gain_db(-30.0, 0.5, -20.0, -1.0) == pytest.approx(-1.0 - 20 * math.log10(0.5))
    assert normalize_gain_db(-30.0, 0.1, -20.0, -1.0) == pytest.approx(10.0)


@pytest.mark.parametrize("snr", [0.0, 10.0, 20.0, 30.0])
def test_snr_estimate_tracks_known_snr(snr):
    sr = 24000
    x = add_noise(voiced(6.0, sr), snr)
    # biased low by 1-5 dB on this signal (only ~20 % of its frames are speech-free); never optimistic
    assert snr - 6.0 <= estimate_snr(x, sr) <= snr + 1.0


def test_snr_of_clean_signal_is_high():
    sr = 24000
    assert estimate_snr(voiced(4.0, sr), sr) > 40


def test_clip_ratio_finds_flat_tops_only():
    sr = 44100
    x = voiced(3.0, sr)
    assert clip_ratio(x, sr) == 0.0
    clipped = np.clip(x * 4, -0.5, 0.5)
    assert clip_ratio(clipped, sr) > 0.01
    # also after the level was lowered again
    assert clip_ratio(clipped * 0.6, sr) > 0.01
    # a low sine at 48 kHz is not clipping
    t = np.arange(48000) / 48000
    assert clip_ratio(0.9 * np.sin(2 * np.pi * 100 * t), 48000) == 0.0


def test_bandwidth_detects_cutoffs():
    sr = 44100
    x = add_noise(voiced(4.0, sr), 60.0)
    assert effective_bandwidth(x, sr) == sr / 2
    assert effective_bandwidth(voiced(4.0, sr), sr) == sr / 2
    assert effective_bandwidth(brickwall(x, sr, 16000), sr) == pytest.approx(16000, abs=900)
    assert effective_bandwidth(brickwall(x, sr, 8000), sr) == pytest.approx(8000, abs=900)


def test_silence_ratio():
    sr = 16000
    t = np.arange(sr) / sr
    x = np.concatenate([np.zeros(sr), 0.5 * np.sin(2 * np.pi * 220 * t)])
    assert silence_ratio(x, sr) == pytest.approx(0.5, abs=0.05)


def test_bandwidth_with_16bit_noise_floor_above_the_cutoff():
    sr = 44100
    y = brickwall(voiced(3.0, sr, on=-0.8), sr, 8000)
    q = np.round(y * 32767) / 32767  # quantisation noise fills the band above the cut-off at about -145 dB
    assert effective_bandwidth(q, sr) == pytest.approx(8000, abs=900)


def test_bandwidth_finds_a_gentle_cutoff_through_the_noise_floor():
    from scipy.signal import butter, sosfiltfilt

    sr = 48000
    x = add_noise(voiced(4.0, sr), 45.0)  # a recording with a noise floor
    sos = butter(8, 7000, fs=sr, output="sos")  # rolls off over a few kHz, like a low-bit-rate MP3
    y = sosfiltfilt(sos, x).astype(np.float32)
    bw = effective_bandwidth(y, sr)
    assert 5000 < bw < 9000
    assert effective_bandwidth(x, sr) == sr / 2
