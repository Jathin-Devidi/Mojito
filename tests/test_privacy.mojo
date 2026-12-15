from std.collections import List
from std.math import sqrt
from std.random import seed
from std.testing import TestSuite, assert_almost_equal, assert_raises, assert_true
from mojito.privacy import l2_norm, clip_delta, privatize_delta


def _vec2(a: Float32, b: Float32) -> List[Float32]:
    var v = List[Float32](capacity=2)
    v.append(a)
    v.append(b)
    return v^


def test_l2_norm() raises:
    assert_almost_equal(l2_norm(_vec2(3.0, 4.0)), Float32(5.0), atol=1e-6)


def test_clip_scales_large_delta() raises:
    var out = clip_delta(_vec2(3.0, 4.0), 1.0)
    assert_almost_equal(out[0], Float32(0.6), atol=1e-6)
    assert_almost_equal(out[1], Float32(0.8), atol=1e-6)
    assert_almost_equal(l2_norm(out), Float32(1.0), atol=1e-6)


def test_clip_leaves_small_delta_unchanged() raises:
    var out = clip_delta(_vec2(0.3, 0.4), 1.0)
    assert_almost_equal(out[0], Float32(0.3), atol=1e-7)
    assert_almost_equal(out[1], Float32(0.4), atol=1e-7)


def test_clip_zero_delta() raises:
    var out = clip_delta(_vec2(0.0, 0.0), 1.0)
    assert_almost_equal(out[0], Float32(0.0), atol=1e-9)
    assert_almost_equal(out[1], Float32(0.0), atol=1e-9)


def test_clip_rejects_non_positive_norm() raises:
    with assert_raises(contains="clip_norm"):
        _ = clip_delta(_vec2(1.0, 1.0), 0.0)


def test_negative_noise_multiplier_raises() raises:
    with assert_raises(contains="noise_multiplier"):
        _ = privatize_delta(_vec2(1.0, 1.0), 1.0, -1.0)


def test_zero_noise_equals_clipped() raises:
    seed(1)
    var out = privatize_delta(_vec2(3.0, 4.0), 1.0, 0.0)
    assert_almost_equal(out[0], Float32(0.6), atol=1e-6)
    assert_almost_equal(out[1], Float32(0.8), atol=1e-6)


def test_same_seed_gives_same_output() raises:
    seed(7)
    var a = privatize_delta(_vec2(3.0, 4.0), 1.0, 1.0)
    seed(7)
    var b = privatize_delta(_vec2(3.0, 4.0), 1.0, 1.0)
    assert_almost_equal(a[0], b[0], atol=1e-9)
    assert_almost_equal(a[1], b[1], atol=1e-9)


def test_noise_matches_configured_std() raises:
    # std should be noise_multiplier * clip_norm = 2.0 * 1.0.
    # With 20000 samples the standard error of the sample std is about 0.01
    # and of the mean about 0.014, so these bounds are 5-6 standard errors.
    seed(2026)
    var n = 20000
    var zeros = List[Float32](capacity=n)
    zeros.resize(n, 0.0)
    var out = privatize_delta(zeros, 1.0, 2.0)
    var mean: Float64 = 0.0
    for i in range(n):
        mean += Float64(out[i])
    mean = mean / Float64(n)
    var sq: Float64 = 0.0
    for i in range(n):
        var d = Float64(out[i]) - mean
        sq += d * d
    var sample_std = sqrt(sq / Float64(n))
    assert_true(abs(mean) < 0.07)
    assert_true(abs(sample_std - 2.0) < 0.06)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
