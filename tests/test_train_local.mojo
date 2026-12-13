from std.collections import List
from std.testing import TestSuite, assert_almost_equal, assert_equal, assert_raises, assert_true
from mojito.local_training import FederatedClient


def _make_data(n: Int, dim: Int) -> Tuple[List[Float32], List[Float32]]:
    var features = List[Float32](capacity=n * dim)
    var labels = List[Float32](capacity=n)
    for i in range(n):
        var y: Float32 = 0.0
        for j in range(dim):
            var x = Float32((i * 7 + j * 13) % 10) / 10.0 - 0.5
            features.append(x)
            y += x * Float32(j + 1) * 0.1
        labels.append(y)
    return (features^, labels^)


def test_full_batch_matches_reference() raises:
    # Reference values from an independent NumPy run (lr 0.3, start weights 0.01)
    var expected = List[Float32](capacity=5)
    expected.append(0.07110799)
    expected.append(0.06545912)
    expected.append(0.06078728)
    expected.append(0.05686077)
    expected.append(0.05350655)
    var data = _make_data(200, 8)
    var client = FederatedClient(8, 0.3)
    for r in range(5):
        var loss = client.train_local(data[0], data[1], 1, 200)
        assert_almost_equal(loss, expected[r], atol=1e-6)


def test_minibatch_with_smaller_last_batch_matches_reference() raises:
    # epochs=2, batch_size=30: batches of 30 x 6 and one of 20, per epoch
    var expected_w = List[Float32](capacity=8)
    expected_w.append(0.08826462)
    expected_w.append(-0.01200596)
    expected_w.append(0.00896308)
    expected_w.append(0.13427185)
    expected_w.append(0.16953765)
    expected_w.append(0.06440105)
    expected_w.append(0.17237127)
    expected_w.append(0.27122331)
    var data = _make_data(200, 8)
    var client = FederatedClient(8, 0.3)
    var loss = client.train_local(data[0], data[1], 2, 30)
    assert_almost_equal(loss, Float32(0.04050424), atol=1e-6)
    for j in range(8):
        # distinct value per index, so an index-offset bug cannot pass
        assert_almost_equal(client.weights[j], expected_w[j], atol=1e-6)


def test_loss_decreases_over_rounds() raises:
    var data = _make_data(200, 8)
    var client = FederatedClient(8, 0.3)
    var first = client.train_local(data[0], data[1], 1, 200)
    var second = client.train_local(data[0], data[1], 1, 200)
    assert_true(second < first)


def test_delta_after_five_rounds_per_index() raises:
    # Reference values from an independent NumPy run (5 full-batch rounds, lr 0.3)
    var expected = List[Float32](capacity=8)
    expected.append(0.05113804)
    expected.append(-0.01436522)
    expected.append(-0.01941605)
    expected.append(0.06239272)
    expected.append(0.07174203)
    expected.append(-0.00043225)
    expected.append(0.06626593)
    expected.append(0.12140737)
    var data = _make_data(200, 8)
    var client = FederatedClient(8, 0.3)
    var original = client.weights.copy()
    for _ in range(5):
        _ = client.train_local(data[0], data[1], 1, 200)
    var delta = client.get_parameter_delta(original)
    assert_equal(len(delta), 8)
    for j in range(8):
        assert_almost_equal(delta[j], expected[j], atol=1e-6)


def test_wrong_feature_length_raises() raises:
    var client = FederatedClient(8, 0.3)
    var features = List[Float32](capacity=39)
    features.resize(39, 0.5)
    var labels = List[Float32](capacity=5)
    labels.resize(5, 0.0)
    with assert_raises(contains="must equal"):
        _ = client.train_local(features, labels, 1, 5)


def test_no_examples_raises() raises:
    var client = FederatedClient(8, 0.3)
    var features = List[Float32]()
    var labels = List[Float32]()
    with assert_raises(contains="no examples"):
        _ = client.train_local(features, labels, 1, 5)


def test_bad_epochs_or_batch_size_raises() raises:
    var data = _make_data(10, 8)
    var client = FederatedClient(8, 0.3)
    with assert_raises(contains="at least 1"):
        _ = client.train_local(data[0], data[1], 0, 5)
    with assert_raises(contains="at least 1"):
        _ = client.train_local(data[0], data[1], 1, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
