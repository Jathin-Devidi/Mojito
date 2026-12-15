from std.collections import List
from std.math import isinf, isnan
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)
from mojito.aggregator import (
    AggregationReport,
    Aggregator,
    ClientUpdate,
    FedAvg,
    apply_update,
)
from mojito.local_training import FederatedClient


struct _DummyAggregator(Aggregator):
    fn __init__(out self):
        pass

    fn aggregate(self, updates: List[ClientUpdate]) raises -> List[Float32]:
        if len(updates) == 0:
            raise Error("Empty updates")
        return updates[0].delta.copy()


def _make_filled_delta(size: Int, value: Float32) -> List[Float32]:
    var delta = List[Float32](capacity=size)
    delta.resize(size, value)
    return delta^


def _client_data(
    c: Int, n: Int, dim: Int, num_clients: Int, het: Float32
) -> Tuple[List[Float32], List[Float32]]:
    var features = List[Float32](capacity=n * dim)
    var labels = List[Float32](capacity=n)
    var spread: Float32 = 1.0 + het * Float32(c) * 0.15
    var centre: Float32 = Float32(c) - Float32(num_clients - 1) / 2.0
    for i in range(n):
        var y: Float32 = 0.0
        for j in range(dim):
            var x = (Float32((i * 7 + j * 13 + c * 3) % 10) / 10.0 - 0.5) * spread
            var w_true = Float32(j + 1) * 0.1 + het * centre * 0.05
            features.append(x)
            y += x * w_true
        labels.append(y)
    return (features^, labels^)


def test_client_update_initialization() raises:
    var delta = List[Float32](capacity=3)
    delta.append(0.1)
    delta.append(-0.2)
    delta.append(0.3)

    var update = ClientUpdate("client-1", delta^, 42)
    assert_equal(update.client_id, "client-1")
    assert_equal(update.example_count, 42)
    assert_true(update.success)
    assert_equal(len(update.delta), 3)
    assert_almost_equal(update.delta[0], Float32(0.1), atol=1e-7)
    assert_almost_equal(update.delta[1], Float32(-0.2), atol=1e-7)
    assert_almost_equal(update.delta[2], Float32(0.3), atol=1e-7)


def test_client_update_list_copy_and_failure_flag() raises:
    var updates = List[ClientUpdate](capacity=2)
    updates.append(ClientUpdate("client-a", _make_filled_delta(2, 1.0), 10, True))
    updates.append(ClientUpdate("client-b", _make_filled_delta(2, 0.0), 0, False))

    assert_equal(len(updates), 2)
    assert_equal(updates[0].client_id, "client-a")
    assert_true(updates[0].success)
    assert_equal(updates[1].client_id, "client-b")
    assert_false(updates[1].success)

    var copied = updates.copy()
    assert_equal(len(copied), 2)
    assert_almost_equal(copied[0].delta[1], Float32(1.0), atol=1e-7)


def test_aggregator_trait_conformance() raises:
    var d = List[Float32](capacity=2)
    d.append(0.5)
    d.append(-0.5)

    var updates = List[ClientUpdate](capacity=1)
    updates.append(ClientUpdate("c1", d^, 5))

    var agg = _DummyAggregator()
    var out = agg.aggregate(updates)
    assert_equal(len(out), 2)
    assert_almost_equal(out[0], Float32(0.5), atol=1e-7)
    assert_almost_equal(out[1], Float32(-0.5), atol=1e-7)


def test_fedavg_weighted_average_non_aligned() raises:
    var n = 13
    var updates = List[ClientUpdate](capacity=2)
    updates.append(ClientUpdate("c1", _make_filled_delta(n, 1.0), 10))
    updates.append(ClientUpdate("c2", _make_filled_delta(n, 5.0), 30))

    var aggregator = FedAvg()
    var result = aggregator.aggregate(updates)

    assert_equal(len(result), n)
    for i in range(n):
        assert_almost_equal(result[i], Float32(4.0), atol=1e-6)


def test_fedavg_ignores_failed_and_zero_example_clients() raises:
    var n = 10
    var updates = List[ClientUpdate](capacity=4)
    updates.append(ClientUpdate("c1", _make_filled_delta(n, 2.0), 20, True))
    updates.append(ClientUpdate("c2", _make_filled_delta(n, 999.0), 100, False))
    updates.append(ClientUpdate("c3", _make_filled_delta(n, 888.0), 0, True))
    updates.append(ClientUpdate("c4", _make_filled_delta(n, 6.0), 20, True))

    var aggregator = FedAvg()
    var result = aggregator.aggregate(updates)

    assert_equal(len(result), n)
    for i in range(n):
        assert_almost_equal(result[i], Float32(4.0), atol=1e-6)


def test_fedavg_dimension_mismatch_raises() raises:
    var updates = List[ClientUpdate](capacity=2)
    updates.append(ClientUpdate("c1", _make_filled_delta(8, 1.0), 10))
    updates.append(ClientUpdate("c2", _make_filled_delta(9, 2.0), 10))

    var aggregator = FedAvg()
    with assert_raises(contains="length mismatch"):
        _ = aggregator.aggregate(updates)


def test_fedavg_empty_or_all_failed_raises() raises:
    var aggregator = FedAvg()

    var empty_updates = List[ClientUpdate]()
    with assert_raises(contains="No valid client updates"):
        _ = aggregator.aggregate(empty_updates)

    var all_failed = List[ClientUpdate](capacity=1)
    all_failed.append(ClientUpdate("c1", _make_filled_delta(4, 1.0), 10, False))
    with assert_raises(contains="No valid client updates"):
        _ = aggregator.aggregate(all_failed)


def test_fedavg_skips_nan_and_inf_deltas() raises:
    var n = 11
    var nan_delta = _make_filled_delta(n, 1.0)
    nan_delta[9] = Float32(0.0) / Float32(0.0)

    var inf_delta = _make_filled_delta(n, 1.0)
    inf_delta[3] = Float32(1.0) / Float32(0.0)

    var updates = List[ClientUpdate](capacity=4)
    updates.append(ClientUpdate("c1", _make_filled_delta(n, 2.0), 10, True))
    updates.append(ClientUpdate("c_nan", nan_delta^, 50, True))
    updates.append(ClientUpdate("c_inf", inf_delta^, 50, True))
    updates.append(ClientUpdate("c2", _make_filled_delta(n, 6.0), 30, True))

    var aggregator = FedAvg()
    var report = aggregator.aggregate_with_report(updates)

    assert_equal(report.accepted_count, 2)
    assert_equal(report.skipped_count, 2)
    assert_equal(len(report.skipped_client_ids), 2)
    assert_equal(report.skipped_client_ids[0], "c_nan")
    assert_equal(report.skipped_client_ids[1], "c_inf")

    assert_equal(len(report.delta), n)
    for i in range(n):
        assert_almost_equal(report.delta[i], Float32(5.0), atol=1e-6)


def test_fedavg_all_non_finite_raises() raises:
    var nan_delta = _make_filled_delta(5, 0.0)
    nan_delta[2] = Float32(0.0) / Float32(0.0)

    var updates = List[ClientUpdate](capacity=1)
    updates.append(ClientUpdate("c_bad", nan_delta^, 20, True))

    var aggregator = FedAvg()
    with assert_raises(contains="No valid client updates"):
        _ = aggregator.aggregate(updates)


def test_fedavg_skips_diverged_high_lr_client() raises:
    # Reproducer from Discussion #11: client 4 (het=1.0) diverges at lr=5.0 over 100 epochs
    var num_clients = 5
    var dim = 8
    var n = 200
    var global_w = _make_filled_delta(dim, 0.0)
    var updates = List[ClientUpdate](capacity=num_clients)

    for c in range(num_clients):
        var data = _client_data(c, n, dim, num_clients, 1.0)
        var lr = Float32(5.0) if c == 4 else Float32(0.3)
        var epochs = 100 if c == 4 else 5
        var client = FederatedClient(dim, lr)
        for j in range(dim):
            client.weights[j] = global_w[j]
        _ = client.train_local(data[0], data[1], epochs, n)
        var delta = client.get_parameter_delta(global_w)
        updates.append(ClientUpdate("client_" + String(c), delta^, n))

    var aggregator = FedAvg()
    var report = aggregator.aggregate_with_report(updates)

    assert_equal(report.accepted_count, 4)
    assert_equal(report.skipped_count, 1)
    assert_equal(report.skipped_client_ids[0], "client_4")

    apply_update(global_w, report.delta)
    for j in range(dim):
        assert_false(isnan(global_w[j]))
        assert_false(isinf(global_w[j]))


def test_apply_update_in_place_non_aligned() raises:
    var n = 13
    var weights = List[Float32](capacity=n)
    var delta = List[Float32](capacity=n)
    for i in range(n):
        weights.append(Float32(i) * 0.5)
        delta.append(Float32(i) * 0.25 - 1.0)

    apply_update(weights, delta)

    assert_equal(len(weights), n)
    for i in range(n):
        var expected = Float32(i) * 0.75 - 1.0
        assert_almost_equal(weights[i], expected, atol=1e-6)


def test_apply_update_validation_raises() raises:
    var weights = _make_filled_delta(8, 1.0)
    var wrong_len_delta = _make_filled_delta(9, 0.1)

    with assert_raises(contains="length mismatch"):
        apply_update(weights, wrong_len_delta)

    var nan_delta = _make_filled_delta(8, 0.1)
    nan_delta[7] = Float32(0.0) / Float32(0.0)

    with assert_raises(contains="non-finite"):
        apply_update(weights, nan_delta)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
