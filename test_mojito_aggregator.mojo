from std.collections import List
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)
from mojito_aggregator import Aggregator, ClientUpdate, FedAvg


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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
