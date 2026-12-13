from std.collections import List
from std.testing import TestSuite, assert_almost_equal, assert_equal, assert_false, assert_true
from mojito_aggregator import Aggregator, ClientUpdate


struct _DummyAggregator(Aggregator):
    fn __init__(out self):
        pass

    fn aggregate(self, updates: List[ClientUpdate]) raises -> List[Float32]:
        if len(updates) == 0:
            raise Error("Empty updates")
        return updates[0].delta.copy()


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
    var d1 = List[Float32](capacity=2)
    d1.append(1.0)
    d1.append(2.0)

    var d2 = List[Float32](capacity=2)
    d2.append(0.0)
    d2.append(0.0)

    var updates = List[ClientUpdate](capacity=2)
    updates.append(ClientUpdate("client-a", d1^, 10, True))
    updates.append(ClientUpdate("client-b", d2^, 0, False))

    assert_equal(len(updates), 2)
    assert_equal(updates[0].client_id, "client-a")
    assert_true(updates[0].success)
    assert_equal(updates[1].client_id, "client-b")
    assert_false(updates[1].success)

    var copied = updates.copy()
    assert_equal(len(copied), 2)
    assert_almost_equal(copied[0].delta[1], Float32(2.0), atol=1e-7)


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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
