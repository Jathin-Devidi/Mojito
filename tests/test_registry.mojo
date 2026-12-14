from std.collections import List
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)
from mojito.registry import ClientRegistry


def _registry_with(n: Int) raises -> ClientRegistry:
    var registry = ClientRegistry()
    for i in range(n):
        registry.register("client-" + String(i))
    return registry^


def test_register_rejects_duplicates() raises:
    var registry = _registry_with(3)
    with assert_raises(contains="already registered"):
        registry.register("client-1")

    registry.blacklist("client-2")
    with assert_raises(contains="already registered"):
        registry.register("client-2")


def test_blacklisted_client_is_not_active() raises:
    var registry = _registry_with(3)
    registry.blacklist("client-1")

    assert_equal(len(registry.active), 2)
    assert_false("client-1" in registry.active)
    assert_true("client-1" in registry.blacklisted)
    with assert_raises(contains="client not active"):
        registry.blacklist("client-1")


def test_blacklisted_client_is_never_selected() raises:
    var registry = _registry_with(10)
    registry.blacklist("client-4")
    for seed in range(50):
        var selected = registry.select(3, 1, UInt64(seed))
        assert_false("client-4" in selected)


def test_promote_returns_client_once() raises:
    var registry = _registry_with(3)
    registry.blacklist("client-0")
    registry.promote("client-0")

    assert_equal(len(registry.active), 3)
    assert_equal(len(registry.blacklisted), 0)
    var count = 0
    for i in range(len(registry.active)):
        if registry.active[i] == "client-0":
            count += 1
    assert_equal(count, 1)

    with assert_raises(contains="not blacklisted"):
        registry.promote("client-0")


def test_select_returns_k_distinct_active_ids() raises:
    var registry = _registry_with(10)
    var selected = registry.select(4, 2, 7)

    assert_equal(len(selected), 4)
    for i in range(len(selected)):
        assert_true(selected[i] in registry.active)
        for j in range(i + 1, len(selected)):
            assert_true(selected[i] != selected[j])


def test_select_is_reproducible_per_seed() raises:
    var registry = _registry_with(10)
    var first = registry.select(3, 1, 42)
    var again = registry.select(3, 1, 42)
    var other = registry.select(3, 1, 43)

    assert_true(first == again)
    assert_false(first == other)


def test_select_reaches_every_client() raises:
    var registry = _registry_with(10)
    var picked = List[String]()
    for seed in range(200):
        var selected = registry.select(1, 1, UInt64(seed))
        if selected[0] not in picked:
            picked.append(selected[0])
    assert_equal(len(picked), 10)


def test_select_returns_all_when_fewer_than_k() raises:
    var registry = _registry_with(3)
    var selected = registry.select(5, 2, 1)

    assert_equal(len(selected), 3)
    for i in range(3):
        assert_true("client-" + String(i) in selected)


def test_select_below_minimum_raises() raises:
    var registry = _registry_with(2)
    with assert_raises(contains="not enough clients"):
        _ = registry.select(5, 3, 1)

    var empty = ClientRegistry()
    with assert_raises(contains="not enough clients"):
        _ = empty.select(1, 1, 1)


def test_select_rejects_invalid_arguments() raises:
    var registry = _registry_with(5)
    with assert_raises(contains="invalid selection"):
        _ = registry.select(0, 1, 1)
    with assert_raises(contains="invalid selection"):
        _ = registry.select(2, 3, 1)
    with assert_raises(contains="invalid selection"):
        _ = registry.select(2, 0, 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
