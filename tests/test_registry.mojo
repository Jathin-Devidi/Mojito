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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
