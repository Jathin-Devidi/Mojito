from std.collections import List
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)
from mojito.aggregator import ClientUpdate
from mojito.health import ClientHealth
from mojito.orchestrator import FederatedOrchestrator, RoundClient, RoundConfig
from mojito.registry import ClientRegistry


fn _ids(a: String) -> List[String]:
    var out = List[String]()
    out.append(a)
    return out^


fn _none() -> List[String]:
    return List[String]()


def _registry(n: Int) raises -> ClientRegistry:
    var r = ClientRegistry()
    for i in range(n):
        r.register("c" + String(i))
    return r^


def test_invalid_config_raises() raises:
    with assert_raises(contains="max_failures >= 1"):
        _ = ClientHealth(0, 1)
    with assert_raises(contains="cooldown_rounds >= 1"):
        _ = ClientHealth(1, 0)


def test_benched_after_consecutive_failures() raises:
    var reg = _registry(2)
    var h = ClientHealth(2, 3)
    h.record_round(reg, _ids("c1"), _ids("c0"))
    assert_true("c0" in reg.active)
    h.record_round(reg, _ids("c1"), _ids("c0"))
    assert_true("c0" in reg.blacklisted)
    assert_false("c0" in reg.active)
    assert_true("c1" in reg.active)


def test_success_resets_streak() raises:
    var reg = _registry(1)
    var h = ClientHealth(2, 1)
    h.record_round(reg, _none(), _ids("c0"))
    h.record_round(reg, _ids("c0"), _none())
    h.record_round(reg, _none(), _ids("c0"))
    assert_true("c0" in reg.active)


def test_streaks_are_per_client() raises:
    var reg = _registry(2)
    var h = ClientHealth(2, 1)
    h.record_round(reg, _ids("c1"), _ids("c0"))
    h.record_round(reg, _ids("c0"), _ids("c1"))
    assert_true("c0" in reg.active)
    assert_true("c1" in reg.active)


def test_promoted_after_cooldown_with_clean_record() raises:
    var reg = _registry(2)
    var h = ClientHealth(2, 2)
    h.record_round(reg, _ids("c1"), _ids("c0"))
    h.record_round(reg, _ids("c1"), _ids("c0"))  # benched
    h.record_round(reg, _ids("c1"), _none())  # 1 round served
    assert_true("c0" in reg.blacklisted)
    h.record_round(reg, _ids("c1"), _none())  # 2 rounds served
    assert_true("c0" in reg.active)
    # Clean record now, so one more failure doesn't bench it.
    h.record_round(reg, _ids("c1"), _ids("c0"))
    assert_true("c0" in reg.active)
    h.record_round(reg, _ids("c1"), _ids("c0"))
    assert_true("c0" in reg.blacklisted)


def test_manual_promote_during_cooldown_is_fine() raises:
    var reg = _registry(1)
    var h = ClientHealth(1, 2)
    h.record_round(reg, _none(), _ids("c0"))
    reg.promote("c0")
    h.record_round(reg, _ids("c0"), _none())
    h.record_round(reg, _ids("c0"), _none())
    assert_true("c0" in reg.active)
    assert_equal(len(reg.active), 1)


def test_unknown_and_already_blacklisted_ids_are_ignored() raises:
    var reg = _registry(1)
    reg.blacklist("c0")
    var h = ClientHealth(1, 1)
    h.record_round(reg, _none(), _ids("ghost"))
    h.record_round(reg, _none(), _ids("c0"))
    assert_true("c0" in reg.blacklisted)
    assert_equal(len(reg.blacklisted), 1)


struct _Client(Copyable, Movable, RoundClient):
    var client_id: String
    var diverge: Bool

    fn __init__(out self, client_id: String, diverge: Bool):
        self.client_id = client_id
        self.diverge = diverge

    fn id(self) -> String:
        return self.client_id

    fn run_round(
        mut self, global_weights: List[Float32]
    ) raises -> ClientUpdate:
        var v: Float32 = Float32(0.0) / Float32(0.0) if self.diverge else 0.1
        var d = List[Float32](length=len(global_weights), fill=v)
        return ClientUpdate(self.client_id, d^, 10, True)


def test_with_orchestrator_bad_client_sits_out_then_returns() raises:
    var reg = _registry(3)
    var clients = List[_Client]()
    clients.append(_Client("c0", False))
    clients.append(_Client("c1", False))
    clients.append(_Client("c2", True))
    var orch = FederatedOrchestrator[_Client](List[Float32](length=2, fill=0.0))
    var h = ClientHealth(2, 1)

    # c2 sends NaN in rounds 0 and 1, so it gets benched.
    for r in range(2):
        var m = orch.run_round(reg, clients, RoundConfig(3, 2, UInt64(r)))
        assert_equal(m.selected_count, 3)
        h.record_round(reg, m.accepted_client_ids, m.skipped_client_ids)
    assert_true("c2" in reg.blacklisted)

    # Round 2 runs without c2, then it comes back.
    var m2 = orch.run_round(reg, clients, RoundConfig(3, 2, 2))
    assert_equal(m2.selected_count, 2)
    h.record_round(reg, m2.accepted_client_ids, m2.skipped_client_ids)
    assert_true("c2" in reg.active)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
