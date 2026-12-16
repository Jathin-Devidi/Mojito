from std.collections import Dict, List
from .registry import ClientRegistry


struct ClientHealth(Movable):
    """Benches failing clients and brings them back later (Manage stage).

    A client skipped `max_failures` rounds in a row is blacklisted, and is
    promoted back with a clean record after `cooldown_rounds` rounds.
    """

    var max_failures: Int
    var cooldown_rounds: Int
    var streaks: Dict[String, Int]
    var benched: Dict[String, Int]  # client id -> rounds left on the bench

    fn __init__(out self, max_failures: Int, cooldown_rounds: Int) raises:
        if max_failures < 1 or cooldown_rounds < 1:
            raise Error(
                "ClientHealth: need max_failures >= 1 and cooldown_rounds >= 1"
                + " (got "
                + String(max_failures)
                + ", "
                + String(cooldown_rounds)
                + ")"
            )
        self.max_failures = max_failures
        self.cooldown_rounds = cooldown_rounds
        self.streaks = Dict[String, Int]()
        self.benched = Dict[String, Int]()

    fn record_round(
        mut self,
        mut registry: ClientRegistry,
        accepted: List[String],
        skipped: List[String],
    ) raises:
        # Runs first so a client benched this round serves the full cooldown.
        var ids = List[String]()
        for cid in self.benched.keys():
            ids.append(cid)
        for cid in ids:
            var left = self.benched[cid] - 1
            if left > 0:
                self.benched[cid] = left
                continue
            _ = self.benched.pop(cid)
            # It may have been promoted by hand already.
            if cid in registry.blacklisted:
                registry.promote(cid)

        for cid in accepted:
            _ = self.streaks.pop(cid, 0)

        for cid in skipped:
            var streak = self.streaks.get(cid, 0) + 1
            if streak < self.max_failures:
                self.streaks[cid] = streak
                continue
            _ = self.streaks.pop(cid, 0)
            # blacklist() raises for unknown or already blacklisted ids.
            if cid in registry.active:
                registry.blacklist(cid)
                self.benched[cid] = self.cooldown_rounds
