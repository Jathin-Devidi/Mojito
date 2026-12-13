from std.collections import List


fn _index_of(ids: List[String], client_id: String) -> Int:
    for i in range(len(ids)):
        if ids[i] == client_id:
            return i
    return -1


# Own RNG state, so a recorded round_seed replays the same selection.
fn _splitmix64(mut state: UInt64) -> UInt64:
    state += 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


struct ClientRegistry(Movable):
    """Tracks which clients can take part in a federated round (Find stage)."""

    var active: List[String]
    var blacklisted: List[String]

    fn __init__(out self):
        self.active = List[String]()
        self.blacklisted = List[String]()

    fn register(mut self, client_id: String) raises:
        if client_id in self.active or client_id in self.blacklisted:
            raise Error("Client " + client_id + " is already registered")
        self.active.append(client_id)

    fn blacklist(mut self, client_id: String) raises:
        var i = _index_of(self.active, client_id)
        if i == -1:
            raise Error("Cannot blacklist " + client_id + ": client not active")
        self.blacklisted.append(self.active.pop(i))

    fn promote(mut self, client_id: String) raises:
        var i = _index_of(self.blacklisted, client_id)
        if i == -1:
            raise Error(
                "Cannot promote " + client_id + ": client not blacklisted"
            )
        self.active.append(self.blacklisted.pop(i))

    fn select(
        self, k: Int, min_clients: Int, round_seed: UInt64
    ) raises -> List[String]:
        if min_clients < 1 or min_clients > k:
            raise Error(
                "Cannot select: invalid selection, need 1 <= min_clients <= k"
                + " (got k="
                + String(k)
                + ", min_clients="
                + String(min_clients)
                + ")"
            )
        var n = len(self.active)
        if n < min_clients:
            raise Error(
                "Cannot select: not enough clients ("
                + String(n)
                + " active, need "
                + String(min_clients)
                + ")"
            )

        var pool = self.active.copy()
        var count = min(k, n)
        var selected = List[String](capacity=count)
        var state = round_seed
        for i in range(count):
            var j = i + Int(_splitmix64(state) % UInt64(n - i))
            pool.swap_elements(i, j)
            selected.append(pool[i])
        return selected^
