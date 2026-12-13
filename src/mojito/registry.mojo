from std.collections import List


fn _index_of(ids: List[String], client_id: String) -> Int:
    for i in range(len(ids)):
        if ids[i] == client_id:
            return i
    return -1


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
