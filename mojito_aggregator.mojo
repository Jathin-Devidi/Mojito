from std.collections import List


struct ClientUpdate(Copyable, Movable):
    """Update record returned by a federated client after local training."""

    var client_id: String
    var delta: List[Float32]
    var example_count: Int
    var success: Bool

    fn __init__(
        out self,
        client_id: String,
        var delta: List[Float32],
        example_count: Int,
        success: Bool = True,
    ):
        self.client_id = client_id
        self.delta = delta^
        self.example_count = example_count
        self.success = success


trait Aggregator:
    """Pluggable aggregation interface for the Return stage of a federated round."""

    fn aggregate(self, updates: List[ClientUpdate]) raises -> List[Float32]:
        ...
