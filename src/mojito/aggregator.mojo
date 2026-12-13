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


struct FedAvg(Aggregator, Copyable, Movable):
    """SIMD-accelerated Federated Averaging (FedAvg) aggregator.

    Computes the example-count-weighted average delta across all successful
    client updates: sum(n_i * delta_i) / sum(n_i).
    """

    fn __init__(out self):
        pass

    fn aggregate(self, updates: List[ClientUpdate]) raises -> List[Float32]:
        var dim = -1
        var total_examples = 0

        for i in range(len(updates)):
            if not updates[i].success or updates[i].example_count <= 0:
                continue

            var current_dim = len(updates[i].delta)
            if dim == -1:
                dim = current_dim
            elif current_dim != dim:
                raise Error(
                    "Client update delta length mismatch: expected "
                    + String(dim)
                    + ", got "
                    + String(current_dim)
                )

            total_examples += updates[i].example_count

        if dim == -1 or total_examples <= 0:
            raise Error("No valid client updates available for aggregation")

        var aggregated = List[Float32](capacity=dim)
        aggregated.resize(dim, 0.0)
        var out_ptr = aggregated.unsafe_ptr()
        var simd_end = dim - (dim % 8)

        for i in range(len(updates)):
            if not updates[i].success or updates[i].example_count <= 0:
                continue

            var weight = Float32(updates[i].example_count)
            var delta_ptr = updates[i].delta.unsafe_ptr()

            for j in range(0, simd_end, 8):
                out_ptr.store[8](
                    j, out_ptr.load[8](j) + weight * delta_ptr.load[8](j)
                )
            for j in range(simd_end, dim):
                aggregated[j] += weight * updates[i].delta[j]

        var inv_total = Float32(1.0) / Float32(total_examples)
        for j in range(0, simd_end, 8):
            out_ptr.store[8](j, out_ptr.load[8](j) * inv_total)
        for j in range(simd_end, dim):
            aggregated[j] *= inv_total

        return aggregated^
