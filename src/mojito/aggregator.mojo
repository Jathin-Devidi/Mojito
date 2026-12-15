from std.collections import List
from std.math import isinf, isnan


fn _is_all_finite(values: List[Float32]) -> Bool:
    """Returns True if every element in values is finite (neither NaN nor Inf)."""
    for i in range(len(values)):
        if isnan(values[i]) or isinf(values[i]):
            return False
    return True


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


struct AggregationReport(Copyable, Movable):
    """Result and audit summary produced by a federated aggregation round."""

    var delta: List[Float32]
    var accepted_count: Int
    var skipped_count: Int
    var skipped_client_ids: List[String]

    fn __init__(
        out self,
        var delta: List[Float32],
        accepted_count: Int,
        skipped_count: Int,
        var skipped_client_ids: List[String],
    ):
        self.delta = delta^
        self.accepted_count = accepted_count
        self.skipped_count = skipped_count
        self.skipped_client_ids = skipped_client_ids^


trait Aggregator:
    """Pluggable aggregation interface for the Return stage of a federated round."""

    fn aggregate(self, updates: List[ClientUpdate]) raises -> List[Float32]:
        ...


struct FedAvg(Aggregator, Copyable, Movable):
    """SIMD-accelerated Federated Averaging (FedAvg) aggregator.

    Computes the example-count-weighted average delta across all valid, finite
    client updates: sum(n_i * delta_i) / sum(n_i).
    """

    fn __init__(out self):
        pass

    fn aggregate_with_report(
        self, updates: List[ClientUpdate]
    ) raises -> AggregationReport:
        var dim = -1
        var total_examples = 0
        var accepted_count = 0
        var skipped_count = 0
        var skipped_client_ids = List[String]()
        var is_valid = List[Bool](capacity=len(updates))

        for i in range(len(updates)):
            if not updates[i].success or updates[i].example_count <= 0:
                is_valid.append(False)
                skipped_count += 1
                skipped_client_ids.append(updates[i].client_id)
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

            if not _is_all_finite(updates[i].delta):
                is_valid.append(False)
                skipped_count += 1
                skipped_client_ids.append(updates[i].client_id)
                continue

            is_valid.append(True)
            accepted_count += 1
            total_examples += updates[i].example_count

        if dim == -1 or total_examples <= 0 or accepted_count == 0:
            raise Error("No valid client updates available for aggregation")

        var aggregated = List[Float32](capacity=dim)
        aggregated.resize(dim, 0.0)
        var out_ptr = aggregated.unsafe_ptr()
        var simd_end = dim - (dim % 8)

        for i in range(len(updates)):
            if not is_valid[i]:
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

        return AggregationReport(
            aggregated^,
            accepted_count,
            skipped_count,
            skipped_client_ids^,
        )

    fn aggregate(self, updates: List[ClientUpdate]) raises -> List[Float32]:
        var report = self.aggregate_with_report(updates)
        return report.delta.copy()


fn apply_update(mut weights: List[Float32], delta: List[Float32]) raises:
    """Applies an aggregated finite delta vector onto global weights in-place."""
    var dim = len(weights)
    if dim != len(delta):
        raise Error(
            "Parameter update length mismatch: expected "
            + String(dim)
            + ", got "
            + String(len(delta))
        )

    if not _is_all_finite(delta):
        raise Error("Cannot apply non-finite delta to global weights")

    var w_ptr = weights.unsafe_ptr()
    var d_ptr = delta.unsafe_ptr()
    var simd_end = dim - (dim % 8)

    for j in range(0, simd_end, 8):
        w_ptr.store[8](j, w_ptr.load[8](j) + d_ptr.load[8](j))
    for j in range(simd_end, dim):
        weights[j] += delta[j]
