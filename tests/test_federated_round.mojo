from std.collections import List
from std.testing import TestSuite, assert_almost_equal, assert_equal
from mojito.local_training import FederatedClient
from mojito.aggregator import ClientUpdate, FedAvg


def _client_data(
    c: Int, n: Int, dim: Int, num_clients: Int, het: Float32
) -> Tuple[List[Float32], List[Float32]]:
    var features = List[Float32](capacity=n * dim)
    var labels = List[Float32](capacity=n)
    var spread: Float32 = 1.0 + het * Float32(c) * 0.15
    var centre: Float32 = Float32(c) - Float32(num_clients - 1) / 2.0
    for i in range(n):
        var y: Float32 = 0.0
        for j in range(dim):
            var x = (Float32((i * 7 + j * 13 + c * 3) % 10) / 10.0 - 0.5) * spread
            var w_true = Float32(j + 1) * 0.1 + het * centre * 0.05
            features.append(x)
            y += x * w_true
        labels.append(y)
    return (features^, labels^)


def _client_mse(c: Int, weights: List[Float32]) -> Float32:
    var data = _client_data(c, 200, 8, 5, 1.0)
    var total: Float32 = 0.0
    for i in range(200):
        var pred: Float32 = 0.0
        for j in range(8):
            pred += weights[j] * data[0][i * 8 + j]
        var err = pred - data[1][i]
        total += err * err
    return total / 200.0


def _global_loss(weights: List[Float32]) -> Float32:
    # all five clients have 200 examples, so the weighted mean is the plain mean
    var total: Float32 = 0.0
    for c in range(5):
        total += _client_mse(c, weights)
    return total / 5.0


def _run_rounds(rounds: Int) raises -> List[Float32]:
    var num_clients = 5
    var dim = 8
    var n = 200
    var global_w = List[Float32](capacity=dim)
    for _ in range(dim):
        global_w.append(0.0)
    var agg = FedAvg()
    for _ in range(rounds):
        var updates = List[ClientUpdate]()
        for c in range(num_clients):
            var data = _client_data(c, n, dim, num_clients, 1.0)
            var client = FederatedClient(dim, 0.3)
            for j in range(dim):
                client.weights[j] = global_w[j]
            _ = client.train_local(data[0], data[1], 5, n)
            var delta = client.get_parameter_delta(global_w)
            updates.append(ClientUpdate("client_" + String(c), delta^, n))
        var avg_delta = agg.aggregate(updates)
        for j in range(dim):
            global_w[j] += avg_delta[j]
    return global_w^


def test_client_start_losses_match_reference() raises:
    # Posted in discussion #6 (het = 1.0, weights = 0)
    var expected = List[Float32](capacity=5)
    expected.append(0.0512000)
    expected.append(0.0815983)
    expected.append(0.1243840)
    expected.append(0.1827072)
    expected.append(0.2600960)
    var zeros = List[Float32](capacity=8)
    for _ in range(8):
        zeros.append(0.0)
    for c in range(5):
        assert_almost_equal(_client_mse(c, zeros), expected[c], atol=1e-5)


def test_one_round_matches_numpy_reference() raises:
    var expected = List[Float32](capacity=8)
    expected.append(0.07529947)
    expected.append(-0.01631286)
    expected.append(-0.01452847)
    expected.append(0.09863117)
    expected.append(0.11820816)
    expected.append(0.01934340)
    expected.append(0.11151181)
    expected.append(0.19396479)
    var w = _run_rounds(1)
    assert_equal(len(w), 8)
    for j in range(8):
        assert_almost_equal(w[j], expected[j], atol=1e-5)
    assert_almost_equal(_global_loss(w), Float32(0.08445416), atol=1e-5)


def test_three_rounds_match_numpy_reference() raises:
    var expected = List[Float32](capacity=8)
    expected.append(0.09161596)
    expected.append(-0.00542756)
    expected.append(0.05567611)
    expected.append(0.18604738)
    expected.append(0.25295374)
    expected.append(0.15685529)
    expected.append(0.27231386)
    expected.append(0.39550769)
    var w = _run_rounds(3)
    for j in range(8):
        assert_almost_equal(w[j], expected[j], atol=1e-5)
    assert_almost_equal(_global_loss(w), Float32(0.04465500), atol=1e-5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()