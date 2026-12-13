from std.collections import List
from mojito.local_training import FederatedClient


fn main() raises:
    print("--- Mojito Local Training Spike ---")

    var size = 1024
    # Initialize client with 1D weight array of size 1024
    var client = FederatedClient(size, 0.01)

    # Placeholder for local data (Execution comes to this data)
    var local_features = List[Float32](capacity=size)
    for _ in range(size):
        local_features.append(0.0)

    var local_labels = List[Float32](capacity=1)
    local_labels.append(0.0)

    # Run a few local rounds
    for round in range(5):
        print("Round", round)
        client.local_train_step(local_features, local_labels)

    print("Local training complete. Ready for gradient collection.")

    # Real local training on a small synthetic regression problem
    print("--- Real local training (linear model, squared loss) ---")
    var dim = 8
    var n = 200
    var features = List[Float32](capacity=n * dim)
    var labels = List[Float32](capacity=n)
    for i in range(n):
        var y: Float32 = 0.0
        for j in range(dim):
            var x = Float32((i * 7 + j * 13) % 10) / 10.0 - 0.5
            features.append(x)
            y += x * Float32(j + 1) * 0.1
        labels.append(y)

    var trainer = FederatedClient(dim, 0.3)
    var original = List[Float32](capacity=dim)
    for j in range(dim):
        original.append(trainer.weights[j])
    for r in range(5):
        var loss = trainer.train_local(features, labels, 1, n)
        print("Round", r, "loss", loss)
    var delta = trainer.get_parameter_delta(original)
    print("Delta length:", len(delta), "first value:", delta[0])
