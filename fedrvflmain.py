# main.py
import multiprocessing
import numpy as np
from fedclient import FDLClient
import flwr as fl
from fedserver import start_server

n_clients = 5
dict_size = 50
n_features = 100
samples_per_client = 200

# Synthetic data generator
def generate_data(n_samples, n_features):
    D_true = np.random.randn(n_features, dict_size)
    X_true = np.random.randn(dict_size, n_samples)
    Y = D_true @ X_true + 0.01 * np.random.randn(n_features, n_samples)
    return Y

# Each client runs in its own process
def client_fn(cid, D_init):
    from client import FDLClient
    X_local = generate_data(samples_per_client, n_features)
    client = FDLClient(X_local, D_init)
    fl.client.start_numpy_client(server_address="0.0.0.0:8080", client=client)

if __name__ == "__main__":
    # Initialize dictionary
    D_init = np.random.randn(n_features, dict_size)
    D_init /= np.linalg.norm(D_init, axis=0)

    # Start server in a separate process
    server_proc = multiprocessing.Process(target=start_server)
    server_proc.start()

    # Start clients
    client_procs = []
    for i in range(n_clients):
        p = multiprocessing.Process(target=client_fn, args=(i, D_init))
        p.start()
        client_procs.append(p)

    # Wait for clients to finish
    for p in client_procs:
        p.join()

    server_proc.terminate()

