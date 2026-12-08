# FedProx-Share

Federated learning experiments in PyTorch that combine two remedies for client drift:

1. **FedProx** (Li et al., 2020): each client adds a proximal term `(μ/2)·‖w − w_global‖²` to its local loss, so local models stay near the global model.
2. **Data sharing** (Zhao et al., 2018): the server distributes a small **globally shared dataset**, and every selected client trains on it together with its own data.

**FedProx-Share** applies both at once.

![MNIST: FedProx vs. FedProx-Share](results/mnist_fedprox_vs_fedprox_share.png)

## Results

### FedProx vs. FedProx-Share (MNIST)

Single-layer perceptron, 100 clients with 600 images each, 10 clients per round, 1 local epoch, SGD (lr = 0.01), μ = 0.01, 20 rounds.

| Method | Round 1 | Round 5 | Round 20 |
|---|---|---|---|
| FedProx | 19.1% | 66.3% | 80.7% |
| FedProx-Share (5% shared data) | 69.8% | 83.2% | **87.1%** |

Sharing 5% of the data (3,000 images) adds 6.4 points after 20 rounds, and FedProx-Share passes the baseline's final accuracy by round 4.

### FedAvg vs. FedProx (CNNs, no shared data)

10 clients, all training every round, μ = 0.01. Values are read off the saved plots.

| Dataset | Rounds | lr | FedAvg | FedProx |
|---|---|---|---|---|
| CIFAR-10 | 100 | 0.001 | ≈ 31% | ≈ 40% |
| MNIST | 100 | 0.001 | ≈ 96% | ≈ 96% |
| CIFAR-10 | 300 | 0.01 | ≈ 65% peak, ≈ 63% final | ≈ 65% peak, ≈ 63% final |

At 300 rounds the two CIFAR-10 curves are almost identical. The gap at 100 rounds comes mostly from the FedAvg run staying at 10% for its first ~30 rounds, which looks like an initialisation effect at the low learning rate (one seed per run).

| CIFAR-10, 100 rounds | CIFAR-10, 300 rounds |
|---|---|
| ![](results/cifar10_fedavg_vs_fedprox_100rounds.png) | ![](results/cifar10_fedavg_vs_fedprox_300rounds.png) |

*In these saved plots, "FedShare" and "without FedProx" mean **FedAvg**: these runs use no shared data.*

## Notebooks

| Notebook | What it runs | Runtime (as recorded) |
|---|---|---|
| [`01_fedprox_mnist_baseline.ipynb`](01_fedprox_mnist_baseline.ipynb) | FedProx on MNIST, perceptron | about a minute (estimate) |
| [`02_fedprox_share_mnist.ipynb`](02_fedprox_share_mnist.ipynb) | FedProx-Share on MNIST, perceptron | about a minute (estimate) |
| [`03_fedavg_vs_fedprox_cnn_100rounds.ipynb`](03_fedavg_vs_fedprox_cnn_100rounds.ipynb) | FedAvg vs. FedProx, CNNs on CIFAR-10 and MNIST, 100 rounds | ~2.5 h |
| [`04_fedavg_vs_fedprox_cifar_300rounds.ipynb`](04_fedavg_vs_fedprox_cifar_300rounds.ipynb) | FedAvg vs. FedProx, CNN on CIFAR-10, 300 rounds | ~4 h |

## Run it

```bash
pip install -r requirements.txt
jupyter notebook
```

MNIST and CIFAR-10 download into `./data` on first run.

## Limitations

- **The client data is close to IID.** Notebooks 01–02 split MNIST into sequential chunks, and 03–04 give every client a fresh random sample each round. FedProx and data sharing are designed for **non-IID** clients, so these runs understate what both methods are for.
- **The two MNIST runs don't use the same compute.** With sharing, each client trains on 3,600 images instead of 600, so it takes about 5.7× more SGD steps per round.
- **The shared set comes from the clients' own training pool.** In a real deployment it would be separate data held by the server.
- **One run per configuration, with no fixed seed.**

## Next steps

- Non-IID client splits (Dirichlet α = 0.1, or 2 classes per client).
- A four-way comparison: FedAvg, FedProx, FedAvg + Share, FedProx + Share, with equal local steps and a held-out shared set.
- Mean ± std over 3 seeds, and a sweep of shared-data size (1%, 5%, 10%) and μ.

## References

- T. Li, A. K. Sahu, M. Zaheer, M. Sanjabi, A. Talwalkar, V. Smith. *Federated Optimization in Heterogeneous Networks.* MLSys 2020. [arXiv:1812.06127](https://arxiv.org/abs/1812.06127)
- Y. Zhao, M. Li, L. Lai, N. Suda, D. Civin, V. Chandra. *Federated Learning with Non-IID Data.* 2018. [arXiv:1806.00582](https://arxiv.org/abs/1806.00582)
- B. McMahan, E. Moore, D. Ramage, S. Hampson, B. Agüera y Arcas. *Communication-Efficient Learning of Deep Networks from Decentralized Data.* AISTATS 2017. [arXiv:1602.05629](https://arxiv.org/abs/1602.05629)
