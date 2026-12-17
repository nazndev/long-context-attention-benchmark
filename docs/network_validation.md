# Network validation

`nvidia-smi topo -m` is the record for how GPUs in one server are connected. The words PCIe and NVLink are copied from that output. They are not inferred from the GPU product name.

Two-node runs set `SPBENCH_NODES=2`, `NCCL_SOCKET_IFNAME`, `MASTER_ADDR`, `MASTER_PORT`, and a distinct `NODE_RANK` on each server. The same git commit and the same command, apart from the node rank, run on both servers.

`NCCL_SOCKET_IFNAME` chooses an interface. It does not prove the link speed. Record the negotiated speed from the switch or `ethtool` before calling a result 100 Gb Ethernet. A TCP path and an RDMA/RoCE path are different and stay labeled as such.

Kaggle and Colab sessions are one machine. They are not the two-server comparison.
