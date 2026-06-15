#  This file is part of the NssMPClib project.
#  Copyright (c) 2024 XDU NSS lab,
#  Licensed under the MIT license. See LICENSE in the project root for license information.

"""
Secure Graph Neural Network layers.

Mirrors torch_geometric.nn: GCNConv, global_max_pool.
"""

import torch

from nssmpc.application.neural_network.functional.functional import torch2share
from nssmpc.config import DEVICE, SCALE_BIT
from nssmpc.infra.tensor import RingTensor


class SecGCNConv(torch.nn.Module):
    """
    Secure Graph Convolution (corresponds to torch_geometric.nn.GCNConv).

    Forward = MatMul (Beaver) + scatter_add with public edge_index (local).
    """

    def __init__(self, in_channels, out_channels, device=DEVICE):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.zeros([out_channels, in_channels], dtype=torch.int64),
            requires_grad=False)
        self.bias = torch.nn.Parameter(
            torch.zeros(out_channels, dtype=torch.int64), requires_grad=False)
        self.device = device

    def forward(self, x, edge_index):
        """
        Args:
            x: (N, C_in)  AdditiveSecretSharing — node features.
            edge_index: (2, E)  LongTensor — public graph edges.
        Returns:
            (N, C_out)  AdditiveSecretSharing
        """
        # 1. Linear transform  — MatMul (Beaver triples)
        weight = torch2share(self.weight, x.__class__, x.dtype)
        x = x @ weight.T

        # 2. Normalization  — public, from edge_index (move to x's device)
        dev = x.item.tensor.device
        edge_index = edge_index.to(dev)
        row, col = edge_index
        N = x.shape[0]
        deg = torch.zeros(N, dtype=torch.int64, device=dev)
        deg.scatter_add_(0, row, torch.ones_like(row, dtype=torch.int64))
        deg = deg.float().clamp(min=1)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        # 3. Message passing — local float scatter → re-quantize (zero-comm)
        scale = 2 ** SCALE_BIT
        x_ring = x.item                               # RingTensor (local share)
        C = x_ring.shape[1]
        x_float = x_ring.tensor.float() / scale
        out_float = torch.zeros(N, C, device=dev)
        out_float.scatter_add_(0, col.unsqueeze(-1).expand(-1, C),
                               x_float[row] * norm.unsqueeze(-1))
        out_int = (out_float * scale).round().to(torch.int64)
        out = x.__class__(RingTensor(out_int, dtype=x.dtype, device=x.device))

        # 4. Bias
        bias = torch2share(self.bias, x.__class__, x.dtype)
        return out + bias


class SecGlobalMaxPool(torch.nn.Module):
    """
    Secure global max pooling over graph nodes.

    Corresponds to torch_geometric.nn.global_max_pool(x, batch).

    batch indices are public (derived from SMILES graph), so each party
    independently computes max on their local share in each group.
    """

    def forward(self, x, batch):
        """
        Args:
            x: (N, C)  AdditiveSecretSharing — node features.
            batch: (N,)  LongTensor — public graph assignment.
        Returns:
            (B, C)  AdditiveSecretSharing
        """
        n_graphs = int(batch.max().item()) + 1
        outputs = []
        for g in range(n_graphs):
            mask = (batch == g).nonzero(as_tuple=True)[0]
            seg = x[mask]                                # (n_g, C)
            pooled = x.__class__.max(seg, dim=0)         # FSS pairwise max
            outputs.append(pooled.unsqueeze(0))
        return x.__class__.cat(outputs, dim=0)          # (B, C)
