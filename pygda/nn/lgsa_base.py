import math
import random
from collections import deque
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.utils import degree, to_scipy_sparse_matrix


class _BranchOutput(NamedTuple):
    local_embedding: torch.Tensor
    local_logits: torch.Tensor
    global_embedding: torch.Tensor
    global_logits: torch.Tensor
    fused_embedding: torch.Tensor
    fused_logits: torch.Tensor
    gate: torch.Tensor


class _LocalBranch(nn.Module):
    """Encode features and propagated source labels with shared GCN layers."""

    def __init__(self, in_dim, hid_dim, num_classes, num_layers, dropout):
        super().__init__()
        dims = [in_dim + num_classes] + [hid_dim] * num_layers
        self.convs = nn.ModuleList(GCNConv(a, b) for a, b in zip(dims, dims[1:]))
        self.classifier = nn.Linear(hid_dim, num_classes)
        self.dropout = dropout

    def forward(self, x, label_signal, edge_index):
        h = torch.cat((x, label_signal), dim=1)
        for i, conv in enumerate(self.convs):
            h = F.relu(conv(h, edge_index))
            if i < len(self.convs) - 1:
                h = F.dropout(h, self.dropout, self.training)
        return h, self.classifier(h)


class _GlobalBranch(nn.Module):
    """Encode features and structural descriptors without message passing."""

    def __init__(self, in_dim, hid_dim, num_classes, num_layers, dropout):
        super().__init__()
        dims = [in_dim] + [hid_dim] * num_layers
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        self.classifier = nn.Linear(hid_dim, num_classes)
        self.dropout = dropout

    def forward(self, x, descriptor):
        h = torch.cat((x, descriptor), dim=1)
        for i, layer in enumerate(self.layers):
            h = F.relu(layer(h))
            if i < len(self.layers) - 1:
                h = F.dropout(h, self.dropout, self.training)
        return h, self.classifier(h)


class _Fusion(nn.Module):
    """Weight the two embeddings by their relative prediction reliability."""

    def __init__(self, hid_dim, num_classes, adaptive):
        super().__init__()
        self.omega = nn.Parameter(torch.tensor(1.0))
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.classifier = nn.Linear(hid_dim, num_classes)
        self.log_num_classes = torch.tensor(float(num_classes)).log().item()
        self.adaptive = adaptive

    def reliability(self, logits):
        probs = logits.softmax(dim=1)
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
        return 1.0 - entropy / self.log_num_classes

    def forward(self, local, local_logits, global_, global_logits):
        if self.adaptive:
            gap = self.reliability(local_logits) - self.reliability(global_logits)
            gate = torch.sigmoid(F.softplus(self.omega) * gap + self.bias)
        else:
            gate = local.new_full((local.size(0),), 0.5)
        fused = gate[:, None] * local + (1.0 - gate[:, None]) * global_
        return fused, self.classifier(fused), gate


class _ProjectionHead(nn.Module):
    """Project a target embedding onto the unit sphere for InfoNCE."""

    def __init__(self, hid_dim, projection_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, projection_dim),
        )

    def forward(self, h):
        return F.normalize(self.net(h), dim=1, eps=1e-8)


class LGSABase(nn.Module):
    """
    From Small to Large: Cross-Scale Graph Domain Adaptation via
    Local-Global Structural Alignment (NeurIPS 2026).

    Parameters
    ----------
    in_dim : int
        Node feature dimension before appending labels or descriptors.
    hid_dim : int
        Embedding dimension shared by the two branches.
    num_classes : int
        Number of classes in the full label space.
    num_layers : int, optional
        Number of layers in each encoder. Default: ``2``.
    projection_dim : int, optional
        Output dimension of each contrastive projection. Default: ``16``.
    dropout : float, optional
        Dropout probability between encoder layers. Default: ``0.5``.
    descriptor_dim : int, optional
        Number of structural features per node. Default: ``4``.
    use_global_branch : bool, optional
        Enable the global MLP and fusion classifier. Default: ``True``.
    use_adaptive_fusion : bool, optional
        Learn the entropy gate. A disabled gate averages both embeddings.
        Default: ``True``.
    """

    def __init__(
        self,
        in_dim,
        hid_dim,
        num_classes,
        num_layers=2,
        projection_dim=16,
        dropout=0.5,
        descriptor_dim=4,
        use_global_branch=True,
        use_adaptive_fusion=True,
    ):
        super().__init__()
        self.local = _LocalBranch(in_dim, hid_dim, num_classes, num_layers, dropout)
        self.global_ = None
        if use_global_branch:
            self.global_ = _GlobalBranch(
                in_dim + descriptor_dim, hid_dim, num_classes, num_layers, dropout,
            )
        self.fusion = _Fusion(hid_dim, num_classes, use_adaptive_fusion)
        self.local_projection = _ProjectionHead(hid_dim, projection_dim)
        self.global_projection = _ProjectionHead(hid_dim, projection_dim)

    def forward(self, x, label_signal, edge_index, descriptor=None, node_slice=None):
        """
        Encode one domain and fuse its local and global representations.

        Parameters
        ----------
        x : torch.Tensor
            Node features, including recruited nodes on the source side.
        label_signal : torch.Tensor
            Diffused source labels or an all-zero target signal.
        edge_index : torch.Tensor
            Edges of the augmented source or the full target graph.
        descriptor : torch.Tensor, optional
            Standardised descriptors for the retained nodes. Only the global
            branch uses them. Default: ``None``.
        node_slice : slice or torch.Tensor, optional
            Original source rows to retain after graph convolution. The target
            keeps every row. Default: ``None``.

        Returns
        -------
        namedtuple
            Local, global and fused embeddings and logits, followed by the
            per-node local weight. With the global branch disabled, all
            predictions use the local classifier and the weight is one.
        """
        local, local_logits = self.local(x, label_signal, edge_index)
        if node_slice is not None:
            local, local_logits, x = local[node_slice], local_logits[node_slice], x[node_slice]
        if self.global_ is None:
            return _BranchOutput(
                local, local_logits, local, local_logits, local, local_logits,
                local.new_ones(local.size(0)),
            )
        global_h, global_logits = self.global_(x, descriptor)
        fused, logits, gate = self.fusion(local, local_logits, global_h, global_logits)
        return _BranchOutput(local, local_logits, global_h, global_logits, fused, logits, gate)


def _sample_source_nodes(edge_index, num_nodes, ratio, seed, alpha, num_bfs_clusters, min_nodes):
    """Select sorted source IDs by clustered BFS followed by random-restart DFS."""
    
    budget = min(num_nodes, max(min_nodes, math.floor(num_nodes * ratio)))
    bfs_budget = math.floor(budget * alpha)
    clusters = num_bfs_clusters or max(1, math.ceil(math.sqrt(bfs_budget)))
    rng = random.Random(seed)
    adj = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes).tocsr()

    def neighbours(node):
        return adj.indices[adj.indptr[node]:adj.indptr[node + 1]].tolist()

    selected = set()
    if bfs_budget:
        per_cluster = math.ceil(bfs_budget / clusters)
        roots = list(range(num_nodes))
        rng.shuffle(roots)
        for root in roots:
            if len(selected) == bfs_budget:
                break
            if root in selected:
                continue
            # Exhausted clusters restart without a per-cluster limit after K seeds.
            limit = min(bfs_budget, len(selected) + per_cluster) if clusters > 0 else bfs_budget
            clusters -= 1
            selected.add(root)
            queue = deque([root])
            while queue and len(selected) < limit:
                candidates = neighbours(queue.popleft())
                rng.shuffle(candidates)
                for node in candidates:
                    if node not in selected:
                        selected.add(node)
                        queue.append(node)
                        if len(selected) == limit:
                            break

    if len(selected) < budget:
        roots = [node for node in range(num_nodes) if node not in selected]
        rng.shuffle(roots)
        for node in roots:
            if len(selected) == budget:
                break
            if node in selected:
                continue
            selected.add(node)
            while len(selected) < budget:
                candidates = [v for v in neighbours(node) if v not in selected]
                if not candidates:
                    break
                node = rng.choice(candidates)
                selected.add(node)
    return torch.tensor(sorted(selected), dtype=torch.long)


def _structural_descriptor(edge_index, num_nodes):
    """Log-compress degree and cumulative two- and three-hop counts, keeping clustering raw."""
    # Inputs have already been symmetrised, deduplicated and stripped of loops.
    adj = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes).tocsr().astype(np.int8)
    deg = np.asarray(adj.sum(axis=1)).ravel()
    paths = adj @ adj
    closed = np.asarray(paths.multiply(adj).sum(axis=1)).ravel()
    denom = deg * (deg - 1.0)
    clustering = np.divide(closed, denom, out=np.zeros_like(denom), where=denom > 0)
    columns = [deg, clustering.clip(0, 1)]
    reach = adj
    for hop in (2, 3):
        if hop == 3:
            paths = paths @ adj
        paths.data[:] = 1
        reach = reach.maximum(paths)
        columns.append(np.asarray(reach.sum(axis=1)).ravel() - reach.diagonal())
    phi = torch.from_numpy(np.stack(columns, axis=1)).float()
    phi[:, (0, 2, 3)] = phi[:, (0, 2, 3)].log1p()
    return phi


@torch.no_grad()
def _augment_source(source, target_x, num_neighbours):
    """Attach the top cosine neighbours of each source node, sharing repeated recruits."""
    count = max(0, min(num_neighbours, target_x.size(0)))
    if count == 0:
        return torch.empty(0, dtype=torch.long, device=target_x.device)
    source_norm = F.normalize(source.x, dim=1, eps=1e-8)
    target_norm = F.normalize(target_x, dim=1, eps=1e-8)
    topk = torch.cat([
        (block @ target_norm.t()).topk(count, dim=1).indices
        for block in source_norm.split(512)
    ])
    recruited, inverse = torch.unique(topk.flatten(), return_inverse=True)
    num_source = source.x.size(0)
    rows = torch.arange(num_source).repeat_interleave(count)
    cross = torch.stack((rows, inverse.cpu() + num_source))
    source.edge_index = torch.cat((source.edge_index, cross, cross.flip(0)), dim=1)
    source.x = torch.cat((source.x, target_x[recruited]), dim=0)
    return recruited


def _propagate_labels(source, num_classes, steps, teleport):
    """Diffuse one-hot source labels with symmetric normalization and teleportation."""
    start = torch.zeros(source.num_nodes, num_classes)
    start[:source.y.numel()] = F.one_hot(source.y, num_classes).float()
    if not source.edge_index.numel() or steps <= 0:
        return start
    row, col = source.edge_index
    inv = degree(row, source.num_nodes).clamp_min(1).pow(-0.5)
    weights = (inv[row] * inv[col]).unsqueeze(1)
    signal = start
    for _ in range(steps):
        aggregate = torch.zeros_like(signal).index_add_(0, row, signal[col] * weights)
        signal = (1.0 - teleport) * aggregate + teleport * start
    return signal


def _prototypes(embedding, labels, num_classes):
    """Return class means and a mask of classes actually present."""
    sums = embedding.new_zeros(num_classes, embedding.size(1))
    sums.index_add_(0, labels, embedding)
    counts = torch.bincount(labels, minlength=num_classes)
    return sums / counts.clamp_min(1).unsqueeze(1), counts > 0


def _classification_losses(source, target, labels, confident, pseudo_labels):
    """Compute fused and local losses, aligning prototypes only for shared classes."""
    fused = F.cross_entropy(source.fused_logits, labels)
    local = F.cross_entropy(source.local_logits, labels)
    if confident.any():
        selected = pseudo_labels[confident]
        fused = fused + F.cross_entropy(target.fused_logits[confident], selected)
        classes = source.local_logits.size(1)
        src, present_s = _prototypes(source.local_embedding, labels, classes)
        tgt, present_t = _prototypes(target.local_embedding[confident], selected, classes)
        shared = present_s & present_t
        local = local + (src[shared] - tgt[shared]).square().sum(dim=1).sum()
    return fused, local


def _consistency_loss(local, global_, temperature, max_nodes):
    """Compute one-way target InfoNCE with a common node subset for both views."""
    if local.size(0) < 2:
        return local.sum() * 0.0
    if max_nodes and local.size(0) > max_nodes:
        nodes = torch.randperm(local.size(0), device=local.device)[:max_nodes]
        local, global_ = local[nodes], global_[nodes]
    logits = local @ global_.t() / temperature
    return F.cross_entropy(logits, torch.arange(local.size(0), device=local.device))
