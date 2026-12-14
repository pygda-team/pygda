from copy import deepcopy
from math import exp
from time import perf_counter

import numpy as np
import scipy.linalg
import scipy.sparse
import torch
import torch.nn.functional as F
from sklearn.neighbors import KDTree
from torch_geometric.data import Data

from .base import BaseGDA
from ..metrics import eval_macro_f1, eval_micro_f1
from ..nn.graphinflu_base import GraphInfluBase
from ..utils import logger


def _batches(nodes, size, rng):
    """
    Sample repeated shuffled passes, dropping incomplete batches when possible.

    Yields
    ------
    torch.Tensor
        The next batch. A set shorter than size is used in full.
    """
    while True:
        order = nodes[rng.permutation(nodes.numel())]
        for start in range(0, max(1, nodes.numel() - size + 1), size):
            yield order[start : start + size]


class GraphInflu(BaseGDA):
    """
    Grasp the Key Takeaways from Source Domain for Few Shot Graph Domain Adaptation (WWW 2025).

    Parameters
    ----------
    in_dim : int
        Shared feature width. Default: required.
    hid_dim : tuple of int
        Widths of the two graph aggregation layers. Default: required.
    num_classes : int
        Number of label columns. Default: required.
    dropout : float, optional
        Aggregator dropout. Default: 0.5.
    act : callable, optional
        Aggregator activation. Default: torch.nn.functional.relu.
    lr : float, optional
        Adam learning rate. Default: 0.003.
    weight_decay : float, optional
        Adam weight decay. Default: 0.00005.
    epoch : int, optional
        Number of training epochs. Default: 200.
    device : str or torch.device, optional
        Model device. Default: 'cuda:0'.
    batch_size : int, optional
        Source and target batch budget. Each sampler uses half. Default: 256.
    num_neigh : tuple of int, optional
        Fanouts for the two aggregation layers. Default: (20, 20).
    verbose : int, optional
        PyGDA logging level. Default: 2.
    target_shots : int, optional
        Labels per target class when train_mask is absent. Default: 0.
    source_ratio : float, optional
        Fraction of source nodes used for classification. Default: 1.0.
    soft : bool, optional
        Use soft logic reweighting for source classification. Default: False.
    k : int, optional
        Number of target neighbors used for soft logic. Default: 1.
    temperature : float, optional
        Divisor for classifier logits. Default: 20.0.
    cal_ssl : bool, optional
        Enable contrastive learning and minimax entropy. Default: True.
    ssl_param : float, optional
        Contrastive loss weight. Default: 0.1.
    mme_param : float, optional
        Minimax entropy loss weight. Default: 1.0.
    warmup : bool, optional
        Use the source-only training objective for gradient checkpoints.
        Default: False.
    ppr_alpha : float, optional
        Teleport probability for exact PPR. Default: 0.1.
    diff_k : int, optional
        Number of PPR entries kept per node. Default: 20.
    max_degree : int, optional
        Width of the sampled local neighbor table. Default: 32.
    seed : int, optional
        Torch seed applied at fit. Default: 200.
    source_sample_seed : int, optional
        NumPy seed for source preparation and splitting. Default: 200.
    target_sample_seed : int, optional
        NumPy seed for target preparation and splitting. Default: 200.

    Notes
    -----
    The author CLI uses aggregation widths (1024, 64).
    The released GraphInflu example supplies influence scores and enables
    soft reweighting. Supply target train_mask to use an existing split.
    Exact PPR uses quadratic memory. To reuse precomputed tables, supply
    local_idx, diffusion_idx and diffusion_weight in PyG Data node order.
    """

    def __init__(
        self,
        in_dim,
        hid_dim,
        num_classes,
        dropout=0.5,
        act=F.relu,
        lr=0.003,
        weight_decay=0.00005,
        epoch=200,
        device='cuda:0',
        batch_size=256,
        num_neigh=(20, 20),
        verbose=2,
        target_shots=0,
        source_ratio=1.0,
        soft=False,
        k=1,
        temperature=20.0,
        cal_ssl=True,
        ssl_param=0.1,
        mme_param=1.0,
        warmup=False,
        ppr_alpha=0.1,
        diff_k=20,
        max_degree=32,
        seed=200,
        source_sample_seed=200,
        target_sample_seed=200,
    ):
        super().__init__(
            in_dim=in_dim,
            hid_dim=hid_dim,
            num_classes=num_classes,
            num_layers=2,
            dropout=dropout,
            act=act,
            weight_decay=weight_decay,
            lr=lr,
            epoch=epoch,
            device=device,
            batch_size=batch_size,
            num_neigh=list(num_neigh),
            verbose=verbose,
        )
        
        self.target_shots, self.source_ratio = target_shots, source_ratio
        self.soft, self.k, self.temperature = soft, k, temperature
        self.cal_ssl, self.ssl_param, self.mme_param = cal_ssl, ssl_param, mme_param
        self.warmup = warmup
        self.ppr_alpha, self.diff_k, self.max_degree = ppr_alpha, diff_k, max_degree
        self.seed = seed
        self.source_sample_seed, self.target_sample_seed = source_sample_seed, target_sample_seed

    def init_model(self):
        """
        Initialize the shared two-view classifier.

        Returns
        -------
        GraphInfluBase
            Model on the configured device, with discrimination enabled when requested.
        """
        return GraphInfluBase(
            self.in_dim,
            self.hid_dim,
            self.num_classes,
            self.num_neigh,
            self.dropout,
            self.act,
            self.temperature,
            self.cal_ssl,
        ).to(self.device)

    def process_graph(self, data, rng=None):
        """
        Prepare row-normalized features and the local and PPR views.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph with features, edges, and optional labels and neighbor tables.
        rng : numpy.random.RandomState or None, optional
            Generator for local neighbor sampling. Default: None.

        Returns
        -------
        torch_geometric.data.Data
            Prepared tensors with one-hot or multi-hot labels when available.
        """
        
        x = data.x.float()
        row_sum = x.sum(dim=1, keepdim=True)
        x = x * torch.where(row_sum == 0, 0, row_sum.reciprocal())
        y = data.y
        if y is not None:
            if y.ndim == 1:
                y = F.one_hot(y.clamp_min(0).long(), self.num_classes) * (y >= 0).unsqueeze(1)
            y = y.long()

        fields = ('local_idx', 'diffusion_idx', 'diffusion_weight')
        tables = tuple(getattr(data, field, None) for field in fields)
        if all(table is None for table in tables):
            if rng is None:
                rng = np.random.RandomState(self.target_sample_seed)
            tables = _neighbor_tables(
                data.edge_index,
                getattr(data, 'edge_weight', None),
                data.num_nodes,
                rng,
                self.max_degree,
                self.ppr_alpha,
                self.diff_k,
            )
        
        local, diffusion, weights = tables
        return Data(
            x=x,
            y=y,
            local_idx=local.long(),
            local_weight=torch.ones_like(local, dtype=x.dtype),
            diffusion_idx=diffusion.long(),
            diffusion_weight=weights.float(),
        ).to(self.device)

    @staticmethod
    def score_from_gradients(source_gradients, target_gradients, checkpoint_weights):
        """
        Match projected gradients as in the author matching stage.

        Parameters
        ----------
        source_gradients : sequence of torch.Tensor
            One projected source matrix per checkpoint, in graph node order.
        target_gradients : sequence of torch.Tensor
            One target matrix per checkpoint, grouped by class and then shot.
        checkpoint_weights : sequence of float
            Relative contribution of each checkpoint.

        Returns
        -------
        torch.Tensor
            Matrix of source-to-target dot products averaged over checkpoints.
        """
        
        scores = 0
        total = sum(checkpoint_weights)
        for source, target, weight in zip(source_gradients, target_gradients, checkpoint_weights):
            scores = scores + (weight / total) * (source.float() @ target.float().t())
        return scores

    def _source_split(self, data, order, scores, score_nodes):
        """Select class-balanced source nodes and retain the author SSL pool."""
        if scores is None:
            return order[: int(len(order) * self.source_ratio)], order[: int(len(order) * 0.7)]
        scores = torch.as_tensor(scores, device='cpu')
        
        if score_nodes is None:
            score_nodes = torch.arange(len(order))
        else:
            score_nodes = torch.as_tensor(score_nodes, device='cpu')
            
        classes = data.y.argmax(dim=1).cpu()
        quotas = (
            (torch.bincount(classes, minlength=self.num_classes) * self.source_ratio)
            .long()
            .tolist()
        )
        classes = classes.tolist()
        rating = scores.reshape(len(order), self.num_classes, -1).sum(dim=2).max(dim=1).values
        ranked_nodes = score_nodes[np.argsort(-rating.numpy(), kind='stable')].tolist()
        selected = []
        for node in ranked_nodes:
            label = classes[node]
            if quotas[label] > 0:
                selected.append(node)
                quotas[label] -= 1
        return order.new_tensor(list(set(selected))), order

    def _target_split(self, raw, target, order, rng):
        """Use an explicit few-shot split or construct the author split."""
        train = getattr(raw, 'train_mask', None)
        test = getattr(raw, 'test_mask', None)
        if train is None:
            selected = []
            if target.y is not None:
                classes = target.y.argmax(dim=1).cpu().numpy()
                labeled = target.y.any(dim=1).cpu().numpy()
                for cls in range(self.num_classes):
                    nodes = np.flatnonzero((classes == cls) & labeled)
                    
                    selected.extend(rng.choice(nodes, self.target_shots, replace=False))
                rng.shuffle(selected)
            train = order.new_tensor(selected)
        else:
           
            train = train.nonzero(as_tuple=True)[0].to(self.device)

        if test is None:
            remaining = list(set(order.tolist()) - set(train.tolist()))
            rng.shuffle(remaining)
            test = order.new_tensor(remaining)
        else:
            
            test = test.nonzero(as_tuple=True)[0].to(self.device)
        
        return train, test

    def forward_model(
        self,
        source_data,
        target_data,
        source_nodes,
        source_ssl_nodes,
        target_nodes,
        target_train,
        rng,
        coefficient,
        weights=None,
    ):
        """
        Compute one author training step.

        Parameters
        ----------
        source_data, target_data : torch_geometric.data.Data
            Prepared graphs.
        source_nodes, source_ssl_nodes : torch.Tensor
            Source classification and contrastive node batches.
        target_nodes, target_train : torch.Tensor
            Target context batch and labeled few-shot node IDs.
        rng : numpy.random.RandomState
            Generator for feature corruption.
        coefficient : float
            Gradient reversal multiplier.
        weights : torch.Tensor or None, optional
            Source classification weights. Default: None.

        Returns
        -------
        torch.Tensor
            Total loss including enabled contrastive and entropy terms.
        """
        _, _, loss = self.model(source_data, source_nodes, weights)
        target_embeddings = self.model.encode(target_data, target_nodes)
        if target_train.numel() and not self.warmup:
            loss = loss + self.model(target_data, target_train)[2]
        if self.cal_ssl:
            source_perm = rng.permutation(source_data.num_nodes)
            target_perm = rng.permutation(target_data.num_nodes)
            contrast = self.model.contrastive_loss(source_data, source_ssl_nodes, source_perm)
            if self.warmup:
                return loss + self.ssl_param * contrast
            contrast += self.model.contrastive_loss(
                target_data,
                torch.cat((target_nodes, target_train)),
                target_perm,
            )
            loss = (
                loss
                + self.ssl_param * contrast
                + self.mme_param * self.model.entropy_loss(target_embeddings, coefficient)
            )
        return loss

    @torch.no_grad()
    def _outputs(self, model, data, nodes, embeddings=False):
        """Evaluate in the release's evenly divided batches with sampling enabled."""
        model.eval()
        gathered = []
        for batch in nodes.tensor_split(nodes.numel() // 256 + 1):
            encoded = model.encode(data, batch)
            gathered.append(encoded if embeddings else model.cly_model(encoded))
        return torch.cat(gathered)

    @staticmethod
    def _metrics(labels, logits):
        """Preserve label-cardinality top-k and multilabel micro/macro F1."""
        prediction = np.zeros(labels.shape, dtype=np.int64)
        classes = np.argsort(logits.cpu().numpy(), axis=1)
        for i, k in enumerate(labels.sum(dim=1).tolist()):
            prediction[i, classes[i, -k:]] = 1
        prediction = torch.from_numpy(prediction)
        accuracy = float(
            np.mean(prediction.numpy().argmax(axis=1) == labels.cpu().numpy().argmax(axis=1))
        )
        return {
            'accuracy': accuracy,
            'micro_f1': float(eval_micro_f1(labels, prediction)),
            'macro_f1': float(eval_macro_f1(labels, prediction)),
        }

    def fit(self, source_data, target_data, influence_scores=None, score_nodes=None):
        """
        Fit GraphInflu using source labels and the target few-shot split.

        Parameters
        ----------
        source_data : torch_geometric.data.Data
            Fully labeled source graph.
        target_data : torch_geometric.data.Data
            Target graph with class indices or multi-hot labels and optional masks.
        influence_scores : torch.Tensor or None, optional
            Released score matrix or scores from projected gradients.
            Without scores the source pool is selected randomly. Default: None.
        score_nodes : sequence of int or None, optional
            Source graph node ID for each score row. Default: None (graph order).

        Returns
        -------
        GraphInflu
            Fitted model. best_metrics_ uses the released target accuracy rule.

        Notes
        -----
        Held-out target nodes supply unlabeled context for contrastive learning
        and minimax entropy. Their labels enter only checkpoint evaluation.
        """
        source_rng = np.random.RandomState(self.source_sample_seed)
        rng = np.random.RandomState(self.target_sample_seed)
        source = self.process_graph(source_data, source_rng)
        target = self.process_graph(target_data, rng)
        
        
        source_order = torch.as_tensor(
            np.random.RandomState(self.source_sample_seed).permutation(source.num_nodes),
            dtype=torch.long,
            device=self.device,
        )
        rng.seed(self.target_sample_seed)
        target_order = torch.as_tensor(
            rng.permutation(target.num_nodes), dtype=torch.long, device=self.device
        )
        source_ids, ssl_ids = self._source_split(
            source, source_order, influence_scores, score_nodes
        )
        self.target_train_nodes_, self.target_test_nodes_ = self._target_split(
            target_data, target, target_order, rng
        )
        self.source_nodes_ = source_ids
        
        target_test = self.target_test_nodes_
        target_train = self.target_train_nodes_
        labeled_test = target.y[target_test].any(dim=1) if target.y is not None else None
        half = self.batch_size // 2
        steps = int(max(source.num_nodes, target_test.numel()) / (self.batch_size / 2))
        
        torch.manual_seed(self.seed)
        self.model = self.init_model()
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.best_model_, self.best_metrics_, self.history_ = None, None, []
        self._source_data, self._target_data = source_data, target_data
        self._prepared_source, self._prepared_target = source, target
        started = perf_counter()
        for epoch in range(1, self.epoch + 1):
            source_batches = _batches(source_ids, half, rng)
            ssl_batches = _batches(ssl_ids, half, rng)
            target_batches = _batches(target_test, half, rng)
            coefficient = min(2 / (1 + exp(-10 * epoch / self.epoch)) - 1, 0.1)
            weighting = None
            if self.soft:
                embeddings = self._outputs(self.model, target, target_order, embeddings=True)
                # The release uses positions in its shuffled target embedding table.
                weighting = _SoftLogic(self.model, source, target, embeddings, self.k)
            if weighting is None:
                self.model.train()
            total_loss = 0.0
            for _ in range(steps):
                nodes, ssl_nodes, context = (
                    next(source_batches),
                    next(ssl_batches),
                    next(target_batches),
                )
                weights = (
                    weighting.weights(self.model, nodes, rng) if weighting is not None else None
                )
                loss = self.forward_model(
                    source,
                    target,
                    nodes,
                    ssl_nodes,
                    context,
                    target_train,
                    rng,
                    coefficient,
                    weights,
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            source_metrics = self._metrics(
                source.y[source_ids], self._outputs(self.model, source, source_ids)
            )
            record = {'epoch': epoch, 'loss': total_loss / steps, 'source': source_metrics}
            target_logits = self._outputs(self.model, target, target_test)
            if labeled_test is not None and labeled_test.any():
                target_metrics = self._metrics(
                    target.y[target_test][labeled_test], target_logits[labeled_test]
                )
                record['target'] = target_metrics
                previous = 0 if self.best_metrics_ is None else self.best_metrics_['accuracy']
                if target_metrics['accuracy'] > previous:
                    self.best_metrics_ = dict(target_metrics, epoch=epoch)
                    self.best_model_ = deepcopy(self.model)
            self.history_.append(record)
            logger(
                epoch=epoch,
                loss=record['loss'],
                source_train_acc=source_metrics['accuracy'],
                time=perf_counter() - started,
                verbose=self.verbose,
                train=True,
            )
        return self

    def predict(self, data, nodes=None, best=True):
        """
        Predict raw logits for the supplied graph.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Input graph.
        nodes : torch.Tensor or None, optional
            Ordered node IDs to score. Default: None (all graph nodes).
        best : bool, optional
            Use the author-selected checkpoint when available. Default: True.

        Returns
        -------
        tuple
            Raw logits and original labels for the requested nodes.
        """
        
        if data is self._source_data:
            graph = self._prepared_source
        elif data is self._target_data:
            graph = self._prepared_target
        else:
            graph = self.process_graph(data)
        nodes = (
            torch.arange(graph.num_nodes, device=self.device)
            if nodes is None
            else nodes.to(self.device)
        )
        labels = data.y.to(self.device)[nodes] if data.y is not None else None
        model = self.best_model_ if best and self.best_model_ is not None else self.model
        return self._outputs(model, graph, nodes), labels


# Graph preparation and soft logic reweighting from GraphInflu (79cb936).
def _neighbor_tables(edge_index, edge_weight, num_nodes, rng, max_degree, ppr_alpha, diff_k):
    """Build fixed-width local neighbors and a truncated exact PPR view."""
    rows, cols = edge_index.detach().cpu().numpy()
    pairs = np.stack((rows, cols))
    _, unique = np.unique(pairs, axis=1, return_index=True)
    weights = np.ones(rows.size) if edge_weight is None else edge_weight.detach().cpu().numpy()
    adj = scipy.sparse.csr_matrix(
        (weights[unique], (rows[unique], cols[unique])), shape=(num_nodes, num_nodes)
    )
    adj = adj.maximum(adj.T)
    adj.eliminate_zeros()
    adj.sort_indices()

    local = np.empty((num_nodes, max_degree), dtype=np.int64)
    for node in range(num_nodes):
        neighbors = adj.indices[adj.indptr[node] : adj.indptr[node + 1]]
        local[node] = (
            rng.choice(neighbors, max_degree, replace=len(neighbors) < max_degree)
            if neighbors.size
            else node
        )

    dense = adj.toarray() + np.eye(num_nodes)
    scale = dense.sum(axis=1) ** -0.5
    normalized = scale[:, None] * dense * scale[None, :]
    ppr = ppr_alpha * scipy.linalg.inv(np.eye(num_nodes) - (1 - ppr_alpha) * normalized)
    # The author sorts columns of the transposed matrix, keeping the top entries.
    indices = ppr.T.argsort(axis=0)[-min(diff_k, num_nodes) :]
    values = np.take_along_axis(ppr.T, indices, axis=0)
    total = values.sum(axis=0)
    values /= np.where(total > 0, total, 1)
    return torch.from_numpy(local), torch.from_numpy(indices.T), torch.from_numpy(values.T).float()


def _fused_cost(source, target, cross):
    """Run the author's GW outer loop and IPOT transport updates."""

    def prune(cost):
        lowest = cost.amin(dim=(-2, -1), keepdim=True)
        highest = cost.amax(dim=(-2, -1), keepdim=True)
        return (cost - (lowest + 0.1 * (highest - lowest))).relu()

    source, target = prune(source), prune(target)
    batches, n, m = cross.shape
    q = cross.new_full((batches, n, 1), 1 / n)
    p = cross.new_full((batches, m, 1), 1 / m)
    base = (source.square() @ q) @ p.transpose(1, 2) + q @ (
        p.transpose(1, 2) @ target.square().transpose(1, 2)
    )
    transport = q @ p.transpose(1, 2)
    for _ in range(5):
        cost = base - 2 * ((source @ transport) @ target.transpose(1, 2))
        kernel = (-cost / 0.5).exp()
        transport = torch.ones_like(cross)
        sigma = p
        for _ in range(20):
            product = kernel * transport
            delta = 1 / (n * (product @ sigma))
            sigma = 1 / (m * (product.transpose(1, 2) @ delta))
            transport = delta * product * sigma.transpose(1, 2)
    cost = base - 2 * ((source @ transport) @ target.transpose(1, 2))
    return torch.einsum('bij,bij->b', cost, transport), torch.einsum('bij,bij->b', cross, transport)


def _perturbed_rows(local, node, rng):
    """Perturb a sampled two-hop graph and rebuild its local neighbor rows."""
    one_hop = set(local[node].tolist()) - {node}
    two_hop = set()
    for neighbor in one_hop:
        two_hop.update(set(local[neighbor].tolist()) - {neighbor, node} - one_hop)
    nodes = list(one_hop | two_hop | {node})
    mapping = {original: i for i, original in enumerate(nodes)}
    n = len(nodes)
    adj = torch.zeros((n, n), device=local.device)
    for i, original in enumerate(nodes):
        indices = [mapping[j] for j in local[original].tolist() if j in mapping]
        adj[i, indices] = 1
        adj[indices, i] = 1

    def normalized(matrix):
        matrix = matrix + torch.eye(n, device=local.device)
        diagonal = torch.diag(matrix.sum(dim=1).pow(-0.5))
        return diagonal @ matrix @ diagonal

    row, col = torch.tril_indices(n, n, offset=-1, device=local.device)
    change = torch.empty(row.numel(), device=local.device).uniform_(0, 0.001).requires_grad_()

    def modify(values):
        mask = torch.zeros_like(adj)
        mask[row, col] = values
        mask = mask + mask.t()
        return mask * (1 - adj) + (1 - mask) * adj

    eig = torch.linalg.eigvals(normalized(adj))
    perturbed = torch.linalg.eigvals(normalized(modify(change)) + 1e-5)
    loss = torch.linalg.vector_norm(eig - perturbed) / torch.linalg.vector_norm(eig)
    gradient = torch.autograd.grad(loss, change)[0]
    probabilities = (change.detach() + 10 * gradient).clamp(0, 1).cpu().numpy()
    flips = torch.as_tensor(rng.binomial(1, probabilities), device=local.device, dtype=adj.dtype)
    updated = modify(flips).cpu().numpy()
    width = local.size(1)
    rows = []
    for i in range(n):
        neighbors = np.flatnonzero(updated[i])
        rows.append(
            rng.choice(neighbors, width, replace=len(neighbors) < width)
            if neighbors.size
            else np.full(width, i)
        )
    originals = local.new_tensor(nodes)
    return originals, originals[local.new_tensor(np.stack(rows))]


class _SoftLogic:
    """Cache target embeddings per epoch and reweight sampled source nodes."""

    def __init__(self, model, source, target, target_embeddings, k):
        self.source = source
        self.target = target
        self.target_embeddings = target_embeddings
        self.k = k
        self.tree = KDTree(target_embeddings.cpu().numpy())
        self.source_cache = source.x.new_zeros((source.num_nodes, target_embeddings.size(1)))
        with torch.no_grad():
            self.probabilities = model.cly_model(target_embeddings).softmax(dim=1)
            self.uncertainty = -(self.probabilities * (self.probabilities + 1e-10).log()).sum(dim=1)

    def weights(self, model, nodes, rng):
        """Return bounded source loss weights from distance, stability and entropy."""
        model.eval()
        with torch.no_grad():
            features = model.encode(self.source, nodes)
            self.source_cache[nodes] = features
            _, nearest = self.tree.query(features.cpu().numpy(), k=self.k)
            nearest = nodes.new_tensor(nearest)

            src_neighbors = torch.cat((nodes[:, None], self.source.local_idx[nodes]), dim=1)
            tgt_neighbors = torch.cat((nearest[..., None], self.target.local_idx[nearest]), dim=-1)
            src = self.source_cache[src_neighbors].unsqueeze(1).expand(-1, self.k, -1, -1)
            tgt = self.target_embeddings[tgt_neighbors]
            src = F.normalize(src.flatten(0, 1), dim=-1)
            tgt = F.normalize(tgt.flatten(0, 1), dim=-1)
            graph_cost, feature_cost = _fused_cost(
                1 - torch.bmm(src, src.transpose(1, 2)),
                1 - torch.bmm(tgt, tgt.transpose(1, 2)),
                1 - torch.bmm(src, tgt.transpose(1, 2)),
            )
            distance = graph_cost.view(-1, self.k).mean(1) + feature_cost.view(-1, self.k).mean(1)
            unique = list(set(nearest.flatten().tolist()))

        # The release starts over from the original table for each neighbor.
        # It scores only the final perturbation, while consuming every draw.
        for node in unique:
            rows, updated = _perturbed_rows(self.target.local_idx, node, rng)
        modified = self.target.local_idx.clone()
        modified[rows] = updated
        unique_tensor = nodes.new_tensor(unique)
        with torch.no_grad():
            changed = model.encode(self.target, unique_tensor, local_idx=modified)
            log_prob = model.cly_model(changed).log_softmax(dim=1)
            divergence = F.kl_div(
                log_prob, self.probabilities[unique_tensor], reduction='none'
            ).sum(1)
            positions = nodes.new_empty(self.target.num_nodes)
            positions[unique_tensor] = torch.arange(len(unique), device=nodes.device)
            stability = divergence[positions[nearest]].mean(dim=1)
            uncertainty = self.uncertainty[nearest].mean(dim=1)
            first = (distance - 0.4).sigmoid()
            second = (0.6 - stability.sigmoid()).sigmoid()
            third = (0.6 - uncertainty.sigmoid()).sigmoid()
            result = 0.5 * (1 + (first + (second + third).clamp(max=1) - 2 + 1).clamp(min=0))
        model.train()
        return result
