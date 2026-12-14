from copy import deepcopy
from math import log2, nan
from time import perf_counter

import torch
import torch.nn.functional as F
from torch import nn
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data

from .base import BaseGDA
from ..nn.graphrta_base import GraphRTABase
from ..utils import logger
from ..utils.perturb import get_modified_adj, project


def _entropy(logits):
    return -(logits.softmax(dim=1) * logits.log_softmax(dim=1)).sum(dim=1)


def _soft_cross_entropy(logits, labels):
    return (-labels * (logits.softmax(dim=1) + 1e-12).log()).sum() / logits.size(0)


class GraphRTA(BaseGDA):
    """
    Towards Unsupervised Open-Set Graph Domain Adaptation via Dual Reprogramming (NeurIPS 2025).

    Parameters
    ----------
    in_dim : int
        Shared source and target feature width. Default: required.
    hid_dim : int
        Width of each GCN encoder layer. Default: required.
    num_classes : int
        Number K of known classes. Index K represents the unknown class.
        Default: required.
    num_layers : int, optional
        Number of GCN encoder layers before the classifier. Default: 2.
    dropout : float, optional
        Dropout after each encoder layer. Default: 0.5.
    lr : float, optional
        Adam learning rate for network weights and masks. Default: 0.001.
    weight_decay : float, optional
        Adam weight decay for network weights and masks. Default: 0.01.
    epoch : int, optional
        Epochs per model or graph reprogramming phase. The initial source
        training uses three times this count. Default: 100.
    device : str or torch.device, optional
        Training and inference device. Default: 'cuda:0'.
    s : float, optional
        L1 subgradient scale for trainable weight masks. Default: 0.0001.
    pruning_percent_wei : float, optional
        Fraction of nonzero mask-gradient magnitudes below the global pruning
        threshold. Default: 0.2.
    adv_dim : int, optional
        Hidden width of the domain discriminator. Default: 40.
    loop_adj : int, optional
        Adjacency updates per graph reprogramming epoch. Default: 1.
    loop_feat : int, optional
        Feature updates per graph reprogramming epoch. Default: 1.
    make_undirected : bool, optional
        Mirror each candidate edge update. Default: True.
    ratio : float, optional
        Structure budget as a fraction of half the target edge count. Default: 0.2.
    train_rate : float, optional
        Fraction of known source nodes used for supervised updates. Default: 0.7.
    valid_rate : float, optional
        Fraction used as the second split's test size in the author script.
        The rest of its holdout is used for validation. Default: 0.1.
    seed : int, optional
        Seed of the second source split. The first split and Torch initialization
        use their current random states. Default: 42.
    verbose : int, optional
        PyGDA logging level. Default: 2.

    Notes
    -----
    The released CLI uses width 128 and three known classes by default.
    Both graphs are processed in full with unit initial edge weights.
    The known source labels are 0 through K - 1. Higher source labels
    are excluded from supervision, and higher target labels are folded
    into class K for reporting.
    """

    def __init__(
        self,
        in_dim,
        hid_dim,
        num_classes,
        num_layers=2,
        dropout=0.5,
        lr=0.001,
        weight_decay=0.01,
        epoch=100,
        device='cuda:0',
        s=0.0001,
        pruning_percent_wei=0.2,
        adv_dim=40,
        loop_adj=1,
        loop_feat=1,
        make_undirected=True,
        ratio=0.2,
        train_rate=0.7,
        valid_rate=0.1,
        seed=42,
        verbose=2,
    ):
        super().__init__(
            in_dim=in_dim,
            hid_dim=hid_dim,
            num_classes=num_classes,
            num_layers=num_layers,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            epoch=epoch,
            device=device,
            verbose=verbose,
        )
        
        self.s = s
        self.pruning_percent_wei = pruning_percent_wei
        self.adv_dim = adv_dim
        self.loop_adj, self.loop_feat = loop_adj, loop_feat
        self.make_undirected, self.ratio = make_undirected, ratio
        self.train_rate, self.valid_rate, self.seed = train_rate, valid_rate, seed
        self._fitted_target = None

    def init_model(self):
        """
        Initialize the masked GCN and both adaptation heads.

        Returns
        -------
        GraphRTABase
            Network on the configured device with initially dense masks.
        """
        return GraphRTABase(
            self.in_dim,
            self.hid_dim,
            self.num_classes,
            self.num_layers,
            self.dropout,
            self.adv_dim,
        ).to(self.device)

    def process_graph(self, data):
        """
        Prepare feature and edge tensors for full-graph training.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph with floating node features and COO edges.

        Returns
        -------
        torch_geometric.data.Data
            Graph tensors on the model device, with labels handled separately.
        """
        
        return Data(x=data.x, edge_index=data.edge_index).to(self.device)

    def _source_split(self, labels):
        """Split known source nodes in the class order used by the released script."""
        by_class = [(labels == c).nonzero(as_tuple=True)[0] for c in range(self.num_classes)]
        
        selected = torch.cat(by_class).tolist()
        train, remaining = train_test_split(selected, test_size=1 - self.train_rate)
        valid, test = train_test_split(
            remaining,
            test_size=self.valid_rate / (1 - self.train_rate),
            random_state=self.seed,
        )
        return tuple(labels.new_tensor(nodes) for nodes in (train, valid, test))

    def forward_model(self, source_data, target_data, source_nodes, alpha, phase='model'):
        """
        Compute a network update with open-set alignment.

        Parameters
        ----------
        source_data : torch_geometric.data.Data
            Full source graph with class labels.
        target_data : torch_geometric.data.Data
            Current target features and weighted graph structure.
        source_nodes : torch.Tensor
            Known source node IDs used for supervised updates.
        alpha : float
            Gradient reversal coefficient.
        phase : str, optional
            Reprogramming phase ('model' or 'graph'). Default: 'model'.

        Returns
        -------
        tuple of torch.Tensor
            Total loss, raw known-class source logits, and raw open-set target logits.

        Notes
        -----
        Target domain alignment uses the entropy mixture posterior. The
        unknown-class head is trained with masked source logits and confident
        target pseudo-labels.
        """
        
        model = self.model
        source_embedding = model.feat_bottleneck(source_data.x, source_data.edge_index)
        source_logits = model.feat_classifier(source_embedding, source_data.edge_index)
        source_open = torch.cat((source_logits, model.dummy_cls(source_embedding)), dim=1)[
            source_nodes
        ]
        source_labels = source_data.y[source_nodes]
        source_mask = torch.ones_like(source_open)
        source_mask.scatter_(1, source_labels[:, None], 0)
        source_loss = F.cross_entropy(source_logits[source_nodes], source_labels)
        source_loss += 0.01 * F.cross_entropy(
            source_open * source_mask,
            torch.full_like(source_labels, self.num_classes),
        )

        x, edges, weights = target_data.x, target_data.edge_index, target_data.edge_weight
        target_embedding = model.feat_bottleneck(x, edges, weights)
        target_known = model.feat_classifier(target_embedding, edges, weights)
        unknown = self._mixture.posterior(_entropy(target_known.detach()))
        source_domain = model.domain_classifier(source_embedding[source_nodes], alpha)
        target_domain = model.domain_classifier(target_embedding, alpha)
        domain_loss = _soft_cross_entropy(
            source_domain,
            F.one_hot(torch.zeros_like(source_labels), num_classes=3),
        ) + _soft_cross_entropy(
            target_domain,
            torch.stack((torch.zeros_like(unknown), 1 - unknown, unknown), dim=1),
        )

        target_logits = torch.cat((target_known, model.dummy_cls(target_embedding)), dim=1)
        confidence, pseudo_labels = target_logits.detach().softmax(dim=1).max(dim=1)
        confident = confidence >= 0.9
        pseudo_loss = 0.0
        if confident.any():
            pseudo_loss = _soft_cross_entropy(
                target_logits[confident],
                F.one_hot(pseudo_labels[confident], self.num_classes + 1),
            )
        if phase == 'graph':
            loss = source_loss + domain_loss + 0.01 * pseudo_loss
        else:
            loss = source_loss + 0.01 * pseudo_loss + domain_loss
        return loss, source_logits, target_logits

    @torch.no_grad()
    def _fit_mixture(self, graph):
        """Refresh the mixture on normalized entropy from the known-class head."""
        self.model.eval()
        known = self._known_logits(graph)
        values = _entropy(known) / (log2(self.num_classes) + 1e-6)
        values[values >= 1] = 1 - 1e-4
        values[values <= 0] = 1e-4
        self._mixture.fit(values)

    def _known_logits(self, graph):
        """Return pre-softmax known-class logits on a prepared graph."""
        embedding = self.model.feat_bottleneck(graph.x, graph.edge_index, graph.edge_weight)
        return self.model.feat_classifier(embedding, graph.edge_index, graph.edge_weight)

    @torch.no_grad()
    def _record_epoch(self, phase, round_number, epoch, loss, source, splits, started):
        """Record the three source accuracies from a single evaluation pass."""
        self.model.eval()
        correct = self._known_logits(source).argmax(dim=1).eq(source.y)
        train, valid, test = (correct[ids].sum().item() / ids.numel() for ids in splits)
        record = dict(
            phase=phase,
            round=round_number,
            epoch=epoch,
            loss=loss.item(),
            source_train_accuracy=train,
            source_valid_accuracy=valid,
            source_test_accuracy=test,
        )
        self.history_.append(record)
        logger(
            epoch=epoch,
            loss=record['loss'],
            source_train_acc=train,
            source_val_acc=valid,
            time=perf_counter() - started,
            verbose=self.verbose,
            train=True,
        )
        return record

    def _pretrain(self, source, splits, graph, optimizer, started):
        """Fit the known-class source head and initialize the entropy mixture."""
        ids = splits[0]
        labels = 0.9 * F.one_hot(source.y[ids], self.num_classes) + 0.1 / self.num_classes
        for epoch in range(1, 3 * self.epoch + 1):
            self.model.train()
            optimizer.zero_grad()
            loss = _soft_cross_entropy(self._known_logits(source)[ids], labels)
            loss.backward()
            optimizer.step()
            self._record_epoch('pretrain', 0, epoch, loss, source, splits, started)
        self._fit_mixture(graph)

    def _reprogram_model(self, source, splits, graph, optimizer, round_number, started):
        """Choose masks by source validation, then rewind model parameters."""
        rewind_state = deepcopy(self.model.state_dict())
        best_accuracy = -1.0
        for epoch in range(1, self.epoch + 1):
            self.model.train()
            optimizer.zero_grad()
            alpha = min(epoch / self.epoch, 0.01)
            loss, _, _ = self.forward_model(source, graph, splits[0], alpha)
            loss.backward()
            self.model._add_mask_subgradient(self.s)
            optimizer.step()

            record = self._record_epoch('model', round_number, epoch, loss, source, splits, started)
            if record['source_valid_accuracy'] > best_accuracy:
                best_accuracy = record['source_valid_accuracy']
                masks = self.model._pruning_masks(self.pruning_percent_wei)
            if epoch % 20 == 0:
                self._fit_mixture(graph)
        self.model.load_state_dict(rewind_state)
        self.model._apply_masks(masks)

    def _graph_loss(self, x, graph, alpha):
        """Minimize open-set entropy and the signed domain reprogramming objective."""
        self.model.eval()
        edges, weights = graph.edge_index, graph.edge_weight
        embedding = self.model.feat_bottleneck(x, edges, weights)
        known = self.model.feat_classifier(embedding, edges, weights)
        logits = torch.cat((known, self.model.dummy_cls(embedding)), dim=1)
        probabilities = (logits - 5).softmax(dim=1)
        entropy = -(probabilities * (probabilities + 1e-5).log()).sum(dim=1).mean()
        unknown = self._mixture.posterior(_entropy(known.detach()))
        domain = self.model.domain_classifier(embedding, alpha)
        domain_labels = torch.stack((torch.zeros_like(unknown), 1 - unknown, -unknown), dim=1)
        return entropy - _soft_cross_entropy(domain, domain_labels)

    def _update_target_graph(self, target, edge_delta, alpha):
        """Optimize feature offsets, then update and project the target edges."""
        graph, original = target.current, target.original
        for _ in range(self.loop_feat):
            target.feature_optimizer.zero_grad()
            loss = self._graph_loss(original.x + target.feature_delta, graph, alpha)
            loss.backward()
            target.feature_optimizer.step()
        features = (original.x + target.feature_delta).detach()

        if self.loop_adj and target.candidates.numel():
            edge_delta = edge_delta.detach()
            for _ in range(self.loop_adj):
                edge_delta.requires_grad_(True)
                graph.edge_index, graph.edge_weight = target.merge_edges(edge_delta)
                loss = self._graph_loss(features, graph, alpha)
                (gradient,) = torch.autograd.grad(loss, edge_delta)
                with torch.no_grad():
                    # Adam keeps the original parameter while projection returns a new tensor.
                    target.edge_optimizer.zero_grad()
                    target.edge_delta.grad = gradient
                    target.edge_optimizer.step()
                    target.edge_delta.clamp_min_(1e-7)
                    edge_delta = project(target.budget, edge_delta, 1e-7)
                    graph.edge_weight = graph.edge_weight.detach()
            graph.edge_index, graph.edge_weight = target.merge_edges(edge_delta)
        if self.loop_feat:
            graph.x = features
        return edge_delta

    def _reprogram_graph(self, source, splits, target, labels, optimizer, round_number, started):
        """Alternate masked network updates with target graph updates."""
        graph = target.current
        edge_delta = target.edge_delta
        highest_validation = 0.0
        best_metrics = None
        for epoch in range(1, self.epoch + 1):
            self.model.train()
            self.model.requires_grad_(True)
            self.model._freeze_masks()
            optimizer.zero_grad()
            alpha = min(epoch / self.epoch, 0.01)
            loss, _, _ = self.forward_model(source, graph, splits[0], alpha, phase='graph')
            loss.backward()
            optimizer.step()

            self.model.requires_grad_(False)
            edge_delta = self._update_target_graph(target, edge_delta, alpha)
            record = self._record_epoch('graph', round_number, epoch, loss, source, splits, started)
            if epoch % 20 == 0:
                self._fit_mixture(graph)
            if labels is not None and record['source_valid_accuracy'] > highest_validation:
                highest_validation = record['source_valid_accuracy']
                with torch.no_grad():
                    logits = self.model(
                        target.original.x, graph.edge_index, graph.edge_weight, open_set=True
                    )
                metrics = self._open_metrics(logits, labels)
                if metrics['h_score'] > (best_metrics['h_score'] if best_metrics else 0):
                    best_metrics = dict(metrics, epoch=epoch)
        self.model.requires_grad_(True)
        return best_metrics

    def fit(self, source_data, target_data):
        """
        Fit GraphRTA on labeled source nodes and an unlabeled target graph.

        Parameters
        ----------
        source_data : torch_geometric.data.Data
            Source graph with one nonnegative integer class label per node.
        target_data : torch_geometric.data.Data
            Target graph. Optional labels are used only for evaluation records.

        Returns
        -------
        GraphRTA
            Fitted model with the final reprogrammed graph in target_graph_.

        Notes
        -----
        The release trains on the source first, then runs two rounds of
        model pruning and graph reprogramming. Target metrics never select
        the weights returned by fit.
        """
        source = self.process_graph(source_data)
        labels = source_data.y
        
        source.y = labels.to(self.device)
        target = _TargetGraph(self.process_graph(target_data), self.ratio, self.make_undirected)
        labels = target_data.y
        splits = self._source_split(source.y)

        self._fitted_target = None
        self.model = self.init_model()
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.model._perturb_masks()
        self._mixture = _BetaMixture(self.device)
        self.history_, self.round_metrics_ = [], []
        started = perf_counter()
        self._pretrain(source, splits, target.current, optimizer, started)
        for round_number in (1, 2):
            self._reprogram_model(source, splits, target.current, optimizer, round_number, started)
            self.round_metrics_.append(
                self._reprogram_graph(
                    source, splits, target, labels, optimizer, round_number, started
                ),
            )
        self.target_graph_ = target.current
        self._target_input = target.original
        self._fitted_target = target_data
        return self

    @torch.no_grad()
    def predict(self, data, source=False):
        """
        Score the supplied graph with the fitted network.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph to score. Passing the instance used as target_data in fit
            uses its adapted edges and original features, as in author evaluation.
        source : bool, optional
            Return only known-class scores. Default: False.

        Returns
        -------
        tuple
            Raw node logits and labels, or None for the label entry when absent.
            In open-set mode column K and label K represent the unknown class.
        """
       
        self.model.eval()
        if source:
            logits = self._known_logits(self.process_graph(data))
        elif data is self._fitted_target:
            graph = self.target_graph_
            logits = self.model(
                self._target_input.x, graph.edge_index, graph.edge_weight, open_set=True
            )
        else:
            graph = self.process_graph(data)
            logits = self.model(graph.x, graph.edge_index, open_set=True)
        labels = data.y
        if labels is not None:
            labels = labels.to(self.device)
            if not source:
                labels = labels.clamp_max(self.num_classes)
        return logits, labels

    def _open_metrics(self, logits, labels):
        """Aggregate accuracy over known and unknown target nodes separately."""
        correct = logits.softmax(dim=1).argmax(dim=1).eq(labels)
        known = labels < self.num_classes
        known_count = known.sum().item()
        unknown_count = labels.numel() - known_count
        known_accuracy = correct[known].sum().item() / known_count if known_count else nan
        unknown_accuracy = correct[~known].sum().item() / unknown_count if unknown_count else nan
        h_score = nan
        if known_count and unknown_count:
            h_score = (
                2 / (1 / known_accuracy + 1 / unknown_accuracy)
                if known_accuracy and unknown_accuracy
                else 0.0
            )
        return dict(
            accuracy=correct.sum().item() / labels.numel(),
            known_accuracy=known_accuracy,
            unknown_accuracy=unknown_accuracy,
            h_score=h_score,
        )

    def evaluate(self, data):
        """
        Evaluate open-set node classification using the reference H-score.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Labeled target graph.

        Returns
        -------
        dict of str to float
            Overall, known-node and unknown-node accuracies as fractions,
            with the harmonic mean of the last two as H-score. A missing
            group yields NaN for its accuracy and for H-score.
        """
        logits, labels = self.predict(data)
        
        return self._open_metrics(logits, labels)


# Entropy mixture and graph state for GraphRTA (7130a3e).
class _BetaMixture:
    """Fit two beta components with the reference moment updates."""

    def __init__(self, device):
        self.alphas = torch.tensor([1, 2], dtype=torch.float64, device=device)
        self.betas = torch.tensor([2, 1], dtype=torch.float64, device=device)
        self.weights = torch.full((2,), 0.5, dtype=torch.float64, device=device)
        self._bounds = None

    def _weighted_density(self, entropy, component):
        entropy = entropy.clamp(1e-10, 1 - 1e-10)
        alpha = self.alphas[component]
        beta = self.betas[component]
        log_beta = alpha.lgamma() + beta.lgamma() - (alpha + beta).lgamma()
        log_density = (alpha - 1) * entropy.log() + (beta - 1) * (1 - entropy).log() - log_beta
        density = torch.where(log_density.isfinite(), log_density, -1e10).exp()
        return self.weights[component] * torch.where(density.isfinite(), density, 1e-12)

    def posterior(self, entropy):
        """Return the reference unknown posterior for raw predictive entropy."""
        known = self._weighted_density(entropy, 0)
        unknown = self._weighted_density(entropy, 1)
        return unknown / ((known + unknown).clamp_min(1e-10) + 1e-12)

    @staticmethod
    def _moments(values, weights):
        mass = weights.sum()
        if mass < 1e-10:
            return 1.0, 1.0
        mean = (weights * values).sum() / mass
        variance = (weights * (values - mean).square()).sum() / mass
        if variance <= 1e-10 or mean <= 1e-10 or mean >= 1 - 1e-10:
            return 1.0, 1.0
        alpha = mean * (mean * (1 - mean) / variance - 1)
        beta = alpha * (1 - mean) / mean
        return alpha.clamp_min(1e-6), beta.clamp_min(1e-6)

    @torch.no_grad()
    def fit(self, entropy):
        """Fit on the entropy range established by the first adaptation stage."""
        values = entropy.double()
        if not values.isfinite().all():
            raise ValueError('GraphRTA requires finite entropy to fit the beta mixture.')
        if self._bounds is None:
            self._bounds = values.min(), values.max()
        lower, upper = self._bounds
        if upper - lower < 1e-10:
            values = torch.zeros_like(values)
        else:
            values = (values - lower) / (upper - lower)
        values = values.clamp(1e-4, 1 - 1e-4)

        for _ in range(30):
            membership = torch.stack([self._weighted_density(values, i) for i in range(2)])
            membership = torch.where(membership.isfinite(), membership, 1e-12).clamp_min(1e-12)
            mass = membership.sum(dim=0)
            membership = membership / torch.where(mass < 1e-10, 1.0, mass)
            for i in range(2):
                self.alphas[i], self.betas[i] = self._moments(values, membership[i])
            self.weights = membership.sum(dim=1)
            self.weights.div_(self.weights.sum())


class _TargetGraph:
    """Track feature and adjacency perturbations for one fit call."""

    def __init__(self, data, ratio, make_undirected):
        self.original = data
        self.current = Data(
            x=data.x,
            edge_index=data.edge_index,
            edge_weight=data.x.new_ones(data.edge_index.size(1)),
        )
        edges = data.edge_index
        self.candidates = edges[:, edges[0] < edges[1]]
        self.budget = int(ratio * edges.size(1) // 2)
        self.make_undirected = make_undirected
        self.feature_delta = nn.Parameter(torch.full_like(data.x, 1e-7))
        self.edge_delta = nn.Parameter(data.x.new_full((self.candidates.size(1),), 1e-7))
        self.feature_optimizer = torch.optim.Adam([self.feature_delta], lr=1e-4, weight_decay=1e-4)
        self.edge_optimizer = torch.optim.Adam([self.edge_delta], lr=1e-4, weight_decay=1e-4)

    def merge_edges(self, weights):
        """Apply the current perturbation to the cumulative weighted adjacency."""
        graph = self.current
        return get_modified_adj(
            self.candidates,
            weights,
            graph.num_nodes,
            graph.x.device,
            graph.edge_index,
            graph.edge_weight,
            self.make_undirected,
        )
