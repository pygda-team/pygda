import time

import torch
import torch.nn.functional as F
from torch_geometric import seed_everything
from torch_geometric.data import Data
from torch_geometric.utils import remove_self_loops, subgraph, to_undirected

from .base import BaseGDA
from ..metrics import eval_macro_f1, eval_micro_f1
from ..nn.lgsa_base import (
    LGSABase,
    _augment_source,
    _classification_losses,
    _consistency_loss,
    _propagate_labels,
    _sample_source_nodes,
    _structural_descriptor,
)
from ..utils import logger


# Table 12 in the release. Explicit mu and eta override each weight independently.
_TASK_WEIGHTS = {
    'U->B': (0.5, 0.5), 'U->E': (0.5, 0.1),
    'B->U': (0.5, 0.5), 'B->E': (0.5, 0.5),
    'E->U': (0.5, 0.1), 'E->B': (0.5, 0.5),
    'A->C': (0.1, 0.1), 'A->D': (0.1, 0.1),
    'C->A': (0.1, 0.5), 'C->D': (0.1, 0.1),
    'D->A': (0.1, 0.1), 'D->C': (0.1, 0.1),
    'B1->B2': (0.05, 0.1), 'B2->B1': (0.05, 0.1),
    'A3->A4': (0.5, 0.1), 'A4->A3': (0.1, 0.5),
}


def _task_weights(task):
    """Resolve the short and full graph names accepted by the LGSA scripts."""
    if task is None:
        return 0.1, 0.1
    codes = {
        'ACMv9': 'A', 'Citationv1': 'C', 'DBLPv7': 'D',
        'USA': 'U', 'Brazil': 'B', 'Europe': 'E',
        'Blog1': 'B1', 'Blog2': 'B2', 'ACM3': 'A3', 'ACM4': 'A4',
    }
    key = '->'.join(codes.get(name, name) for name in task.split('->'))
    return _TASK_WEIGHTS[key]


class LGSA(BaseGDA):
    """
    From Small to Large: Cross-Scale Graph Domain Adaptation via
    Local-Global Structural Alignment (NeurIPS 2026).

    Parameters
    ----------
    in_dim : int
        Node feature dimension shared by the two graphs.
    hid_dim : int
        Hidden dimension of both branches.
    num_classes : int
        Number of classes before sampling, including any missing from the sample.
    num_layers : int, optional
        Number of layers in each encoder. Default: ``2``.
    projection_dim : int, optional
        Width of the two target projections. Default: ``16``.
    dropout : float, optional
        Dropout probability between encoder layers. Default: ``0.5``.
    ratio : float, optional
        Fraction of source nodes to retain. Use 1 for an already sampled
        source graph. Default: ``0.05``.
    alpha : float, optional
        Fraction of the node budget assigned to breadth-first sampling.
        Default: ``0.5``.
    num_bfs_clusters : int or None, optional
        Number of BFS seeds. Default: ``None``, the ceiling of the square
        root of the BFS budget, with a minimum of one.
    min_nodes : int, optional
        Minimum source sample size, capped by graph size. Default: ``2``.
    num_augmented_neighbours : int, optional
        Target neighbours recruited per sampled source node. Default: ``5``.
    propagation_steps : int, optional
        Diffusion steps for the source label signal. Default: ``3``.
    teleport : float, optional
        Weight of the initial labels in each diffusion step. Default: ``0.5``.
    pseudo_threshold : float, optional
        Minimum fused probability for a target pseudo-label. Default: ``0.99``.
    pseudo_warmup_epochs : int, optional
        First epoch after which to refresh pseudo-labels. Default: ``100``.
    contrastive_temperature : float, optional
        Temperature of target InfoNCE. Default: ``0.5``.
    consistency_max_nodes : int, optional
        Target nodes per contrastive update, or zero for all. Default: ``4096``.
    task : str or None, optional
        Transfer name such as ``'C->D'`` or ``'Citationv1->DBLPv7'`` for task weights.
        Default: ``None``, which uses 0.1 for both weights.
    mu : float or None, optional
        Global loss weight. The local weight is one minus this value.
        Default: ``None``, which uses the task setting.
    eta : float or None, optional
        Target consistency weight. Default: ``None``, which uses the task setting.
    use_cross_domain_augmentation : bool, optional
        Enable target recruitment and label diffusion. Default: ``True``.
    use_global_branch : bool, optional
        Enable the global encoder and fusion classifier. Default: ``True``.
    use_adaptive_fusion : bool, optional
        Enable the entropy gate and consistency loss. Default: ``True``.
    grad_clip : float, optional
        Maximum gradient norm, or zero to disable clipping. Default: ``1.0``.
    weight_decay : float, optional
        Adam weight decay. Default: ``0.0005``.
    lr : float, optional
        Adam learning rate. Default: ``0.0005``.
    epoch : int, optional
        Number of full-graph updates. Default: ``200``.
    seed : int, optional
        Seed for source sampling and model training. Default: ``42``.
    device : str, optional
        Training device. Default: ``'auto'``, which uses CUDA when available.
    verbose : int, optional
        Logging level from 0 (silent) to 2 (loss, accuracy and time).
        Default: ``2``.
    log_every : int, optional
        Interval between training logs. Default: ``50``.
    """

    def __init__(
        self,
        in_dim,
        hid_dim,
        num_classes,
        num_layers=2,
        projection_dim=16,
        dropout=0.5,
        ratio=0.05,
        alpha=0.5,
        num_bfs_clusters=None,
        min_nodes=2,
        num_augmented_neighbours=5,
        propagation_steps=3,
        teleport=0.5,
        pseudo_threshold=0.99,
        pseudo_warmup_epochs=100,
        contrastive_temperature=0.5,
        consistency_max_nodes=4096,
        task=None,
        mu=None,
        eta=None,
        use_cross_domain_augmentation=True,
        use_global_branch=True,
        use_adaptive_fusion=True,
        grad_clip=1.0,
        weight_decay=5e-4,
        lr=5e-4,
        epoch=200,
        seed=42,
        device='auto',
        verbose=2,
        log_every=50,
    ):
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        super().__init__(
            in_dim=in_dim, hid_dim=hid_dim, num_classes=num_classes,
            num_layers=num_layers, dropout=dropout, weight_decay=weight_decay,
            lr=lr, epoch=epoch, device=device, verbose=verbose,
        )
        self.projection_dim = projection_dim
        self.ratio = ratio
        self.alpha = alpha
        self.num_bfs_clusters = num_bfs_clusters
        self.min_nodes = min_nodes
        self.num_augmented_neighbours = num_augmented_neighbours
        self.propagation_steps = propagation_steps
        self.teleport = teleport
        self.pseudo_threshold = pseudo_threshold
        self.pseudo_warmup_epochs = pseudo_warmup_epochs
        self.contrastive_temperature = contrastive_temperature
        self.consistency_max_nodes = consistency_max_nodes
        self.task = task
        task_mu, task_eta = _task_weights(task)
        self.mu = task_mu if mu is None else mu
        self.eta = task_eta if eta is None else eta
        self.use_cross_domain_augmentation = use_cross_domain_augmentation
        self.use_global_branch = use_global_branch
        self.use_adaptive_fusion = use_adaptive_fusion
        self.grad_clip = grad_clip
        self.seed = seed
        self.log_every = log_every

    def init_model(self):
        """
        Initialize the LGSA base model.

        Returns
        -------
        LGSABase
            Local and global encoders with fusion and projection heads.
        """
        return LGSABase(
            self.in_dim, self.hid_dim, self.num_classes,
            num_layers=self.num_layers, projection_dim=self.projection_dim,
            dropout=self.dropout, use_global_branch=self.use_global_branch,
            use_adaptive_fusion=self.use_adaptive_fusion,
        ).to(self.device)

    def process_graph(self, data, source=False):
        """
        Prepare a simple undirected graph and its structural features.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph with dense features and an edge index.
        source : bool, optional
            Sample a labelled source subgraph before computing descriptors.
            Default: ``False``.

        Returns
        -------
        torch_geometric.data.Data
            A new graph. Source rows map to the input graph through ``node_idx``.
        """
        if data.edge_index is None:
            edges = torch.empty(2, 0, dtype=torch.long)
        else:
            edges, _ = remove_self_loops(data.edge_index.cpu().long())
            edges = to_undirected(edges, num_nodes=data.num_nodes)
        graph = Data(x=data.x.float(), edge_index=edges)
        if source:
            nodes = _sample_source_nodes(
                edges, data.num_nodes, self.ratio, self.seed, self.alpha,
                self.num_bfs_clusters, self.min_nodes,
            )
            graph.edge_index, _ = subgraph(nodes, edges, relabel_nodes=True, num_nodes=data.num_nodes)
            graph.x = graph.x[nodes]
            graph.y = data.y.view(-1)[nodes].cpu().long()
            graph.node_idx = nodes
        if self.use_global_branch:
            graph.descriptor = _structural_descriptor(graph.edge_index, graph.num_nodes)
        graph.x = graph.x.to(self.device)
        return graph

    def _prepare_inputs(self, graph, target_x=None):
        """Apply fitted descriptor statistics and prepare the local branch input."""
        if self.use_global_branch:
            graph.descriptor = (graph.descriptor - self._mean) / self._std
        if target_x is not None and self.use_cross_domain_augmentation:
            graph.recruited = _augment_source(graph, target_x, self.num_augmented_neighbours)
            graph.label_signal = _propagate_labels(
                graph, self.num_classes, self.propagation_steps, self.teleport,
            )
        else:
            graph.label_signal = graph.x.new_zeros(graph.num_nodes, self.num_classes)
        return graph.to(self.device)

    def _encode(self, graph):
        """Discard recruited source rows after local message passing."""
        return self.model(
            graph.x, graph.label_signal, graph.edge_index,
            descriptor=getattr(graph, 'descriptor', None),
            node_slice=slice(graph.y.numel()) if graph.y is not None else None,
        )

    def forward_model(self, source_data, target_data, confident_mask, pseudo_labels):
        """
        Compute the LGSA objective with pseudo-labels from the previous update.

        Parameters
        ----------
        source_data : torch_geometric.data.Data
            Prepared source graph with labels for the sampled nodes.
        target_data : torch_geometric.data.Data
            Full target graph with a zero label signal.
        confident_mask : torch.Tensor
            Boolean mask of confident target nodes.
        pseudo_labels : torch.Tensor
            Fused target predictions from the last refresh.

        Returns
        -------
        tuple of torch.Tensor
            Joint loss, sampled source logits and full target logits.
        """
        source = self._encode(source_data)
        target = self._encode(target_data)
        fused, local = _classification_losses(
            source, target, source_data.y, confident_mask, pseudo_labels,
        )
        global_loss = consistency = 0.0
        if self.use_global_branch:
            shift = source.global_embedding.mean(0) - target.global_embedding.mean(0)
            global_loss = F.cross_entropy(source.global_logits, source_data.y) + shift.square().sum()
            if self.use_adaptive_fusion:
                consistency = _consistency_loss(
                    self.model.local_projection(target.local_embedding),
                    self.model.global_projection(target.global_embedding),
                    self.contrastive_temperature, self.consistency_max_nodes,
                )
        loss = fused + self.mu * global_loss + (1 - self.mu) * local + self.eta * consistency
        return loss, source.fused_logits, target.fused_logits

    @staticmethod
    def _evaluate(output, labels):
        """Report final-epoch scores over the entire labelled target graph."""
        labels = labels.view(-1).to(output.fused_logits.device)
        pred = output.fused_logits.argmax(dim=1)
        return {
            'accuracy': (pred == labels).sum().item() / labels.numel(),
            'micro_f1': float(eval_micro_f1(labels, pred)),
            'macro_f1': float(eval_macro_f1(labels, pred)),
            'local_accuracy': (output.local_logits.argmax(1) == labels).sum().item() / labels.numel(),
            'global_accuracy': (output.global_logits.argmax(1) == labels).sum().item() / labels.numel(),
        }

    def fit(self, source_data, target_data):
        """
        Train both branches jointly and retain the last epoch.

        Parameters
        ----------
        source_data : torch_geometric.data.Data
            Labelled source graph in its original node order. All sampled
            nodes provide supervision, regardless of the input split masks.
        target_data : torch_geometric.data.Data
            Full target graph. Optional labels are used only for reporting.

        Returns
        -------
        LGSA
            Fitted model with sampled IDs in ``source_nodes_``, per-epoch losses
            in ``history_`` and final target statistics in ``metrics_``.
        """
        if self.epoch < 1:
            raise ValueError('LGSA requires at least one training epoch.')
        seed_everything(self.seed)
        source = self.process_graph(source_data, source=True)
        target = self.process_graph(target_data)
        self.source_nodes_ = source.node_idx
        if self.use_global_branch:
            joint = torch.cat((source.descriptor, target.descriptor))
            self._mean = joint.mean(dim=0, keepdim=True)
            self._std = joint.std(dim=0, keepdim=True).clamp_min(1e-6)

        self._target_x = target_data.x if self.use_cross_domain_augmentation else None
        source = self._prepare_inputs(source, target.x)
        target = self._prepare_inputs(target)
        self.model = self.init_model()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        confident = torch.zeros(target.num_nodes, dtype=torch.bool, device=self.device)
        pseudo = torch.zeros(target.num_nodes, dtype=torch.long, device=self.device)
        self.history_ = []
        start = time.perf_counter()
        for epoch in range(1, self.epoch + 1):
            self.model.train()
            optimizer.zero_grad()
            loss, logits, _ = self.forward_model(source, target, confident, pseudo)
            loss.backward()
            if self.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            optimizer.step()

            self.model.eval()
            with torch.no_grad():
                output = self._encode(target)
                if epoch >= self.pseudo_warmup_epochs:
                    confidence, pseudo = output.fused_logits.softmax(dim=1).max(dim=1)
                    confident = confidence >= self.pseudo_threshold
            self.history_.append({
                'epoch': epoch, 'loss': loss.item(), 'num_confident': confident.sum().item(),
            })
            if self.verbose and (epoch % self.log_every == 0 or epoch == self.epoch):
                target_acc = None
                if self.verbose > 1 and target_data.y is not None:
                    truth = target_data.y.view(-1).to(self.device)
                    target_acc = (output.fused_logits.argmax(1) == truth).float().mean().item()
                logger(
                    epoch=epoch, loss=loss.item(), target=target_acc,
                    source_train_acc=(logits.argmax(1) == source.y).float().mean().item(),
                    time=time.perf_counter() - start, verbose=min(self.verbose, 2),
                )

        self.metrics_ = {
            'train_seconds': time.perf_counter() - start,
            'num_recruited_nodes': source.num_nodes - source.y.numel(),
            'mean_gate': output.gate.mean().item(),
        }
        if target_data.y is not None:
            self.metrics_.update(self._evaluate(output, target_data.y))
        return self

    @torch.no_grad()
    def predict(self, data, source=False):
        """
        Classify nodes with the final model and the fitted descriptor statistics.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Target graph or the original labelled source graph.
        source : bool, optional
            Rebuild the sampled source and its cross-domain links. Default: ``False``.

        Returns
        -------
        logits : torch.Tensor
            Fused class scores in target node order or sampled source order.
        labels : torch.Tensor or None
            Corresponding class indices when provided.
        """
        self.model.eval()
        graph = self.process_graph(data, source=source)
        target_x = None
        if source and self.use_cross_domain_augmentation:
            target_x = self._target_x.to(self.device, dtype=torch.float32)
        graph = self._prepare_inputs(graph, target_x)
        labels = graph.y if source else data.y
        if labels is not None:
            labels = labels.view(-1).to(self.device)
        return self._encode(graph).fused_logits, labels
