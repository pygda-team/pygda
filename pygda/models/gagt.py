import time

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from .base import BaseGDA
from ..metrics import eval_macro_f1, eval_micro_f1
from ..nn.gagt_base import (
    GAGTBase,
    _adjacency_loss,
    _contrastive_loss,
    _feature_loss,
    _reconstruction_targets,
    _target_entropy,
)
from ..utils import logger


class GAGT(BaseGDA):
    """
    Gradual Adversarial Graph Transfer: Stabilizing Alignment with Dual
    Transitional Domains (CIKM 2026).

    Parameters
    ----------
    in_dim : int
        Input feature dimension shared by both graphs.
    hid_dim : int
        Hidden width per attention head and in the private encoder.
    num_classes : int
        Number of node classes.
    latent_dim : int, optional
        Width of each shared or private latent code. Default: ``64``.
    heads : int, optional
        Number of attention heads in the first shared layer. Default: ``2``.
    dropout : float, optional
        Dropout probability in the two encoders. Default: ``0.3``.
    gamma : float, optional
        Tolerance for each node's feature reconstruction error. Default: ``0.01``.
    num_shuffles : int, optional
        Number of private-code permutations per graph and epoch. Default: ``60``.
    shuffle_batch_size : int, optional
        Number of negatives in each contrastive softmax. Default: ``20``.
    temperature : float, optional
        Temperature of the contrastive softmax. Default: ``0.5``.
    lr : float, optional
        Adam learning rate. Default: ``0.001``.
    weight_decay : float, optional
        Adam weight decay. Default: ``0.0005``.
    epoch : int, optional
        Number of full-graph updates. Default: ``300``.
    seed : int, optional
        Seed for node and edge splits, initialization and latent sampling.
        Default: ``42``.
    device : str, optional
        Device used for training and prediction. Default: ``'cuda:0'``.
    verbose : int, optional
        Logging level from 0 (silent) to 2 (loss, accuracy and time).
        Default: ``2``.
    """

    def __init__(
        self,
        in_dim,
        hid_dim,
        num_classes,
        latent_dim=64,
        heads=2,
        dropout=0.3,
        gamma=0.01,
        num_shuffles=60,
        shuffle_batch_size=20,
        temperature=0.5,
        lr=1e-3,
        weight_decay=5e-4,
        epoch=300,
        seed=42,
        device='cuda:0',
        verbose=2,
    ):
        super().__init__(
            in_dim=in_dim,
            hid_dim=hid_dim,
            num_classes=num_classes,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            epoch=epoch,
            device=device,
            verbose=verbose,
        )
        self.latent_dim = latent_dim
        self.heads = heads
        self.gamma = gamma
        self.num_shuffles = num_shuffles
        self.shuffle_batch_size = shuffle_batch_size
        self.temperature = temperature
        self.seed = seed

    def init_model(self):
        """
        Initialize the GAGT base model.

        Returns
        -------
        GAGTBase
            Shared and private encoders, decoder, style networks and classifiers.
        """
        return GAGTBase(
            self.in_dim, self.hid_dim, self.num_classes,
            latent_dim=self.latent_dim, heads=self.heads, dropout=self.dropout,
        ).to(self.device)

    def process_graph(self, data, rng):
        """
        Prepare one full graph and its adjacency reconstruction targets.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph with node features, class indices and an edge index.
        rng : numpy.random.RandomState
            Random state shared by the target node and both edge splits.

        Returns
        -------
        torch_geometric.data.Data
            Graph with original message-passing edges and separate reconstruction
            targets built from the upper triangle after the edge split.
        """
        targets = _reconstruction_targets(data.edge_index, data.num_nodes, rng, self.device)
        return Data(
            x=data.x.to(self.device),
            edge_index=data.edge_index.to(self.device),
            y=data.y.to(self.device) if data.y is not None else None,
            reconstruction=targets,
        )

    def _contrast(self, graph, encoded, generator):
        """Contrast a reconstruction with groups of shuffled private codes."""
        return _contrastive_loss(
            graph.x, encoded, self.model.decoder, generator,
            self.num_shuffles, self.shuffle_batch_size, self.temperature,
        )

    def forward_model(self, source_data, target_data, epoch, generator):
        """
        Compute the joint loss and sampled training logits for both graphs.

        Parameters
        ----------
        source_data : torch_geometric.data.Data
            Prepared source graph.
        target_data : torch_geometric.data.Data
            Prepared target graph with a supervision mask.
        epoch : int
            Zero-based update index. Both schedules use the original 300-step scale.
        generator : torch.Generator
            Independent permutation stream shared by both graphs.

        Returns
        -------
        tuple of torch.Tensor
            Joint loss, source logits and target logits before the update.
        """
        source = self.model(source_data)
        target = self.model(target_data)
        alpha = min((epoch + 1) / 300, 0.05)

        loss = _target_entropy(target.logits) * (epoch / 300)
        loss = loss + _adjacency_loss(source, source_data.reconstruction)
        loss = loss + _adjacency_loss(target, target_data.reconstruction)
        loss = loss + _feature_loss(source.reconstructed, source_data.x, self.gamma)
        loss = loss + _feature_loss(target.reconstructed, target_data.x, self.gamma)
        loss = loss + self._contrast(source_data, source, generator)
        loss = loss + self._contrast(target_data, target, generator)
        loss = loss + self.model.domain_loss(
            source, target, source_data.edge_index, target_data.edge_index, alpha,
        )

        mask = target_data.train_mask
        classification = F.cross_entropy(source.logits, source_data.y)
        classification = classification + F.cross_entropy(target.logits[mask], target_data.y[mask])
        return loss + classification, source.logits, target.logits

    @staticmethod
    def _target_metrics(logits, labels, test_mask):
        """Use all nodes for F1 and the full graph size as the accuracy denominator."""
        predictions = logits.argmax(dim=1)
        correct = (predictions[test_mask] == labels[test_mask]).sum().item()
        return {
            'accuracy': 100.0 * correct / labels.numel(),
            'micro_f1': float(eval_micro_f1(labels, predictions)),
            'macro_f1': float(eval_macro_f1(labels, predictions)),
        }

    def fit(self, source_data, target_data, *, target_mask=None):
        """
        Fit GAGT to two graphs with the same feature and class spaces.

        Parameters
        ----------
        source_data : torch_geometric.data.Data
            Fully labeled source graph. Both domains require dense features.
        target_data : torch_geometric.data.Data
            Target graph with class indices at the supervised nodes. Use
            ``-1`` for missing labels elsewhere to skip target reporting.
        target_mask : torch.Tensor or None, optional
            Boolean mask selecting target labels for training. Default: ``None``,
            which draws six nodes as in the released script. An explicit mask
            replaces that split. Existing graph masks are ignored.

        Returns
        -------
        GAGT
            Fitted model with per-epoch ``history_`` and ``best_metrics_``.

        Notes
        -----
        Each run uses one seed and reconstructs dense adjacency matrices.
        Memory grows quadratically with the number of nodes.

        With full target labels, the release reports the best value of each
        metric independently using stochastic logits before each update.
        Accuracy counts correct held-out predictions divided by the total
        number of target nodes, in percent. Both F1 scores use all target
        nodes. These metrics do not select the weights returned by ``fit``.
        """

        rng = np.random.RandomState(self.seed)
        torch.manual_seed(self.seed)
        generator = torch.Generator(device=self.device)
        # Keep the subsequent edge splits reproducible with an explicit node mask.
        nodes = rng.permutation(target_data.num_nodes)[:6]
        if target_mask is None:
            target_mask = torch.zeros(target_data.num_nodes, dtype=torch.bool)
            target_mask[nodes] = True

        source = self.process_graph(source_data, rng)
        target = self.process_graph(target_data, rng)
        mask = target_mask.to(self.device)
        
        self.target_mask_ = mask
        target.train_mask = mask
        test_mask = ~mask
        report_target = bool((target.y >= 0).all())
        self.model = self.init_model()
        optimizer = torch.optim.Adam(
            (param for param in self.model.parameters() if param.requires_grad),
            lr=self.lr, weight_decay=self.weight_decay,
        )

        self.history_ = []
        self.best_metrics_ = {}
        start = time.perf_counter()
        for epoch in range(self.epoch):
            self.model.train()
            optimizer.zero_grad()
            loss, source_logits, target_logits = self.forward_model(source, target, epoch, generator)
            loss.backward()
            optimizer.step()

            source_acc = 100.0 * (source_logits.argmax(dim=1) == source.y).sum().item() / source.num_nodes
            record = {'epoch': epoch + 1, 'loss': loss.item(), 'source_accuracy': source_acc}
            target_acc = None
            if report_target:
                metrics = self._target_metrics(target_logits, target.y, test_mask)
                record['target'] = metrics
                target_acc = metrics['accuracy']
                for name, value in metrics.items():
                    self.best_metrics_[name] = max(self.best_metrics_.get(name, 0.0), value)
            self.history_.append(record)
            if epoch % 10 == 0:
                logger(
                    epoch=epoch + 1, loss=record['loss'], source_train_acc=source_acc,
                    target=target_acc,
                    time=time.perf_counter() - start, verbose=min(self.verbose, 2),
                )

        self.model.eval()
        return self

    @torch.no_grad()
    def predict(self, data, source=False):
        """
        Classify nodes using the final shared encoder and its posterior mean.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph with optional labels.
        source : bool, optional
            PyGDA domain flag. Both domains use the same classifier. Default: ``False``.

        Returns
        -------
        logits : torch.Tensor
            Deterministic class scores in graph node order.
        labels : torch.Tensor or None
            Node labels when provided.
        """
        self.model.eval()
        graph = Data(x=data.x.to(self.device), edge_index=data.edge_index.to(self.device))
        labels = data.y.to(self.device) if data.y is not None else None
        return self.model(graph), labels
