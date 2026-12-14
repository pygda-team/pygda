import random
from itertools import chain
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from torch_geometric.data import Data
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from .base import BaseGDA
from ..metrics import eval_macro_f1, eval_micro_f1
from ..nn.dft_base import DFTBase
from ..utils import logger


def _row_normalize(matrix):
    """Scale nonempty rows using the reference float32 row sums."""
    degree = np.asarray(matrix.sum(axis=1), dtype=np.float32).ravel()
    scale = np.divide(1, degree, out=np.zeros_like(degree), where=degree != 0)
    return sparse.diags(scale, format='csr') @ matrix


def _ppmi_edges(edge_index, num_nodes, edge_weight):
    """Build a row-normalized PPMI view from one- to three-step walks."""
    row, col = edge_index.numpy()
    weights = np.ones(len(row)) if edge_weight is None else edge_weight.detach().cpu().numpy()
    adjacent = sparse.csr_matrix((weights, (row, col)), shape=(num_nodes, num_nodes))
    transition = _row_normalize(adjacent)
    two_step = transition @ transition
    aggregate = transition + two_step / 2 + (two_step @ transition) / 3
    aggregate.setdiag(0)
    aggregate.eliminate_zeros()

    probabilities = _row_normalize(aggregate).tocoo()
    marginal = np.asarray(probabilities.sum(axis=0)).ravel()
    values = np.log(num_nodes * probabilities.data / marginal[probabilities.col])
    ppmi = sparse.csr_matrix(
        (np.maximum(values, 0), (probabilities.row, probabilities.col)),
        shape=adjacent.shape,
    )
    ppmi.eliminate_zeros()
    ppmi = _row_normalize(ppmi)
    ppmi.sort_indices()
    ppmi = ppmi.tocoo()
    edges = torch.from_numpy(np.stack((ppmi.row, ppmi.col))).long()
    return edges, torch.from_numpy(ppmi.data.astype(np.float32, copy=False))


def _laplacian_positions(edge_index, num_nodes, size):
    """Extract the lowest-frequency positions from the symmetrized graph."""
    row, col = edge_index
    laplacian = torch.zeros((num_nodes, num_nodes))
    laplacian[row, col] = 1
    laplacian[col, row] = 1
    inverse_degree = laplacian.sum(dim=1).clamp_min(1).pow(-0.5)
    laplacian.mul_(inverse_degree[:, None]).mul_(inverse_degree).neg_()
    laplacian.diagonal().add_(1)
    values, vectors = torch.linalg.eig(laplacian)
    return vectors.real[:, values.real.argsort()[1 : size + 1]]


class DFT(BaseGDA):
    """
    Enhancing Node-Level Graph Domain Adaptation by Alleviating Local Dependency (KDD 2026).

    Parameters
    ----------
    in_dim : int
        Shared input feature width. Default: required.
    hid_dim : int
        Hidden width of the decorrelated propagation layers. Default: required.
    num_classes : int
        Number of shared node classes. Default: required.
    num_layers : int, optional
        Number of decorrelated propagation layers. Default: 3.
    dropout : float, optional
        Feature dropout before each propagation layer. Default: 0.5.
    encoder_dim : int, optional
        Width of the fused embeddings and graph Transformer. Default: 128.
    orth : bool, optional
        Pass PyG's improved-normalization flag for the local adjacency. Default: True.
    lambda1 : float, optional
        Neighbor propagation coefficient. Default: 100.
    lambda2 : float, optional
        Decorrelation coefficient. Default: 0.001.
    gamma : float, optional
        Step size of a decorrelated update. Default: 0.01.
    with_bn : bool, optional
        Apply batch normalization in the hidden propagation layers. Default: True.
    f_norm : bool, optional
        Normalize hidden features across nodes before ReLU. Default: False.
    lambda_gp : float, optional
        Weight of the critic gradient penalty. Default: 10.
    lambda_b : float, optional
        Weight of domain alignment in the encoder objective. Default: 1.
    lr : float, optional
        Adam learning rate for both optimizers. Default: 0.003.
    epoch : int, optional
        Number of full-graph updates. Default: 499.
    pos_enc_size : int, optional
        Number of Laplacian positions per node. Default: 2.
    device : str or torch.device or None, optional
        Execution device. None selects CUDA when available. Default: None.
    seed : int, optional
        Random seed applied at the start of fit. Default: 200.
    verbose : int, optional
        PyGDA logging level from 0 to 2. Default: 2.

    Notes
    -----
    The author script uses a hidden width of 64 and stops before epoch 500.
    Each full-batch update uses all source labels and ten critic steps.
    Target labels, when supplied, are used for reporting after each update.
    """

    def __init__(
        self,
        in_dim,
        hid_dim,
        num_classes,
        num_layers=3,
        dropout=0.5,
        encoder_dim=128,
        orth=True,
        lambda1=100,
        lambda2=0.001,
        gamma=0.01,
        with_bn=True,
        f_norm=False,
        lambda_gp=10,
        lambda_b=1,
        lr=0.003,
        epoch=499,
        pos_enc_size=2,
        device='cuda:0',
        seed=200,
        verbose=2,
    ):
        
        super().__init__(
            in_dim=in_dim,
            hid_dim=hid_dim,
            num_classes=num_classes,
            num_layers=num_layers,
            dropout=dropout,
            lr=lr,
            epoch=epoch,
            device=device,
            verbose=verbose,
        )
        self.encoder_dim = encoder_dim
        self.orth = orth
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.gamma = gamma
        self.with_bn = with_bn
        self.f_norm = f_norm
        self.lambda_gp = lambda_gp
        self.lambda_b = lambda_b
        self.pos_enc_size = pos_enc_size
        self.seed = seed
        self._fitted_positions = []

    def init_model(self):
        """
        Initialize the shared encoder, classifier and domain critic.

        Returns
        -------
        DFTBase
            Initialized network on the configured device.
        """
        return DFTBase(
            in_dim=self.in_dim,
            hid_dim=self.hid_dim,
            num_classes=self.num_classes,
            num_layers=self.num_layers,
            dropout=self.dropout,
            encoder_dim=self.encoder_dim,
            lambda1=self.lambda1,
            lambda2=self.lambda2,
            gamma=self.gamma,
            with_bn=self.with_bn,
            f_norm=self.f_norm,
            pos_enc_size=self.pos_enc_size,
        ).to(self.device)

    def process_graph(self, data):
        """
        Prepare both propagation views and the graph Transformer input.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph with x and edge_index. Optional nonnegative edge_weight applies to PPMI.
            Supply ppmi_edge_index with ppmi_edge_attr, or pos_enc, to reuse
            precomputed views or positions. Labels may be indices or one-hot.

        Returns
        -------
        torch_geometric.data.Data
            Prepared graph on the configured device.

        Notes
        -----
        Local normalization is computed independently for each graph.
        Transformer attention uses the original directed COO edges.
        Positions for a new graph are computed by a full CPU eigendecomposition
        of the symmetrized graph unless supplied by the caller.
        """
        num_nodes = data.x.size(0)
        ppmi_edges = getattr(data, 'ppmi_edge_index', None)
        ppmi_weights = getattr(data, 'ppmi_edge_attr', None)
        positions = getattr(data, 'pos_enc', None)
        
        cpu_edges = data.edge_index.cpu()
        
        if positions is None:
            
            for fitted_edges, fitted_positions in self._fitted_positions:
                if fitted_positions.shape == (num_nodes, self.pos_enc_size) and torch.equal(
                    fitted_edges, cpu_edges
                ):
                    positions = fitted_positions
                    break
            else:
                positions = _laplacian_positions(cpu_edges, num_nodes, self.pos_enc_size)
        
        if ppmi_edges is None:
            ppmi_edges, ppmi_weights = _ppmi_edges(
                cpu_edges, num_nodes, getattr(data, 'edge_weight', None)
            )
        labels = data.y
       
        if labels is not None:
            labels = labels.argmax(dim=-1) if labels.ndim == 2 else labels.long()
       
        graph = Data(
            x=data.x.float(),
            edge_index=data.edge_index,
            ppmi_edge_index=ppmi_edges,
            ppmi_edge_attr=ppmi_weights.float(),
            pos_enc=positions.float(),
            y=labels,
        ).to(self.device)
        graph.local_edge_index, graph.local_edge_weight = gcn_norm(
            graph.edge_index, num_nodes=num_nodes, improved=self.orth, dtype=graph.x.dtype
        )
        return graph

    def _update_critic(self, source, target, optimizer):
        """Train ten critic steps on the unchanged source and target embeddings."""
        critic = self.model.critic
        source, target = source.detach(), target.detach()
        inputs = torch.cat((source, target)).requires_grad_()
        for _ in range(10):
            optimizer.zero_grad()
            distance = (critic(source).mean() - critic(target).mean()).abs()
            scores = critic(inputs)
            gradient = torch.autograd.grad(
                scores, inputs, grad_outputs=torch.ones_like(scores), create_graph=True
            )[0]
            penalty = (gradient.norm(dim=1) - 1).square().mean()
            (-distance + self.lambda_gp * penalty).backward()
            optimizer.step()

    def forward_model(self, source_data, target_data, epoch, critic_optimizer):
        """
        Update the critic and compute the encoder and classifier objective.

        Parameters
        ----------
        source_data : torch_geometric.data.Data
            Prepared labeled source graph.
        target_data : torch_geometric.data.Data
            Prepared target graph.
        epoch : int
            One-based epoch used to schedule the target entropy coefficient.
        critic_optimizer : torch.optim.Optimizer
            Optimizer updated by the critic step.

        Returns
        -------
        torch.Tensor
            Source classification, domain alignment and target entropy loss.
        """
        model = self.model
        source = model.encode(source_data)
        target = model.encode(target_data)
        source_logits = model.classifier(source)
        self._update_critic(source, target, critic_optimizer)

        distance = (model.critic(source).mean() - model.critic(target).mean()).abs()
        loss = F.cross_entropy(source_logits, source_data.y)
        for module in (*model._adaptation_modules(), model.critic):
            for name, parameter in module.named_parameters():
                if 'weight' in name:
                    loss = loss + parameter.mean() * 0.003
        loss = loss + self.lambda_b * distance
        probs = model.classifier(target).softmax(dim=-1).clamp(1e-9, 1.0)
        entropy = (-probs * probs.log()).sum(dim=-1).mean()
        return loss + entropy * (epoch / (self.epoch + 1) * 0.01)

    @torch.no_grad()
    def _evaluate(self, data):
        """Compute node predictions and accuracy after an optimizer update."""
        predictions = self.model(data)[0].argmax(dim=1)
        accuracy = predictions.eq(data.y).float().mean().item()
        return predictions, accuracy

    def fit(self, source_data, target_data):
        """
        Fit DFT on a pair of full graphs.

        Parameters
        ----------
        source_data : torch_geometric.data.Data
            Source graph with labels for all nodes.
        target_data : torch_geometric.data.Data
            Target graph with optional labels for reporting.

        Returns
        -------
        DFT
            Fitted estimator.

        Notes
        -----
        history_ records loss and available metrics after each update.
        best_metrics_ records the reference maxima when target labels are supplied.
        The network retains the final epoch weights.
        """
       
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        source, target = self.process_graph(source_data), self.process_graph(target_data)
        self.model = self.init_model()
        params = chain.from_iterable(
            module.parameters() for module in self.model._adaptation_modules()
        )
        optimizer = torch.optim.Adam(params, lr=self.lr)
        critic_optimizer = torch.optim.Adam(self.model.critic.parameters(), lr=self.lr)
        self.history_ = []
        self.best_metrics_ = None
        if target.y is not None:
            self.best_metrics_ = {
                'epoch': 0,
                'source_acc': 0.0,
                'target_acc': 0.0,
                'micro_f1': 0.0,
                'macro_f1': 0.0,
            }
        started = perf_counter()
        for epoch in range(1, self.epoch + 1):
            self.model.train()
            optimizer.zero_grad()
            loss = self.forward_model(source, target, epoch, critic_optimizer)
            loss.backward()
            optimizer.step()

            self.model.eval()
            _, source_acc = self._evaluate(source)
            record = {'epoch': epoch, 'loss': loss.item(), 'source_acc': source_acc}
            if target.y is not None:
                predictions, target_acc = self._evaluate(target)
                target_labels, predictions = target.y.cpu(), predictions.cpu()
                micro_f1 = eval_micro_f1(target_labels, predictions)
                macro_f1 = eval_macro_f1(target_labels, predictions)
                record.update(target_acc=target_acc, micro_f1=micro_f1, macro_f1=macro_f1)
                best = self.best_metrics_
                if target_acc > best['target_acc']:
                    best.update(epoch=epoch, source_acc=source_acc, target_acc=target_acc)
                best['micro_f1'] = max(best['micro_f1'], micro_f1)
                best['macro_f1'] = max(best['macro_f1'], macro_f1)
            self.history_.append(record)
            logger(
                epoch=epoch,
                loss=record['loss'],
                source_train_acc=source_acc,
                target=record.get('target_acc'),
                time=perf_counter() - started,
                verbose=min(self.verbose, 2),
            )
        # Snapshot the topology so an in-place edge change invalidates reuse.
        self._fitted_positions = [
            (prepared.edge_index.cpu().clone(), prepared.pos_enc)
            for data, prepared in ((source_data, source), (target_data, target))
            if getattr(data, 'pos_enc', None) is None
        ]
        return self

    @torch.no_grad()
    def predict(self, data):
        """
        Compute per-node class logits with the fitted network.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph to evaluate. Precomputed PPMI and positions are optional.

        Returns
        -------
        logits : torch.Tensor
            Raw scores of shape [num_nodes, num_classes].
        labels : torch.Tensor or None
            Class indices when the graph provides labels.

        Notes
        -----
        Positions computed during fit are reused when the node count and
        directed edge indices match.
        """
        
        self.model.eval()
        prepared = self.process_graph(data)
        logits, _ = self.model(prepared)
        return logits, prepared.y
