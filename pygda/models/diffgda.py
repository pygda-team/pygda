
from collections.abc import Mapping
from math import exp
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader
from torch_geometric.utils import subgraph
from torch_sparse import SparseTensor

from .base import BaseGDA
from .gnn import GNN
from ..metrics import eval_macro_f1, eval_micro_f1
from ..nn.diffgda_base import DiffGDABase
from ..nn._diffgda_diffusion import get_pc_sampler, get_sde_loss_fn, make_sde
from ..nn._diffgda_score import Guidance, build_score_networks
from ..utils import MMD, logger


def _config_fields(config):
    """Expose nested mapping keys as attributes, as in the author's YAML loader."""
    if isinstance(config, Mapping):
        return SimpleNamespace(**{key: _config_fields(value) for key, value in config.items()})
    return config


class DiffGDA(BaseGDA):
    """
    Learning Structure-Semantic Evolution Trajectories for Graph Domain Adaptation (ICLR 2026).

    Parameters
    ----------
    in_dim : int
        Input width shared by the source and target graphs. Default: required.
    hid_dim : int
        Width of the downstream classifier. Default: required.
    num_classes : int
        Number of source classes and output logits. Default: required.
    config : mapping or object
        Released DiffGDA configuration with data, model, guidance, sde, train,
        sampler and sample sections. Default: required.
    num_layers : int, optional
        Number of classifier bottleneck layers. Default: 3.
    gnn : str, optional
        Retained author argument. The classifier uses PropGCNConv. Default: 'gcn'.
    mode : str, optional
        Task mode. The released training pipeline supports 'node'. Default: 'node'.
    dropout : float, optional
        Classifier bottleneck dropout. Default: 0.2.
    act : callable, optional
        Classifier bottleneck activation. Default: torch.nn.functional.relu.
    adv : bool or None, optional
        Overrides alignment when supplied. True selects adversarial alignment
        and False selects MMD. Default: None.
    alignment : str, optional
        Classifier alignment objective ('mmd' or 'adv'). Default: 'mmd'.
    weight : float, optional
        Weight of the classifier alignment loss. Default: 0.05.
    weight_decay : float, optional
        Classifier Adam weight decay. Default: 0.0005.
    lr : float, optional
        Classifier Adam learning rate. Diffusion uses config.train.lr. Default: 0.001.
    epoch : int, optional
        Classifier epochs per diffusion round. Default: 150.
    device : str or torch.device, optional
        Device for training and prediction. Default: 'cuda:0'.
    batch_size : int, optional
        Source subgraph seed nodes per diffusion batch. Default: 16.
    num_neigh : int or list of int, optional
        NeighborLoader fanouts. A value of -1 includes all neighbors. Default: -1.
    verbose : int, optional
        PyGDA logging level. Default: 2.
    sample_epoch : int, optional
        Reverse-diffusion samples added per round. Default: 1.
    s_pnums : int, optional
        Source bottleneck propagation steps. Default: 0.
    t_pnums : int, optional
        Target bottleneck propagation steps. Default: 10.
    alpha : float, optional
        Fraction of source nodes selected for generation. Default: 0.1.
    x_limit : float, optional
        Strict threshold applied to decoded node features. Default: 3.
    adj_limit : float, optional
        Strict threshold applied to generated adjacency. Default: 3.
    **kwargs : dict, optional
        Additional classifier arguments. Default: empty.

    Notes
    -----
    Node features must be supplied in Data.x. For featureless Airport graphs,
    prepare degree features before fitting, as in the author's train.py.
    The diffusion feature width is 100 plus the number of source classes.
    The sampler generates one graph at a time.
    The author seed (521070) is available as the seed attribute and is applied
    after score-network initialization. Seed externally before construction
    to reproduce initialization too.
    """

    def __init__(
        self,
        in_dim,
        hid_dim,
        num_classes,
        config,
        num_layers=3,
        gnn='gcn',
        mode='node',
        dropout=0.2,
        act=F.relu,
        adv=None,
        alignment='mmd',
        weight=0.05,
        weight_decay=0.0005,
        lr=0.001,
        epoch=150,
        device='cuda:0',
        batch_size=16,
        num_neigh=-1,
        verbose=2,
        sample_epoch=1,
        s_pnums=0,
        t_pnums=10,
        alpha=0.1,
        x_limit=3,
        adj_limit=3,
        **kwargs,
    ):
        super().__init__(
            in_dim=in_dim,
            hid_dim=hid_dim,
            num_classes=num_classes,
            num_layers=num_layers,
            dropout=dropout,
            act=act,
            weight_decay=weight_decay,
            lr=lr,
            epoch=epoch,
            device=device,
            batch_size=batch_size,
            num_neigh=num_neigh,
            verbose=verbose,
            **kwargs,
        )

        self.gnn, self.mode, self.alignment = gnn, mode, alignment
        self.adv = alignment == 'adv'
        self.config = _config_fields(config)
        self.weight, self.sample_epoch = weight, sample_epoch
        self.s_pnums, self.t_pnums = s_pnums, t_pnums
        self.alpha, self.x_limit, self.adj_limit = alpha, x_limit, adj_limit
        self.x_forward = nn.Linear(in_dim, 100).to(self.device)
        self.x_back = nn.Linear(100, in_dim).to(self.device)
        self.seed = 521070
        self.cls = None
        self.best_metrics = {'micro_f1': -1.0, 'macro_f1': -1.0, 'diff_epoch': -1}
        self.last_metrics = None

    def init_model(self, **kwargs):
        """
        Initialize the classifier for a diffusion round.

        Parameters
        ----------
        **kwargs : dict
            Additional classifier arguments.

        Returns
        -------
        DiffGDABase
            Fresh classifier on the configured device.
        """
        return DiffGDABase(
            self.in_dim,
            self.hid_dim,
            self.num_classes,
            num_layers=self.num_layers,
            adv=self.adv,
            dropout=self.dropout,
            act=self.act,
            mode=self.mode,
            **kwargs,
        ).to(self.device)

    def forward_model(self, source_data, target_data, alpha):
        """
        Compute the downstream classification and alignment objective.

        Parameters
        ----------
        source_data : torch_geometric.data.Data
            Augmented source graph with class labels.
        target_data : torch_geometric.data.Data
            Target graph with features and edges.
        alpha : float
            Gradient reversal strength for adversarial alignment.

        Returns
        -------
        tuple of torch.Tensor
            Total loss, source logits and target logits.

        Notes
        -----
        Alignment uses separate bottleneck passes with their own dropout draws.
        """
        source_logits = self.cls(source_data, self.s_pnums)
        loss = F.nll_loss(F.log_softmax(source_logits, dim=1), source_data.y)
        source_features = self.cls.feat_bottleneck(
            source_data.x,
            source_data.edge_index,
            None,
            self.s_pnums,
        )
        target_features = self.cls.feat_bottleneck(
            target_data.x,
            target_data.edge_index,
            None,
            self.t_pnums,
        )
        if self.adv:
            source_domain = self.cls.domain_classifier(source_features, alpha)
            target_domain = self.cls.domain_classifier(target_features, alpha)
            labels = source_data.y.new_zeros(source_data.num_nodes + target_data.num_nodes)
            labels[source_data.num_nodes :] = 1
            alignment = F.cross_entropy(torch.cat((source_domain, target_domain)), labels)
        else:
            alignment = MMD(source_features, target_features)
        target_logits = self.cls(target_data, self.t_pnums)
        return loss + self.weight * alignment, source_logits, target_logits

    def process_graph(self, data):
        """
        Prepare the graph fields used by DiffGDA.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Input graph with node features, edge indices and optional labels.

        Returns
        -------
        torch_geometric.data.Data
            Graph on the configured device.
        """
        
        return Data(x=data.x, edge_index=data.edge_index, y=data.y).to(self.device)

    @staticmethod
    def _split_graph(data, count):
        """Return the random induced subgraph and its ordered complement."""
        selected = torch.randperm(data.num_nodes)[:count].to(data.edge_index.device)
        remaining = torch.ones(data.num_nodes, dtype=torch.bool, device=selected.device)
        remaining[selected] = False
        graphs = []
        for nodes in (selected, remaining.nonzero(as_tuple=True)[0]):
            edges, _ = subgraph(
                nodes, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes
            )
            labels = data.y[nodes] if data.y is not None else None
            graphs.append(Data(x=data.x[nodes], edge_index=edges, y=labels))
        return (*graphs, selected)

    def _domain_classifier(self, source, target, source_holdout, target_holdout):
        """Fit PyGDA's GNN on graph membership to estimate source-to-target odds."""

        def domain_graph(first, second):
            return Data(
                x=torch.cat((first.x, second.x)),
                edge_index=torch.cat(
                    (first.edge_index, second.edge_index + first.num_nodes), dim=1
                ),
                y=torch.arange(2, device=first.x.device).repeat_interleave(
                    torch.tensor((first.num_nodes, second.num_nodes), device=first.x.device),
                ),
            )

        domain = GNN(self.in_dim, 64, 2, device=self.device, epoch=50, verbose=self.verbose)
        domain.fit(domain_graph(source, target), domain_graph(source_holdout, target_holdout))
        return domain

    def _diffusion_step(self, data, domain, guidance, guidance_optimizers):
        """Update guidance and score networks on 100 perturbations of one source batch."""
        for optimizer in self._score_optimizers:
            optimizer.zero_grad()

        x = torch.cat((self.x_forward(data.x), F.one_hot(data.y, self.num_classes).float()), dim=1)
        adj = SparseTensor(
            row=data.edge_index[0],
            col=data.edge_index[1],
            sparse_sizes=(data.num_nodes, data.num_nodes),
        ).to_dense()
        probabilities = domain.predict(data)[0].softmax(dim=1)
        density = (probabilities[:, 0] / probabilities[:, 1]).mean()
        loss_x, loss_adj = self._diffusion_loss(
            density,
            *guidance,
            *guidance_optimizers,
            self.model_x,
            self.model_adj,
            x.unsqueeze(0).repeat(100, 1, 1),
            adj.unsqueeze(0).repeat(100, 1, 1),
        )
        loss_x.backward(retain_graph=True)
        loss_adj.backward()
        for optimizer in self._score_optimizers:
            optimizer.step()
        return loss_x.item(), loss_adj.item()

    @torch.no_grad()
    def _generate(self, source, nodes, sampler, guidance):
        """Decode a sample and union its edges with the current source graph."""
        x, adj, _ = sampler(*guidance, self.model_x, self.model_adj, None)
        x, adj = x.squeeze(0), adj.squeeze(0)
        x, label_scores = x.split((100, self.num_classes), dim=1)
        x = self.x_back(x)
       
        source.x[nodes] = (x > self.x_limit).to(x.dtype)
        source.y[nodes] = label_scores.softmax(dim=1).argmax(dim=1)
        new_edges = nodes[(adj > self.adj_limit).nonzero(as_tuple=False).t()]
        old_edges = set(map(tuple, source.edge_index.t().tolist()))
        merged_edges = old_edges.union(map(tuple, new_edges.t().tolist()))
        source.edge_index = source.edge_index.new_tensor(list(merged_edges)).reshape(-1, 2).t()

    def _fit_classifier(self, source, target_loader):
        """Fit a new classifier on the current augmented source and full target."""
        source_loader = NeighborLoader(source, self.num_neigh, batch_size=source.num_nodes)
        self.cls = self.init_model(**self.kwargs)
        optimizer = torch.optim.Adam(
            self.cls.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        start = perf_counter()
        for epoch in range(self.epoch):
            alpha = 2.0 / (1.0 + exp(-10.0 * epoch / self.epoch)) - 1.0
            self.cls.train()
            for source_batch, target_batch in zip(source_loader, target_loader):
                loss, source_logits, _ = self.forward_model(source_batch, target_batch, alpha)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            score = eval_micro_f1(source_batch.y, source_logits.argmax(dim=1))
            logger(
                epoch=epoch,
                loss=loss.item(),
                source_train_acc=score,
                time=perf_counter() - start,
                verbose=self.verbose,
                train=True,
            )
        self.model = self.cls

    def fit(self, source_data, target_data):
        """
        Fit the domain guide, alternating diffusion and downstream classification.

        Parameters
        ----------
        source_data : torch_geometric.data.Data
            Source graph with integer labels in [0, num_classes).
        target_data : torch_geometric.data.Data
            Target graph. Labels, when supplied, are used for round-end metrics.

        Returns
        -------
        DiffGDA
            Fitted model using the final classifier.

        Notes
        -----
        Each round pairs one source diffusion batch with the full target batch,
        then adds generated edges and replaces the selected source features
        and labels. Each downstream classifier starts with fresh parameters.
        Best target micro-F1 is recorded without checkpoint selection.
        """
        source = self.process_graph(source_data)
        target = self.process_graph(target_data)
        count = max(1, int(source.num_nodes * self.alpha))
        
        cfg = self.config
        joint_width = 100 + self.num_classes

        self.model, self.cls = None, None
        self.best_metrics = {'micro_f1': -1.0, 'macro_f1': -1.0, 'diff_epoch': -1}
        self.last_metrics = None
        source.x, source.y = source.x.clone(), source.y.clone()
        self.model_x, self.model_adj = build_score_networks(cfg.model, cfg.data, self.device)
        self._score_optimizers = tuple(
            torch.optim.Adam(
                model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay
            )
            for model in (self.model_x, self.model_adj)
        )
        schedulers = (
            [
                torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg.train.lr_decay)
                for optimizer in self._score_optimizers
            ]
            if cfg.train.lr_schedule
            else []
        )
        sde_x, sde_adj = make_sde(cfg.sde.x), make_sde(cfg.sde.adj)
        self._diffusion_loss = get_sde_loss_fn(
            sde_x, sde_adj, reduce_mean=cfg.train.reduce_mean, eps=cfg.train.eps
        )
        target_loader = NeighborLoader(target, self.num_neigh, batch_size=target.num_nodes)

        torch.manual_seed(self.seed)
        source_part, remaining_source, nodes = self._split_graph(source, count)
        target_part, remaining_target, _ = self._split_graph(
            Data(x=target.x, edge_index=target.edge_index),
            count,
        )
        diffusion_loader = NeighborLoader(source_part, self.num_neigh, batch_size=self.batch_size)
        domain = self._domain_classifier(
            remaining_source, remaining_target, source_part, target_part
        )
        guidance = tuple(
            Guidance(
                branch.in_dim, cfg.guidance.hid_dim, cfg.guidance.hid_dim, cfg.guidance.out_dim
            ).to(self.device)
            for branch in (cfg.guidance.x, cfg.guidance.adj)
        )
        guidance_optimizers = tuple(
            torch.optim.Adam(model.parameters(), lr=0.01) for model in guidance
        )
        sampler = get_pc_sampler(
            sde_x,
            sde_adj,
            (1, count, joint_width),
            (1, count, count),
            predictor=cfg.sampler.predictor,
            corrector=cfg.sampler.corrector,
            snr=cfg.sampler.snr,
            scale_eps=cfg.sampler.scale_eps,
            n_steps=cfg.sampler.n_steps,
            probability_flow=cfg.sample.probability_flow,
            continuous=True,
            denoise=cfg.sample.noise_removal,
            eps=cfg.sample.eps,
            device=self.device,
        )

        start = perf_counter()
        for diff_epoch in range(1, cfg.train.num_epochs + 1):
            self.model_x.train()
            self.model_adj.train()
            for source_batch, _ in zip(diffusion_loader, target_loader):
                diffusion_loss = self._diffusion_step(
                    source_batch, domain, guidance, guidance_optimizers
                )
            for scheduler in schedulers:
                scheduler.step()
            logger(
                epoch=diff_epoch,
                loss=diffusion_loss,
                time=perf_counter() - start,
                verbose=self.verbose,
                train=True,
            )
            for _ in range(self.sample_epoch):
                self._generate(source, nodes, sampler, guidance)
            self._fit_classifier(source, target_loader)
            logits, labels = self._predict_loader(target_loader, self.t_pnums)
            if labels is not None:
                predictions = logits.argmax(dim=1)
                self.last_metrics = dict(
                    micro_f1=float(eval_micro_f1(labels, predictions)),
                    macro_f1=float(eval_macro_f1(labels, predictions)),
                    diff_epoch=diff_epoch,
                )
                if self.last_metrics['micro_f1'] > self.best_metrics['micro_f1']:
                    self.best_metrics = dict(self.last_metrics)
        return self

    @torch.no_grad()
    def _predict_loader(self, loader, prop_nums):
        """Return final-classifier logits from a single full-graph batch."""
        self.cls.eval()
        batch = next(iter(loader))
        return self.cls(batch, prop_nums), batch.y

    def predict(self, data, source=False):
        """
        Predict class logits for the supplied graph.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph whose node logits are requested.
        source : bool, optional
            Use source propagation steps. Default: False.

        Returns
        -------
        tuple
            Raw node logits and the supplied labels, or None for an unlabeled graph.
        """
        
        graph = self.process_graph(data)
        loader = NeighborLoader(graph, self.num_neigh, batch_size=graph.num_nodes)
        return self._predict_loader(loader, self.s_pnums if source else self.t_pnums)
