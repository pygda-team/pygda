import math
from functools import partial

import torch
import torch.nn.functional as F
from torch.optim import Adam

from ..nn.ugdacal_base import (
    UGDACalBase,
    _TemperatureScaling,
    _calibration_graph,
    _confidence_margin_loss,
    _fit_calibrator,
)


class UGDACal:
    """
    UGDACal: Nodewise Calibrator for Unsupervised Graph Domain Adaptation (CIKM 2026).

    Parameters
    ----------
    hid_dim : int, optional
        Width of the attention projection. Default: ``4``.
    heads : int, optional
        Number of temperature contributions. Default: ``8``.
    prop : float, optional
        Fraction of target nodes selected by confidence. Default: ``0.05``.
        Selects at least one node on small graphs.
    ensemble_w : tuple of float, optional
        Nonnegative weights of the temperature-scaled, original, and
        uniform predictions, summing to one. Default: ``(0.7, 0.15, 0.15)``.
    margin_reg : float, optional
        Weight of the confidence-margin loss. Default: ``0.5``.
    lr : float, optional
        Adam learning rate for the nodewise calibrator. Default: ``0.01``.
    lr_pre : float, optional
        Adam learning rate for scalar temperature scaling. Default: ``0.01``.
    weight_decay : float, optional
        Adam weight decay for the nodewise stage. Default: ``5e-5``.
    weight_decay_pre : float, optional
        Adam weight decay for scalar temperature scaling. Default: ``5e-5``.
    epoch : int, optional
        Maximum number of nodewise training epochs. Default: ``2000``.
    pre_epoch : int, optional
        Maximum number of scalar temperature training epochs. Default: ``2000``.
    patience : int, optional
        Stop after this many epochs without an accepted checkpoint.
        Default: ``100``.
    device : str, optional
        Device used to fit and apply the calibrator. Default: ``'cuda:0'``.
    verbose : int, optional
        PyGDA logger verbosity. Default: ``0``.
    """

    def __init__(
        self,
        hid_dim=4,
        heads=8,
        prop=0.05,
        ensemble_w=(0.7, 0.15, 0.15),
        margin_reg=0.5,
        lr=0.01,
        lr_pre=0.01,
        weight_decay=5e-5,
        weight_decay_pre=5e-5,
        epoch=2000,
        pre_epoch=2000,
        patience=100,
        device='cuda:0',
        verbose=0,
    ):

        self.hid_dim = hid_dim
        self.heads = heads
        self.prop = prop
        self.ensemble_w = tuple(ensemble_w)
        self.margin_reg = margin_reg
        self.lr = lr
        self.lr_pre = lr_pre
        self.weight_decay = weight_decay
        self.weight_decay_pre = weight_decay_pre
        self.epoch = epoch
        self.pre_epoch = pre_epoch
        self.patience = patience
        self.device = device
        self.verbose = verbose
        self.model = None

    def init_model(self, in_dim, init_temp):
        """
        Initialize the nodewise calibrator.

        Parameters
        ----------
        in_dim : int
            Number of classes in the classifier scores.
        init_temp : torch.Tensor
            Fitted scalar temperature on the calibration device.

        Returns
        -------
        UGDACalBase
            Nodewise network initialized with the fitted temperature.
        """
        return UGDACalBase(in_dim, self.hid_dim, self.heads, init_temp, self.ensemble_w).to(init_temp)

    def process_graph(self, data, logits):
        """
        Convert the graph to symmetric, weighted edges and add self-loops.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph with ``edge_index`` and optional nonnegative ``edge_weight``.
        logits : torch.Tensor
            Classifier scores in graph node order.

        Returns
        -------
        tuple of torch.Tensor
            Edge indices and weights on the scores' device.
        """
        return _calibration_graph(data, logits)

    def forward_model(self, model, logits, edge_index, edge_weight, labels, node_index=None):
        """
        Compute the nodewise calibration objective.

        Parameters
        ----------
        model : UGDACalBase
            Nodewise network used to produce log-probabilities.
        logits : torch.Tensor
            Fixed classifier scores for all nodes.
        edge_index : torch.Tensor
            Symmetric graph edges with self-loops.
        edge_weight : torch.Tensor
            Weights of the graph edges.
        labels : torch.Tensor
            Ground-truth or pseudo-labels of the scored nodes.
        node_index : torch.Tensor or None, optional
            Nodes included in the loss. Default: ``None`` (all nodes).

        Returns
        -------
        torch.Tensor
            Cross-entropy plus the weighted confidence-margin loss.
        """
        scores = model(logits, edge_index, edge_weight, node_index)
        return F.cross_entropy(scores, labels) + self.margin_reg * _confidence_margin_loss(scores, labels)

    def fit(self, source_data, target_data, source_logits, target_logits, *, target_validation_labels=None):
        """
        Fit scalar and nodewise temperature calibration in sequence.

        Parameters
        ----------
        source_data : torch_geometric.data.Data
            Source graph with integer labels ``y`` and a Boolean ``val_mask``.
        target_data : torch_geometric.data.Data
            Target graph used for nodewise calibration.
        source_logits : torch.Tensor
            Fixed source classifier scores in source graph node order.
        target_logits : torch.Tensor
            Fixed target classifier scores in target graph node order.
        target_validation_labels : torch.Tensor or None, optional
            Target ground truth used for checkpoint selection only, in target
            graph node order. Default: ``None``.
            Use the same class encoding as the classifier scores.

        Returns
        -------
        UGDACal
            The fitted calibrator.

        Notes
        -----
        Use source validation nodes held out from classifier training.
        Their labels fit a scalar temperature, which ranks target nodes
        for pseudo-label training of the nodewise calibrator.

        By default, checkpoints minimize source validation loss in the first
        stage and target pseudo-label loss in the second. Pass
        ``target_validation_labels`` explicitly to select both checkpoints
        with target ground truth as in the released code.
        """
        source_logits = source_logits.detach().to(self.device)
        target_logits = target_logits.detach().to(self.device)
        source_mask = source_data.val_mask.to(device=self.device, dtype=torch.bool)
        source_val = source_logits[source_mask]
        source_labels = source_data.y.to(self.device)[source_mask]

        reference_labels = target_validation_labels
        if reference_labels is None:
            selection_logits, selection_labels = source_val, source_labels
        else:
            reference_labels = reference_labels.to(self.device)
            selection_logits, selection_labels = target_logits, reference_labels

        temperature = _TemperatureScaling().to(source_val)
        pre_optimizer = Adam(temperature.parameters(), lr=self.lr_pre, weight_decay=self.weight_decay_pre)
        _fit_calibrator(
            temperature,
            pre_optimizer,
            lambda: F.cross_entropy(temperature(source_val), source_labels),
            lambda: F.cross_entropy(temperature(selection_logits), selection_labels),
            self.pre_epoch,
            self.patience,
            self.verbose,
        )

        with torch.no_grad():
            confidence, pseudo_labels = temperature(target_logits).softmax(dim=1).max(dim=1)
            count = max(1, int(target_logits.size(0) * self.prop))
            selected = confidence.argsort()[-count:]

        graph = self.process_graph(target_data, target_logits)
        model = self.init_model(target_logits.size(1), temperature.temperature.to(target_logits))
        optimizer = Adam(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        target_loss = partial(self.forward_model, model, target_logits, *graph)
        training_loss = partial(target_loss, pseudo_labels[selected], selected)
        validation_loss = training_loss if reference_labels is None else partial(target_loss, reference_labels)
        self.model = _fit_calibrator(
            model,
            optimizer,
            training_loss,
            validation_loss,
            self.epoch,
            self.patience,
            self.verbose,
            require_positive=True,
        )
        return self

    @torch.no_grad()
    def predict(self, data, logits):
        """
        Calibrate classifier scores on a graph.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph with the same class encoding as the fitted calibrator.
        logits : torch.Tensor
            Fixed classifier scores in graph node order.

        Returns
        -------
        log_probs : torch.Tensor
            Calibrated log-probabilities, in graph node order.
        labels : torch.Tensor or None
            Graph labels when available.
        """
        logits = logits.to(self.model.temperature)
        graph = self.process_graph(data, logits)
        self.model.eval()
        labels = getattr(data, 'y', None)
        if labels is not None:
            labels = labels.to(logits.device)
        return self.model(logits, *graph), labels
