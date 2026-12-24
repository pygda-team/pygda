import math
import time
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.utils import add_self_loops, coalesce, scatter, to_undirected

from ..utils import logger


class UGDACalBase(nn.Module):
    """
    UGDACal: Nodewise Calibrator for Unsupervised Graph Domain Adaptation (CIKM 2026).

    Parameters
    ----------
    in_dim : int
        Number of class scores per node.
    hid_dim : int
        Width of the attention projection.
    heads : int
        Number of temperature contributions.
    init_temp : torch.Tensor
        Scalar temperature fitted on the source validation scores.
    ensemble_w : tuple of float
        Weights of the temperature-scaled, original, and uniform predictions.
    negative_slope : float, optional
        Negative slope of the attention activation. Default: ``0.2``.
    """

    def __init__(self, in_dim, hid_dim, heads, init_temp, ensemble_w, negative_slope=0.2):
        super().__init__()

        self.temp_lin = nn.Linear(in_dim, heads, bias=False)
        self.att = nn.Linear(in_dim, hid_dim, bias=False)
        self.a = nn.Parameter(torch.zeros(2 * hid_dim, 1))
        self.temperature = nn.Parameter(init_temp.detach().clone())
        self.ensemble_w = ensemble_w
        self.negative_slope = negative_slope

    def nodewise_temperature_scale(self, logits, edge_index, edge_weight):
        """
        Compute one temperature per node from its weighted neighborhood.

        Parameters
        ----------
        logits : torch.Tensor
            Uncalibrated scores for every node in graph order.
        edge_index : torch.Tensor
            Edges of the symmetric graph with self-loops.
        edge_weight : torch.Tensor
            Nonnegative adjacency weights in edge order.

        Returns
        -------
        torch.Tensor
            Temperatures with shape ``[num_nodes, 1]``.
        """
        logits = F.normalize(logits, dim=1)
        contributions = self.temp_lin(logits)
        projected = self.att(logits)
        row, col = edge_index
        pairs = torch.cat((projected[row], projected[col]), dim=1)
        scores = F.leaky_relu((pairs @ self.a).squeeze(1), self.negative_slope)
        attention = scores.exp() * edge_weight
        row_sums = scatter(attention, row, dim=0, dim_size=logits.size(0), reduce='sum')
        attention = attention / row_sums[row]
        neighbors = scatter(
            attention.unsqueeze(1) * contributions[col],
            row,
            dim=0,
            dim_size=logits.size(0),
            reduce='sum',
        )
        return F.softplus(neighbors).mean(dim=1, keepdim=True) + self.temperature

    def forward(self, logits, edge_index, edge_weight, node_index=None):
        """
        Combine calibrated, original, and uniform predictions.

        Parameters
        ----------
        logits : torch.Tensor
            Uncalibrated scores with shape ``[num_nodes, num_classes]``.
        edge_index : torch.Tensor
            Edges of the symmetric graph with self-loops.
        edge_weight : torch.Tensor
            Nonnegative adjacency weights in edge order.
        node_index : torch.Tensor or None, optional
            Nodes whose output rows are requested. Default: ``None`` (all nodes).
            Temperature estimation uses the full graph in either case.

        Returns
        -------
        torch.Tensor
            Log-probabilities for the requested nodes.
        """
        temperature = self.nodewise_temperature_scale(logits, edge_index, edge_weight)
        if node_index is not None:
            logits, temperature = logits[node_index], temperature[node_index]

        calibrated_w, original_w, uniform_w = self.ensemble_w
        probabilities = calibrated_w * F.softmax(logits / temperature, dim=1)
        probabilities = probabilities + original_w * F.softmax(logits, dim=1)
        probabilities = probabilities + uniform_w / logits.size(1)
        return (probabilities + torch.finfo(probabilities.dtype).tiny).log()


class _TemperatureScaling(nn.Module):
    """Divide class scores by a learned scalar temperature."""

    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, logits):
        """Return temperature-scaled scores."""
        return logits / self.temperature


def _calibration_graph(data, logits):
    """Return the weighted edges of the author's symmetric adjacency plus identity."""
    edge_index = data.edge_index.to(logits.device)
    edge_weight = getattr(data, 'edge_weight', None)
    if edge_weight is None:
        edge_weight = logits.new_ones(edge_index.size(1))
    else:
        edge_weight = edge_weight.to(logits)

    num_nodes = logits.size(0)
    edge_index, edge_weight = coalesce(
        edge_index, edge_weight, num_nodes=num_nodes, reduce='sum',
    )
    edge_index, edge_weight = to_undirected(
        edge_index, edge_weight, num_nodes=num_nodes, reduce='max',
    )
    edge_index, edge_weight = add_self_loops(edge_index, edge_weight, num_nodes=num_nodes)
    return coalesce(edge_index, edge_weight, num_nodes=num_nodes, reduce='sum')


def _confidence_margin_loss(logits, labels):
    """Penalize confident errors and low confidence on correct predictions."""
    probabilities = logits.softmax(dim=1)
    correct = probabilities.argmax(dim=1) == labels
    confidence = probabilities.sort(dim=1, descending=True).values[:, 0]
    incorrect_loss = confidence[~correct].sum() / labels.size(0)
    correct_loss = (1 - confidence[correct]).sum() / labels.size(0)
    return incorrect_loss + correct_loss


def _fit_calibrator(model, optimizer, training_loss, validation_loss,
                    epoch, patience, verbose, require_positive=False):
    """Optimize a calibration stage and restore its lowest-loss checkpoint."""
    best_loss = math.inf
    best_state = None
    stale_epochs = 0
    started = time.perf_counter()
    for step in range(epoch):
        model.train()
        optimizer.zero_grad()
        loss = training_loss()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            score = validation_loss().item()
            if math.isfinite(score) and score <= best_loss and (
                not require_positive or model.temperature.item() > 0
            ):
                best_loss = score
                best_state = deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1

        if verbose:
            logger(epoch=step, loss=loss.item(), time=time.perf_counter() - started, verbose=verbose)

        if stale_epochs >= patience:
            break

    
    model.load_state_dict(best_state)
    return model
