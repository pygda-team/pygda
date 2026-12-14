import torch
import torch.nn.functional as F
from torch import nn

from .reverse_layer import GradReverse


class _DiffusionAggregator(nn.Module):
    def __init__(self, in_dim, out_dim, act, dropout):
        super().__init__()
        self.fc_local = nn.Linear(in_dim * 2, out_dim, bias=False)
        self.fc_global = nn.Linear(in_dim, out_dim, bias=False)
        self.act = act
        self.dropout = dropout

    def forward(self, x, neighbors, weights):
        weights = weights.reshape(x.size(0), -1)
        neighbors = neighbors.reshape(x.size(0), weights.size(1), x.size(1))
        if int(weights[0].sum().item()) == weights.size(1):
            out = self.fc_local(torch.cat((x, neighbors.mean(dim=1)), dim=1))
        else:
            out = self.fc_global((neighbors * weights.unsqueeze(-1)).sum(dim=1))
        return self.act(F.dropout(out, self.dropout, training=self.training))


class _GraphSAGE(nn.Module):
    def __init__(self, in_dim, hid_dim, num_neigh, act, dropout):
        super().__init__()
        self.num_neigh = num_neigh
        self.agg_layers = nn.Sequential(
            _DiffusionAggregator(in_dim, hid_dim[0], act, dropout),
            _DiffusionAggregator(hid_dim[0], hid_dim[1], act, dropout),
        )

    def forward(self, nodes, neighbors, weights, x):
        features = [x[nodes]]
        sampled_weights = []
        for fanout in self.num_neigh:
            if int(weights[0].sum().item()) == weights.size(1):
                fanout //= 4
            columns = torch.randperm(neighbors.size(1))[:fanout].to(neighbors.device)
            sampled_weights.append(weights[nodes][:, columns].reshape(-1))
            nodes = neighbors[nodes][:, columns].reshape(-1)
            features.append(x[nodes])
        for layer in self.agg_layers:
            features = [
                layer(features[i], features[i + 1], sampled_weights[i])
                for i in range(len(features) - 1)
            ]
        return features[0]


class _Predictor(nn.Module):
    def __init__(self, in_dim, num_classes, temperature):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes, bias=False)
        self.temperature = temperature

    def forward(self, x, reverse=False, coefficient=0.1):
        if reverse:
            x = GradReverse.apply(x, coefficient)
        return self.fc(F.normalize(x, dim=1)) / self.temperature


class _Discriminator(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.f_k = nn.Bilinear(hid_dim, hid_dim, 1)
        nn.init.xavier_uniform_(self.f_k.weight)
        nn.init.zeros_(self.f_k.bias)

    def forward(self, local, diffusion, corrupt_local, corrupt_diffusion):
        local_summary = local.mean(dim=0).sigmoid().expand_as(local)
        diffusion_summary = diffusion.mean(dim=0).sigmoid().expand_as(diffusion)
        return torch.cat(
            (
                self.f_k(diffusion, local_summary),
                self.f_k(local, diffusion_summary),
                self.f_k(corrupt_diffusion, local_summary),
                self.f_k(corrupt_local, diffusion_summary),
            )
        ).reshape(1, -1)


class _MVGRL(nn.Module):
    """Cross-view mutual information discriminator for the two graph views."""

    def __init__(self, hid_dim):
        super().__init__()
        self.disc = _Discriminator(hid_dim)

    def forward(self, local, diffusion, corrupt_local, corrupt_diffusion):
        return self.disc(local, diffusion, corrupt_local, corrupt_diffusion)


class GraphInfluBase(nn.Module):
    """
    Grasp the Key Takeaways from Source Domain for Few Shot Graph Domain Adaptation (WWW 2025).

    Parameters
    ----------
    in_dim : int
        Input node feature width. Default: required.
    hid_dim : tuple of int
        Widths of the two aggregation layers. Default: required.
    num_classes : int
        Number of label columns. Default: required.
    num_neigh : tuple of int, optional
        Sampling fanouts before the local-view reduction. Default: (20, 20).
    dropout : float, optional
        Aggregator dropout. Default: 0.5.
    act : callable, optional
        Aggregator activation. Default: torch.nn.functional.relu.
    temperature : float, optional
        Divisor for logits from the normalized embedding. Default: 20.0.
    cal_ssl : bool, optional
        Construct the contrastive discriminator. Default: True.
    """

    def __init__(
        self,
        in_dim,
        hid_dim,
        num_classes,
        num_neigh=(20, 20),
        dropout=0.5,
        act=F.relu,
        temperature=20.0,
        cal_ssl=True,
    ):
        super().__init__()
        self.emb_model = _GraphSAGE(in_dim, hid_dim, num_neigh, act, dropout)
        self.cly_model = _Predictor(2 * hid_dim[-1], num_classes, temperature)
        if cal_ssl:
            self.ssl_model = _MVGRL(hid_dim[-1])

    def encode(self, data, nodes, local_idx=None):
        """Concatenate sampled local and diffusion embeddings for the given nodes."""
        local = data.local_idx if local_idx is None else local_idx
        return torch.cat(
            (
                self.emb_model(nodes, local, data.local_weight, data.x),
                self.emb_model(nodes, data.diffusion_idx, data.diffusion_weight, data.x),
            ),
            dim=1,
        )

    def forward(self, data, nodes, weights=None):
        """
        Compute two-view embeddings, logits and optional classification loss.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Prepared graph with local and PPR neighbor tables and optional labels.
        nodes : torch.Tensor
            Node indices in graph order.
        weights : torch.Tensor or None, optional
            Source node loss weights in the order of nodes. Default: None.

        Returns
        -------
        tuple
            Concatenated embeddings, raw class logits and cross-entropy
            loss. The loss is None when labels are absent.

        Notes
        -----
        Source classification may use soft logic weights. Target few-shot
        classification uses uniform weights. Predictive sampling remains
        active in evaluation mode.
        """
        embeddings = self.encode(data, nodes)
        logits = self.cly_model(embeddings)
        loss = None
        if data.y is not None:
            labels = data.y[nodes].argmax(dim=1)
            if weights is None:
                loss = F.cross_entropy(logits, labels)
            else:
                one_hot = torch.zeros_like(logits).scatter_(1, labels.unsqueeze(1), 1)
                loss = (
                    -(weights.unsqueeze(1) * (one_hot * F.log_softmax(logits, dim=1))).sum(1).mean()
                )
        return embeddings, logits, loss

    def contrastive_loss(self, data, nodes, permutation):
        """Score real and feature-shuffled local and diffusion embeddings."""
        corrupt = data.x[permutation]
        local = self.emb_model(nodes, data.local_idx, data.local_weight, data.x)
        diffusion = self.emb_model(nodes, data.diffusion_idx, data.diffusion_weight, data.x)
        corrupt_local = self.emb_model(nodes, data.local_idx, data.local_weight, corrupt)
        corrupt_diffusion = self.emb_model(
            nodes, data.diffusion_idx, data.diffusion_weight, corrupt
        )
        logits = self.ssl_model(local, diffusion, corrupt_local, corrupt_diffusion)
        labels = torch.zeros_like(logits)
        labels[:, : 2 * nodes.numel()] = 1
        return F.binary_cross_entropy_with_logits(logits, labels)

    def entropy_loss(self, embeddings, coefficient):
        """Return the minimax entropy loss with reversed encoder gradients."""
        probabilities = self.cly_model(embeddings, reverse=True, coefficient=coefficient).softmax(
            dim=1
        )
        return (probabilities * (probabilities + 1e-5).log()).sum(dim=1).mean()
