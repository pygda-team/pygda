import math
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import GATConv

from .reverse_layer import GradReverse


class _Encoding(NamedTuple):
    shared: torch.Tensor
    private: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor
    reconstructed: torch.Tensor
    logits: torch.Tensor


def _sample(mu, logvar):
    """Sample a latent code using the encoder's log variance."""
    std = (0.5 * logvar).exp()
    return mu + torch.randn_like(std) * std


class _SharedEncoder(nn.Module):
    """Estimate the shared Gaussian posterior using graph attention."""

    def __init__(self, in_dim, hid_dim, latent_dim, heads, dropout):
        super().__init__()
        self.conv1 = GATConv(in_dim, hid_dim, heads=heads)
        self.conv_mu = GATConv(hid_dim * heads, latent_dim, concat=False)
        self.conv_logvar = GATConv(hid_dim * heads, latent_dim, concat=False)
        self.dropout = dropout

    def forward(self, x, edge_index):
        hidden = F.elu(self.conv1(x, edge_index))
        hidden = F.dropout(hidden, self.dropout, self.training)
        return self.conv_mu(hidden, edge_index), self.conv_logvar(hidden, edge_index)


class _PrivateEncoder(nn.Module):
    """Estimate the private Gaussian posterior from node features."""

    def __init__(self, in_dim, hid_dim, latent_dim, dropout):
        super().__init__()
        self.conv1 = nn.Linear(in_dim, hid_dim)
        self.conv_mu = nn.Linear(hid_dim, latent_dim)
        self.conv_logvar = nn.Linear(hid_dim, latent_dim)
        self.dropout = dropout

    def forward(self, x):
        hidden = F.relu(self.conv1(x))
        hidden = F.dropout(hidden, self.dropout, self.training)
        return self.conv_mu(hidden), self.conv_logvar(hidden)


class _EqualLinear(nn.Module):
    """Equalized linear projection used by the style mapping network."""

    def __init__(self, width):
        super().__init__()
        multiplier = 0.01
        self.weight = nn.Parameter(torch.randn(width, width) / multiplier)
        self.scale = multiplier / math.sqrt(width)

    def forward(self, x):
        return F.leaky_relu(F.linear(x, self.weight * self.scale), 0.2)


class _Style(nn.Module):
    """Map private node codes to one graph-level style vector."""

    def __init__(self, width):
        super().__init__()
        self.layers = nn.ModuleList([_EqualLinear(width) for _ in range(4)])

    def forward(self, x):
        x = x * torch.rsqrt(x.square().mean(dim=1, keepdim=True) + 1e-8)
        for index, layer in enumerate(self.layers):
            if index:
                x = F.dropout(x, 0.4, self.training)
            x = layer(x)
        return x.mean(dim=0)


class _AdaIN(nn.Module):
    """Normalize each channel over nodes and apply the other graph's style."""

    def __init__(self, width, style_dim):
        super().__init__()
        self.scale = nn.Linear(style_dim, width)
        self.shift = nn.Linear(style_dim, width)

    def forward(self, x, style):
        normalized = (x - x.mean(dim=0)) / (x.std(dim=0) + 1e-8)
        return self.scale(style) * normalized + self.shift(style)


class _Generator(nn.Module):
    """Generate transitional node embeddings using two style transfers."""

    def __init__(self, latent_dim):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, 128)
        self.fc2 = nn.Linear(128, latent_dim)
        self.adain1 = _AdaIN(128, latent_dim)
        self.adain2 = _AdaIN(latent_dim, latent_dim)

    def forward(self, x, style):
        x = F.dropout(F.leaky_relu(self.fc1(x), 0.2), 0.1, self.training)
        x = self.adain1(x, style)
        x = F.dropout(F.leaky_relu(self.fc2(x), 0.2), 0.1, self.training)
        return self.adain2(x, style)


class _Discriminator(nn.Module):
    """Classify original and transitional nodes with gradient reversal."""

    def __init__(self, latent_dim):
        super().__init__()
        self.gc1 = GATConv(latent_dim, 16)
        self.gc2 = GATConv(16, 2)

    def forward(self, x, edge_index, alpha):
        x = GradReverse.apply(x, alpha)
        x = F.leaky_relu(self.gc1(x, edge_index), 0.2)
        return self.gc2(F.dropout(x, 0.6, self.training), edge_index)


class GAGTBase(nn.Module):
    """
    Gradual Adversarial Graph Transfer: Stabilizing Alignment with Dual
    Transitional Domains (CIKM 2026).

    Parameters
    ----------
    in_dim : int
        Input feature dimension.
    hid_dim : int
        Hidden width per shared attention head and in the private encoder.
    num_classes : int
        Number of node classes.
    latent_dim : int, optional
        Width of each shared or private latent code. Default: ``64``.
    heads : int, optional
        Number of heads in the first graph attention layer. Default: ``2``.
    dropout : float, optional
        Dropout probability in the two encoders. Default: ``0.3``.

    Notes
    -----
    The two generators retain their initial weights during training. Gradients
    through their outputs still reach the encoders and style networks.
    """

    def __init__(self, in_dim, hid_dim, num_classes, latent_dim=64, heads=2, dropout=0.3):
        super().__init__()
        self.shared_encoder = _SharedEncoder(in_dim, hid_dim, latent_dim, heads, dropout)
        self.private_encoder = _PrivateEncoder(in_dim, hid_dim, latent_dim, dropout)
        self.decoder = nn.Sequential(
            nn.Linear(2 * latent_dim, 4 * latent_dim),
            nn.ReLU(),
            nn.Linear(4 * latent_dim, in_dim),
        )
        self.style_s = _Style(latent_dim)
        self.style_t = _Style(latent_dim)
        self.generator_s = _Generator(latent_dim).requires_grad_(False)
        self.generator_t = _Generator(latent_dim).requires_grad_(False)
        self.discriminator = _Discriminator(latent_dim)
        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(self, data):
        """
        Encode a graph and classify its nodes.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Node features and the original edge index.

        Returns
        -------
        tuple or torch.Tensor
            Training returns shared and private samples, concatenated posterior
            means and log variances, reconstructed features, and class logits.
            Evaluation returns class logits from the shared posterior mean.
        """
        shared_mu, shared_logvar = self.shared_encoder(data.x, data.edge_index)
        if not self.training:
            return self.classifier(shared_mu)

        private_mu, private_logvar = self.private_encoder(data.x)
        shared = _sample(shared_mu, shared_logvar)
        private = _sample(private_mu, private_logvar)
        reconstructed = self.decoder(torch.cat((shared, private), dim=1))
        return _Encoding(
            shared, private,
            torch.cat((shared_mu, private_mu), dim=1),
            torch.cat((shared_logvar, private_logvar), dim=1),
            reconstructed, self.classifier(shared),
        )

    def domain_loss(self, source, target, source_edges, target_edges, alpha):
        """Discriminate both original domains and their two transitional graphs."""
        # The release re-encodes and samples both reconstructions before style
        # dropout. Preserve these random draws without keeping an unused graph.
        with torch.no_grad():
            source_posterior = self.shared_encoder(source.reconstructed, source_edges)
            target_posterior = self.shared_encoder(target.reconstructed, target_edges)
            _sample(*source_posterior)
            _sample(*target_posterior)

        style_s = self.style_s(source.private)
        style_t = self.style_t(target.private)
        transition_s = self.generator_s(source.shared, style_t)
        transition_t = self.generator_t(target.shared, style_s)

        labels_s = source.shared.new_zeros(len(source.shared), dtype=torch.long)
        labels_t = target.shared.new_ones(len(target.shared), dtype=torch.long)
        source_loss = F.cross_entropy(self.discriminator(source.shared, source_edges, alpha), labels_s)
        source_loss += F.cross_entropy(self.discriminator(transition_s, source_edges, alpha), labels_s)
        target_loss = F.cross_entropy(self.discriminator(target.shared, target_edges, alpha), labels_t)
        target_loss += F.cross_entropy(self.discriminator(transition_t, target_edges, alpha), labels_t)
        return source_loss + target_loss


def _draw_non_edges(rng, num_nodes, forbidden, count):
    """Advance the split RNG as in the reference test and validation draws."""
    # Each accepted pair excludes its reverse. Dense graphs can exhaust the pool.
    if len(forbidden) + 2 * count > num_nodes * (num_nodes - 1):
        paired = sum((j, i) in forbidden for i, j in forbidden) // 2
        count = min(count, num_nodes * (num_nodes - 1) // 2 - paired)

    sampled = set()
    while len(sampled) < count:
        i, j = rng.randint(num_nodes), rng.randint(num_nodes)
        if i != j and (i, j) not in forbidden:
            sampled.add((min(i, j), max(i, j)))


def _reconstruction_targets(edge_index, num_nodes, rng, device):
    """Build the split adjacency and the release's BCE normalization constants."""
    row, col = edge_index.cpu().numpy()
    # Match the row-major nonzeros of the original dense adjacency, excluding loops.
    edges = np.unique(row[row != col] * num_nodes + col[row != col])
    row, col = np.divmod(edges, num_nodes)
    upper = row < col
    pairs = np.column_stack((row[upper], col[upper]))
    order = rng.permutation(len(pairs))
    num_val, num_test = len(pairs) // 20, len(pairs) // 10
    held_out = num_val + num_test
    train = pairs[order[held_out:]]

    # These samples are discarded by GAGT, but affect the next domain's split.
    _draw_non_edges(rng, num_nodes, set(zip(row, col)), num_test)
    validation_pool = np.concatenate((train, pairs[order[:num_val]]))
    blocked = {tuple(pair) for pair in validation_pool}
    blocked.update((j, i) for i, j in validation_pool)
    _draw_non_edges(rng, num_nodes, blocked, num_val)

    positives = 2 * len(train)
   
    labels = torch.eye(num_nodes, device=device)
    src, dst = torch.as_tensor(train.T, device=device)
    labels[src, dst] = labels[dst, src] = 1
    negatives = num_nodes ** 2 - positives
    norm = num_nodes ** 2 / (2 * negatives)
    pos_weight = labels.new_tensor(negatives / positives)
    return labels, norm, pos_weight


def _adjacency_loss(encoded, targets):
    """Combine weighted inner-product reconstruction and the GAGT KL term."""
    labels, norm, pos_weight = targets
    z = torch.cat((encoded.shared, encoded.private), dim=1)
    reconstruction = F.binary_cross_entropy_with_logits(z @ z.t(), labels, pos_weight=pos_weight)
    mu, logvar = encoded.mu, encoded.logvar
    divergence = (1 + 2 * logvar - mu.square() - logvar.exp().square()).sum(dim=1)
    return norm * reconstruction - 0.5 / z.size(0) * divergence.mean()


def _feature_loss(reconstructed, features, gamma):
    """Penalize each node's reconstruction error beyond the tolerance."""
    distance = torch.norm(reconstructed - features, p=2, dim=1)
    return (distance - gamma).clamp_min(0).mean()


def _contrastive_loss(features, encoded, decoder, generator, num_shuffles, shuffle_batch_size, temperature):
    """Average InfoNCE over groups of private-code permutations."""
    original = F.normalize(features, dim=1)
    positive = F.normalize(encoded.reconstructed.detach(), dim=1)
    positive_score = (original * positive).sum(dim=1) / temperature
    labels = torch.zeros(len(features), dtype=torch.long, device=features.device)

    def negative_score(shared, private, permutation):
        mixed = torch.cat((shared, private[permutation]), dim=1)
        reconstructed = F.normalize(decoder(mixed), dim=1)
        return (original * reconstructed).sum(dim=1) / temperature

    losses = []
    for start in range(0, num_shuffles, shuffle_batch_size):
        scores = [positive_score]
        for _ in range(min(shuffle_batch_size, num_shuffles - start)):
            permutation = torch.randperm(len(features), device=features.device, generator=generator)
            # Recompute the wide negative features in backward, using the same permutation.
            score = checkpoint(
                negative_score, encoded.shared, encoded.private, permutation,
                use_reentrant=False, preserve_rng_state=False,
            )
            scores.append(score)
        logits = torch.stack(scores, dim=1)
        losses.append(F.cross_entropy(logits, labels, reduction='none').mean())
    return torch.stack(losses).mean()


def _target_entropy(logits):
    """Return the mean target entropy with the reference probability floor."""
    probabilities = logits.softmax(dim=1).clamp(1e-9, 1.0)
    return -(probabilities * probabilities.log()).sum(dim=1).mean()
