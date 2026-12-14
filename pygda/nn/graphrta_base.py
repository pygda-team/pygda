import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn.inits import glorot

from .gnn_base import GNNBase
from .reverse_layer import GradReverse


class _MaskedLinear(nn.Module):
    """Apply both masks to an existing bias-free GCN projection."""

    def __init__(self, linear):
        super().__init__()
        self.weight_mask_train = nn.Parameter(torch.ones_like(linear.weight))
        self.register_buffer('weight_mask_fixed', torch.ones_like(linear.weight))
        self.weight_orig_weight = linear.weight

    @property
    def weight(self):
        return self.weight_mask_train * self.weight_mask_fixed * self.weight_orig_weight

    @torch.no_grad()
    def reset_parameters(self):
        glorot(self.weight_orig_weight)
        self.weight_mask_train.fill_(1)
        self.weight_mask_fixed.fill_(1)

    def forward(self, x):
        return F.linear(x, self.weight)


class GraphRTABase(GNNBase):
    """
    Towards Unsupervised Open-Set Graph Domain Adaptation via Dual Reprogramming (NeurIPS 2025).

    Parameters
    ----------
    in_dim : int
        Input node feature width. Default: required.
    hid_dim : int
        Width of each GCN encoder layer. Default: required.
    num_classes : int
        Number of known classes. Default: required.
    num_layers : int, optional
        Number of encoder layers before the GCN classifier. Default: 2.
    dropout : float, optional
        Dropout probability after each encoder layer. Default: 0.5.
    adv_dim : int, optional
        Hidden width of the three-way domain discriminator. Default: 40.

    Notes
    -----
    The encoder and known-class classifier use masked weights. The extra
    unknown-class head and the domain discriminator are dense.
    """

    def __init__(self, in_dim, hid_dim, num_classes, num_layers=2, dropout=0.5, adv_dim=40):
        super().__init__(in_dim, hid_dim, num_classes, num_layers=num_layers, dropout=dropout)
        self.dummy_cls = nn.Linear(hid_dim, 1)
        self.domain_model = nn.Sequential(
            nn.Linear(hid_dim, adv_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(adv_dim, 3),
        )
        for layer in (*self.convs, self.cls):
            layer.lin = _MaskedLinear(layer.lin)

    def forward(self, x, edge_index, edge_weight=None, open_set=False):
        """
        Score nodes with the known-class or open-set classifier.

        Parameters
        ----------
        x : torch.Tensor
            Node features.
        edge_index : torch.Tensor
            Graph connectivity in COO format.
        edge_weight : torch.Tensor or None, optional
            Edge weights used by the encoder and known-class head. Default: None.
        open_set : bool, optional
            Include the unknown-class logit. Default: False.

        Returns
        -------
        torch.Tensor
            Known-class log probabilities by default. In open-set mode,
            returns raw logits with the unknown class in the last column.
        """
        embedding = self.feat_bottleneck(x, edge_index, edge_weight)
        logits = self.feat_classifier(embedding, edge_index, edge_weight)
        if open_set:
            return torch.cat((logits, self.dummy_cls(embedding)), dim=1)
        return F.log_softmax(logits, dim=1)

    def feat_bottleneck(self, x, edge_index, edge_weight=None):
        """Apply the released encoder, including activation and dropout after its last layer."""
        for conv in self.convs:
            x = F.dropout(
                F.relu(conv(x, edge_index, edge_weight)), p=self.dropout, training=self.training
            )
        return x

    def domain_classifier(self, embedding, alpha):
        """Return source, target-known and target-unknown logits through gradient reversal."""
        return self.domain_model(GradReverse.apply(embedding, alpha))

    @property
    def _masks(self):
        return tuple(layer.lin for layer in (*self.convs, self.cls))

    @torch.no_grad()
    def _perturb_masks(self):
        """Apply the author's initial mask noise in GCN construction order."""
        for mask in self._masks:
            learned = mask.weight_mask_train
            perturbation = ((2 * torch.rand(learned.shape) - 1) * 1e-5).to(learned.device)
            learned.add_(perturbation * learned)

    @torch.no_grad()
    def _add_mask_subgradient(self, strength):
        """Add the L1 subgradient to the trainable masks before the Adam step."""
        for mask in self._masks:
            learned = mask.weight_mask_train
            learned.grad.add_(strength * learned.sign())

    @torch.no_grad()
    def _pruning_masks(self, fraction):
        """Threshold nonzero mask-gradient magnitudes jointly across GCN layers."""
        magnitudes = [mask.weight_mask_train.grad.abs() for mask in self._masks]
        nonzero = torch.cat([gradient[gradient > 0] for gradient in magnitudes])
        if not nonzero.numel():
            return tuple(mask.weight_mask_fixed.clone() for mask in self._masks)
        threshold = nonzero.sort().values[int(nonzero.numel() * fraction)]
        return tuple(gradient > threshold for gradient in magnitudes)

    @torch.no_grad()
    def _apply_masks(self, masks):
        """Set binary support on both mask factors after rewinding weights."""
        for mask, support in zip(self._masks, masks):
            mask.weight_mask_train.copy_(support)
            mask.weight_mask_fixed.copy_(support)

    def _freeze_masks(self):
        """Keep the selected support fixed during graph reprogramming."""
        for mask in self._masks:
            mask.weight_mask_train.requires_grad_(False)
