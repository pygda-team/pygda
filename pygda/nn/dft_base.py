import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import Linear, MessagePassing
from torch_geometric.utils import scatter, softmax

from .attention import Attention


class _DecorrelatedConv(MessagePassing):
    def __init__(self, in_dim, out_dim, lambda1, lambda2, gamma):
        super().__init__(aggr='add')
        self.lin = Linear(in_dim, out_dim, bias=False, weight_initializer='glorot')
        self.lin.reset_parameters()
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.propagation_scale = gamma * lambda1
        self.decorrelation_scale = gamma * lambda2

    def forward(self, x, edge_index, edge_weight):
        """Apply the decorrelated update with the supplied adjacency weights."""
        x = self.lin(x)
        residual = (1 - self.propagation_scale + self.decorrelation_scale) * x
        neighbors = self.propagate(edge_index, x=x, edge_weight=edge_weight)
        correlation = self.decorrelation_scale * x @ (x.T @ x)
        return residual + self.propagation_scale * neighbors - correlation + self.bias

    def message(self, x_j, edge_weight):
        return edge_weight.view(-1, 1) * x_j


class _DecorrelatedEncoder(nn.Module):
    def __init__(
        self,
        in_dim,
        hid_dim,
        encoder_dim,
        num_layers,
        dropout,
        lambda1,
        lambda2,
        gamma,
        with_bn,
        f_norm,
    ):
        super().__init__()
        self.dropout = dropout
        self.f_norm = f_norm
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        widths = [in_dim] + [hid_dim] * (num_layers - 1) + [encoder_dim]
        for index, (in_channels, out_channels) in enumerate(zip(widths, widths[1:])):
            self.convs.append(_DecorrelatedConv(in_channels, out_channels, lambda1, lambda2, gamma))
            if index < num_layers - 1:
                norm = nn.BatchNorm1d(out_channels) if with_bn else nn.Identity()
                self.norms.append(norm)

    def forward(self, x, edge_index, edge_weight):
        """Encode one graph view using the shared propagation layers."""
        for index, norm in enumerate(self.norms):
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = norm(self.convs[index](x, edge_index, edge_weight))
            if self.f_norm:
                x = F.normalize(x, p=2, dim=0)
            x = x.relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.convs[-1](x, edge_index, edge_weight)


class _SparseAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale = width**-0.5
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def forward(self, x, edge_index):
        """Attend from each COO row to the columns stored in that row."""
        row, col = edge_index
        q, k, v = self.q_proj(x) * self.scale, self.k_proj(x), self.v_proj(x)
        scores = (q[row] * k[col]).sum(dim=1)
        weights = softmax(scores, row, num_nodes=x.size(0))
        out = scatter(weights.unsqueeze(1) * v[col], row, dim=0, dim_size=x.size(0), reduce='sum')
        return self.out_proj(out)


class _TransformerLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attention = _SparseAttention(width)
        self.attention_norm = nn.BatchNorm1d(width)
        self.ffn_norm = nn.BatchNorm1d(width)
        self.expand = nn.Linear(width, 2 * width)
        self.project = nn.Linear(2 * width, width)

    def forward(self, x, edge_index):
        """Apply the attention and feed-forward residual blocks."""
        x = self.attention_norm(x + self.attention(x, edge_index))
        return self.ffn_norm(x + self.project(self.expand(x).relu()))


def _prediction_head(in_dim, out_dim):
    """Build the three-layer prediction head used in the reference."""
    return nn.Sequential(
        nn.Linear(in_dim, in_dim // 2),
        nn.ReLU(),
        nn.Linear(in_dim // 2, in_dim // 4),
        nn.ReLU(),
        nn.Linear(in_dim // 4, out_dim),
    )


class _GraphTransformer(nn.Module):
    def __init__(self, width, pos_enc_size):
        super().__init__()
        # These OGB 1.3.6 tables and the predictor enter the reference weight penalty.
        self.atom_embeddings = nn.ModuleList()
        for cardinality in (119, 5, 12, 12, 10, 6, 6, 2, 2):
            embedding = nn.Embedding(cardinality, width)
            nn.init.xavier_uniform_(embedding.weight)
            self.atom_embeddings.append(embedding)
        self.pos_linear = nn.Linear(pos_enc_size, width)
        self.layers = nn.ModuleList(_TransformerLayer(width) for _ in range(4))
        self.predictor = _prediction_head(width, width)

    def forward(self, x, edge_index, pos_enc):
        """Add the Laplacian positions and refine the node embeddings."""
        x = x + self.pos_linear(pos_enc)
        for layer in self.layers:
            x = layer(x, edge_index)
        return x


class DFTBase(nn.Module):
    """
    Enhancing Node-Level Graph Domain Adaptation by Alleviating Local Dependency (KDD 2026).

    Parameters
    ----------
    in_dim : int
        Shared input feature width. Default: required.
    hid_dim : int
        Hidden width of the decorrelated propagation layers. Default: required.
    num_classes : int
        Number of shared classes. Default: required.
    num_layers : int, optional
        Number of decorrelated propagation layers. Default: 3.
    dropout : float, optional
        Feature dropout before each propagation layer. Default: 0.5.
    encoder_dim : int, optional
        Width of the final propagation layer and graph Transformer. Default: 128.
    lambda1 : float, optional
        Neighbor propagation coefficient. Default: 100.
    lambda2 : float, optional
        Decorrelation coefficient. Default: 0.001.
    gamma : float, optional
        Step size of a decorrelated update. Default: 0.01.
    with_bn : bool, optional
        Apply batch normalization in the hidden propagation layers. Default: True.
    f_norm : bool, optional
        Normalize each hidden feature across nodes before ReLU. Default: False.
    pos_enc_size : int, optional
        Width of each node's Laplacian position. Default: 2.

    Notes
    -----
    The released training script uses a propagation hidden width of 64
    and a four-layer, single-head graph Transformer.
    """

    def __init__(
        self,
        in_dim,
        hid_dim,
        num_classes,
        num_layers=3,
        dropout=0.5,
        encoder_dim=128,
        lambda1=100,
        lambda2=0.001,
        gamma=0.01,
        with_bn=True,
        f_norm=False,
        pos_enc_size=2,
    ):
        super().__init__()
        self.encoder = _DecorrelatedEncoder(
            in_dim,
            hid_dim,
            encoder_dim,
            num_layers,
            dropout,
            lambda1,
            lambda2,
            gamma,
            with_bn,
            f_norm,
        )
        self.classifier = _prediction_head(encoder_dim, num_classes)
        self.critic = nn.Sequential(nn.Linear(encoder_dim, 1), nn.Sigmoid())
        self.transformer = _GraphTransformer(encoder_dim, pos_enc_size)
        self.attention = Attention(encoder_dim)

    def _adaptation_modules(self):
        """Return the modules in the reference adaptation optimizer order."""
        return self.encoder, self.transformer, self.classifier, self.attention

    def encode(self, data):
        """
        Fuse the local and PPMI views and refine their node embeddings.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph prepared by DFT.process_graph with both edge views and positions.

        Returns
        -------
        torch.Tensor
            Refined node embeddings of shape [num_nodes, encoder_dim].
        """
        local = self.encoder(data.x, data.local_edge_index, data.local_edge_weight)
        ppmi = self.encoder(data.x, data.ppmi_edge_index, data.ppmi_edge_attr)
        return self.transformer(self.attention([local, ppmi]), data.edge_index, data.pos_enc)

    def forward(self, data):
        """
        Compute class logits and embeddings for a prepared graph.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph prepared by DFT.process_graph.

        Returns
        -------
        logits : torch.Tensor
            Raw class scores of shape [num_nodes, num_classes].
        embeddings : torch.Tensor
            Refined features of shape [num_nodes, encoder_dim].

        Notes
        -----
        Both domains share this forward path. The training loop applies the
        separate domain critic to the embeddings.
        """
        embeddings = self.encode(data)
        return self.classifier(embeddings), embeddings
