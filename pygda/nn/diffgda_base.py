from .a2gnn_base import A2GNNBase


class DiffGDABase(A2GNNBase):
    """
    Learning Structure-Semantic Evolution Trajectories for Graph Domain Adaptation (ICLR 2026).

    Parameters
    ----------
    in_dim : int
        Input feature width. Default: required.
    hid_dim : int
        Hidden feature width. Default: required.
    num_classes : int
        Number of output classes. Default: required.
    num_layers : int, optional
        Number of bottleneck layers. Default: 1.
    adv : bool, optional
        Add a domain discriminator with gradient reversal. Default: False.
    dropout : float, optional
        Dropout probability after each bottleneck layer. Default: 0.1.
    act : callable, optional
        Bottleneck activation. Default: torch.nn.functional.relu.
    mode : str, optional
        Classifier readout (node or graph). Default: 'node'.
    **kwargs : dict, optional
        Additional A2GNNBase arguments. Default: empty.

    Notes
    -----
    The released DiffGDA classifier has the same architecture and initialization
    order as A2GNNBase. Its forward pass is used after each diffusion round.
    """

    def forward(self, data, prop_nums):
        """
        Compute raw class scores for one domain.

        Parameters
        ----------
        data : torch_geometric.data.Data
            Graph with features and edges. Graph readout also needs batch IDs.
        prop_nums : int
            Number of bottleneck propagation steps for this domain.

        Returns
        -------
        torch.Tensor
            Node or graph logits. Node classification uses one propagation step
            after the bottleneck.
        """
        return super().forward(data, prop_nums)
