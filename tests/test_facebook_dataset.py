import numpy as np
import pytest
import scipy.io as sio
import torch

from pygda.datasets import FacebookDataset


FB_SCHOOLS = (
    'FB_Penn94', 'FB_Amherst41', 'FB_Cornell5', 'FB_Johns Hopkins55',
    'FB_Caltech36', 'FB_Brown11', 'FB_Yale4', 'FB_Texas80',
    'FB_Bingham82', 'FB_Duke14', 'FB_Princeton12', 'FB_WashU32',
    'FB_Brandeis99', 'FB_Carnegie49',
)


def _write_school(data_root, school, num_nodes, seed):
    """Write a synthetic FB100-style ``<school>.mat`` raw file."""
    rng = np.random.RandomState(seed)
    raw_dir = data_root / school / 'raw'
    raw_dir.mkdir(parents=True)

    # Undirected chain graph plus a few extra edges.
    A = np.zeros((num_nodes, num_nodes), dtype=np.int64)
    for i in range(num_nodes - 1):
        A[i, i + 1] = A[i + 1, i] = 1
    for _ in range(3):
        i, j = rng.randint(0, num_nodes, size=2)
        A[i, j] = A[j, i] = 1

    # 7-column metadata: column 0 is a categorical feature, column 1 the
    # (1-based) label, and columns 2-6 additional categorical features.
    local_info = np.empty((num_nodes, 7), dtype=np.int64)
    local_info[:, 0] = rng.randint(0, 3, size=num_nodes)
    local_info[:, 1] = rng.randint(1, 4, size=num_nodes)
    for col in range(2, 7):
        local_info[:, col] = rng.randint(0, 4, size=num_nodes)

    sio.savemat(
        str(raw_dir / '{}.mat'.format(school[3:])),
        {'A': A, 'local_info': local_info},
    )
    return num_nodes


@pytest.fixture
def fb_data_root(tmp_path):
    """Create the standard ``<root>/FB_*/raw/<school>.mat`` layout."""
    data_root = tmp_path / 'data'
    node_counts = {}
    for i, school in enumerate(FB_SCHOOLS):
        node_counts[school] = _write_school(data_root, school, 10 + 2 * i, seed=i)
    return data_root, node_counts


def _chdir_unrelated(tmp_path, monkeypatch):
    unrelated = tmp_path / 'unrelated'
    unrelated.mkdir(exist_ok=True)
    monkeypatch.chdir(unrelated)
    return unrelated


def test_facebook_dataset_loads_from_any_cwd(fb_data_root, tmp_path, monkeypatch):
    """Regression: sibling-school files must be resolved from the dataset
    root, not from the current working directory."""
    data_root, node_counts = fb_data_root
    unrelated_cwd = _chdir_unrelated(tmp_path, monkeypatch)

    dataset = FacebookDataset(
        root=str(data_root / 'FB_Cornell5'), name='FB_Cornell5')
    data = dataset[0]

    num_nodes = node_counts['FB_Cornell5']
    assert data.x.shape[0] == num_nodes
    assert data.x.shape[1] > 0
    assert data.x.dtype == torch.float
    assert data.edge_index.shape[0] == 2
    assert data.edge_index.shape[1] > 0
    assert data.y.shape[0] == num_nodes
    # metadata labels are 1-based, so y must be non-negative
    assert int(data.y.min()) >= 0
    assert int(data.y.max()) <= 2

    # train/val/test masks are disjoint and cover every node
    train, val, test = data.train_mask, data.val_mask, data.test_mask
    assert train.dtype == torch.bool
    assert val.dtype == torch.bool
    assert test.dtype == torch.bool
    assert train.shape[0] == num_nodes
    assert not bool((train & val).any())
    assert not bool((train & test).any())
    assert not bool((val & test).any())
    assert bool((train | val | test).all())

    # nothing was read from (or created under) the current working directory
    assert not (unrelated_cwd / 'data').exists()


def test_facebook_dataset_shared_feature_dimension(fb_data_root, tmp_path,
                                                   monkeypatch):
    """The cross-school one-hot vocabulary must give all schools the same
    feature dimensionality."""
    data_root, _ = fb_data_root
    _chdir_unrelated(tmp_path, monkeypatch)

    cornell = FacebookDataset(
        root=str(data_root / 'FB_Cornell5'), name='FB_Cornell5')[0]
    penn = FacebookDataset(
        root=str(data_root / 'FB_Penn94'), name='FB_Penn94')[0]

    assert cornell.x.shape[1] == penn.x.shape[1]
    assert cornell.x.shape[1] > 0
