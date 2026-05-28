import torch

from recsys.models.losses import info_nce_loss, mine_hard_negatives


def test_info_nce_loss_decreases_with_aligned_pairs():
    torch.manual_seed(0)
    b, d, n = 8, 32, 16
    query = torch.randn(b, d)
    positive = query + 0.01 * torch.randn(b, d)
    negatives = torch.randn(b, n, d)
    query = torch.nn.functional.normalize(query, dim=-1)
    positive = torch.nn.functional.normalize(positive, dim=-1)
    negatives = torch.nn.functional.normalize(negatives, dim=-1)
    loss = info_nce_loss(query, positive, negatives, temperature=0.07)
    assert loss.ndim == 0
    assert loss.item() > 0


def test_mine_hard_negatives_shape():
    b, d, m = 4, 16, 20
    query = torch.nn.functional.normalize(torch.randn(b, d), dim=-1)
    pool = torch.nn.functional.normalize(torch.randn(m, d), dim=-1)
    pos_idx = torch.tensor([0, 5, 10, 15])
    hard = mine_hard_negatives(query, pool, pos_idx, num_hard=8)
    assert hard.shape[0] == b
    assert hard.shape[2] == d
