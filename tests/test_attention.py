import torch

from wan.modules import attention


def test_sdpa_scaling(monkeypatch):
    monkeypatch.setattr(attention, 'FLASH_ATTN_2_AVAILABLE', False)
    monkeypatch.setattr(attention, 'FLASH_ATTN_3_AVAILABLE', False)
    query = torch.tensor([[[[1., 0.]]]])
    key = value = torch.eye(2).reshape(1, 2, 1, 2)
    result = attention.attention(
        query, key, value, q_scale=2., softmax_scale=0.25, dtype=torch.float32)
    expected = torch.tensor([[[[0.5, 0.]]]]).softmax(dim=-1)
    torch.testing.assert_close(result, expected)
