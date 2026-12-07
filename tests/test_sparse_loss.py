import copy

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from labkit.train import decision_loss


@pytest.mark.parametrize("denominator", [None, 25])
def test_sparse_projection_matches_full_causal_loss_and_gradients(denominator):
    torch.manual_seed(21)
    cfg = transformers.Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=48,
                                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                  head_dim=8, attention_dropout=0.0)
    full = transformers.Qwen3ForCausalLM(cfg).eval()
    sparse = copy.deepcopy(full)
    ids = torch.tensor([[1, 5, 8, 12, 14, 19, 2, 0], [1, 7, 11, 16, 2, 0, 0, 0]])
    labels = torch.tensor([[-100, -100, -100, -100, 14, 19, 2, -100],
                           [-100, -100, 11, 16, 2, -100, -100, -100]])
    inputs = {"input_ids": ids, "attention_mask": ids.ne(0).long(), "labels": labels}
    kwargs = {"num_items_in_batch": denominator} if denominator else {}
    expected = full(**inputs, **kwargs).loss
    actual, _ = decision_loss(sparse, inputs, denominator)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    expected.backward()
    actual.backward()
    for original, reduced in zip(full.parameters(), sparse.parameters()):
        if original.grad is not None:
            torch.testing.assert_close(reduced.grad, original.grad, atol=1e-6, rtol=1e-5)
