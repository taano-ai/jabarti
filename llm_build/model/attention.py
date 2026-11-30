import torch
import torch.nn as nn
from config import MyConfig

class CausalSelfAttention(nn.Module):
    """Single-head causal attention: x -> q,k,v -> scores -> mask -> softmax -> mix v."""

    def __init__(self, config: MyConfig):
        super().__init__()

        self.d_model = config.d_model
        self.max_seq_len = config.max_seq_len
        self.heads = config.n_heads
        # 3 learned matrices shared by all tokens (your q_w, k_w, v_w).
        # bias=False: attention projections usually have none.
        self.Wq = nn.Linear(self.d_model, self.d_model, bias=False)  # what each token looks for
        self.Wk = nn.Linear(self.d_model, self.d_model, bias=False)  # what each token offers
        self.Wv = nn.Linear(self.d_model, self.d_model, bias=False)  # content each token hands over
        self.Wo = nn.Linear(self.d_model, self.d_model)

        mask = torch.triu(torch.ones(self.max_seq_len, self.max_seq_len),diagonal=1).bool()
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x, use_cache=False, past=None):
        # Case study: batch=1, d_model=c=8, heads=2, d_k=4
        # First call:  x = (1, 5, 8)  (5 prompt tokens, no past)
        # Later call:  x = (1, 1, 8)  (1 new token), past = k, v of (1, 2, 5, 4)
        b, t, c = x.shape                  # first: (1, 5, 8) | later: (1, 1, 8)
        d_k = c // self.heads              # 8 // 2 = 4

        # STEP 1: q, k, v for the new tokens only
        # (1, t, 8) -> reshape (1, t, 2, 4) -> transpose (1, 2, t, 4)
        q = self.Wq(x).reshape(b, t, self.heads, d_k).transpose(1, 2)   # first: (1, 2, 5, 4) | later: (1, 2, 1, 4)
        k = self.Wk(x).reshape(b, t, self.heads, d_k).transpose(1, 2)   # same shape as q
        v = self.Wv(x).reshape(b, t, self.heads, d_k).transpose(1, 2)   # same shape as q

        # STEP 2: cached and total token counts
        past_len = 0 if past is None else past[0].shape[2]   # first: 0 | later: 5
        total_len = past_len + t                              # first: 5 | later: 6

        # STEP 3: glue old keys/values in front of the new ones (tokens = dim 2)
        if past is not None:
            k_old, v_old = past                               # each (1, 2, 5, 4)
            k = torch.cat([k_old, k], dim=2)                  # (1, 2, 5, 4) + (1, 2, 1, 4) -> (1, 2, 6, 4)
            v = torch.cat([v_old, v], dim=2)                  # (1, 2, 6, 4)
        new_cache = (k, v)                                    # first: (1, 2, 5, 4) | later: (1, 2, 6, 4)

        # STEP 4: new q against ALL keys
        # q (1, 2, t, 4) @ k.T (1, 2, 4, total_len)
        scores = q @ k.transpose(-2, -1) / d_k ** 0.5         # first: (1, 2, 5, 5) | later: (1, 2, 1, 6)

        # STEP 5: mask rows of the new tokens only -> (t, total_len), broadcast over b and heads
        mask = self.mask[past_len:total_len, :total_len]      # first: mask[0:5, :5] = (5, 5) | later: mask[5:6, :6] = (1, 6)
        scores = scores.masked_fill(mask, float("-inf"))      # shape unchanged

        # STEP 6: softmax, mix values, merge heads, final projection
        weights = torch.softmax(scores, dim=-1)               # first: (1, 2, 5, 5) | later: (1, 2, 1, 6)
        out = weights @ v                                     # (1, 2, t, 6 or 5) @ (1, 2, total_len, 4) -> (1, 2, t, 4)
        out = out.transpose(1, 2).reshape(b, t, c)            # (1, t, 2, 4) -> (1, t, 8)
        out = self.Wo(out)                                    # (1, t, 8)

        return (out, new_cache) if use_cache else out