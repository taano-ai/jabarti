import torch

def multi_head_attention(x, w_q, w_k, w_v, w_o, num_heads=2, use_cache=False, past=None):
    b, t, c = x.shape      # ex: 1 5 8            # t = NEW tokens in this call
    d_k = c // num_heads

    # q, k, v for the new tokens only, split into heads -> (b, heads, t, d_k)
    q = w_q(x).reshape(b, t, num_heads, d_k).transpose(1, 2)
    k = w_k(x).reshape(b, t, num_heads, d_k).transpose(1, 2)
    v = w_v(x).reshape(b, t, num_heads, d_k).transpose(1, 2)

    # glue the old keys/values in front of the new ones (tokens = dim 2)
    if past is not None:
        past_k, past_v = past
        k = torch.cat([past_k, k], dim=2)
        v = torch.cat([past_v, v], dim=2)
    new_cache = (k, v)                 # full k and v, handed back to the caller

    t_total = k.shape[2]               # old + new tokens

    # scores: new q against ALL keys -> (b, heads, t, t_total)
    scores = q @ k.transpose(-2, -1) / d_k ** 0.5

    # mask: square (t_total, t_total) staircase, keep only the LAST t rows
    # (the rows that belong to the new tokens) -> (t, t_total)
    mask = torch.triu(torch.ones(t_total, t_total, device=x.device), diagonal=1).bool()
    mask = mask[-t:]
    scores = scores.masked_fill(mask, float("-inf"))

    weights = torch.softmax(scores, dim=-1)

    out = weights @ v                              # (b, heads, t, d_k)
    out = out.transpose(1, 2).reshape(b, t, c)     # merge heads; uses t (new tokens)
    out = w_o(out)

    return (out, new_cache) if use_cache else out