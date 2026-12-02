"""MWE-suppression steering (ablation, off by default).

direction = mean residual (at a mid layer, over reply tokens) of "copy the idiom" continuations (the source
sentence as the reply) minus "paraphrase" continuations (a gold paraphrase as the reply). At inference
alpha * (mean residual norm) * unit(direction) is subtracted from that layer's output. alpha is in units of
the mean residual norm; high alpha degenerates (wrong language, loops): the report flags it."""
from contextlib import contextmanager


def text_layers(model):
    """The decoder layer list of the text model (skips vision towers)."""
    n = model.config.get_text_config().num_hidden_layers
    for name, mod in model.named_modules():
        if name.endswith("layers") and hasattr(mod, "__len__") and len(mod) == n and "vision" not in name:
            return mod
    raise RuntimeError("decoder layers not found")


def compute_direction(chat, pairs, layer_frac=0.5):
    """pairs: list of (prompt_conv, copy_reply, paraphrase_reply)."""
    torch = chat.torch
    layers = text_layers(chat.model)
    layer = int(len(layers) * layer_frac)
    sums = {"copy": 0, "para": 0}
    cnt = {"copy": 0, "para": 0}
    norms = []
    for conv, copy_r, para_r in pairs:
        prompt = chat.render(conv)
        n0 = len(chat.tok(prompt, add_special_tokens=False)["input_ids"])
        for key, reply in (("copy", copy_r), ("para", para_r)):
            enc = chat.tok(prompt + reply, return_tensors="pt", add_special_tokens=False).to(chat.device)
            with torch.no_grad():
                hs = chat.model(**enc, output_hidden_states=True).hidden_states[layer + 1][0, n0:].float()
            if hs.shape[0] == 0:
                continue
            sums[key] = sums[key] + hs.sum(0)
            cnt[key] += hs.shape[0]
            norms.append(hs.norm(dim=-1).mean().item())
    d = sums["copy"] / cnt["copy"] - sums["para"] / cnt["para"]
    return {"layer": layer, "unit": (d / d.norm()).cpu(), "scale": sum(norms) / len(norms),
            "diff_norm": d.norm().item(), "n_pairs": len(pairs)}


@contextmanager
def steering(chat, direction, alpha):
    layers = text_layers(chat.model)
    vec = direction["unit"].to(chat.device)
    shift = alpha * direction["scale"]

    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        h2 = h - (shift * vec).to(h.dtype)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    handle = layers[direction["layer"]].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()
