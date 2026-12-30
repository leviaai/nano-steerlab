"""Steers Mistral 5 Nano in engines that run it as PyTorch modules (Transformers, ExLlamaV3, vLLM).

    from nano_hook import steer
    dial = steer(model, "cats.safetensors")      # made by export.py --to safetensors
    dial.scale = 0.5                             # turn it; 0: off
    dial.remove()

The vector is added to what a block's last part (its MLP or experts, else its mixer) puts out, before that is written into Nano's three residual streams. It is
where QENano adds it. A hook on the whole layer would be wrong: that output is the three streams, each written with a weight of its own."""
import torch


def load(path):
    if isinstance(path, dict):
        return {int(k): v for k, v in path.items()}
    from safetensors.torch import load_file
    return {int(k): v for k, v in load_file(path).items()}


def blocks_of(model):
    """{block number: (module that writes last, its name)}"""
    out = {}
    for name, m in model.named_modules() if hasattr(model, "named_modules") else []:
        if hasattr(m, "mlp") and hasattr(m, "self_attn") and isinstance(getattr(m, "layer_idx", None), int) and "mtp" not in name and "vision" not in name:
            out[m.layer_idx] = m.mlp if m.mlp is not None else m.self_attn
    if not out:                                              # ExLlamaV3: a list of its own modules, not of torch's
        for m in getattr(model, "modules", []):
            if type(m).__name__ == "TransformerBlock" and ".layers." in "." + m.key:
                out[int(m.key.rsplit(".", 1)[1])] = m.mlp if m.mlp is not None else m.attn
    return out


class Dial:
    def __init__(self, share=1.0):
        self.scale, self.share, self.undo, self.at = 1.0, share, [], {}

    def add(self, out, block, v):
        x = out[0] if isinstance(out, tuple) else out
        if x.shape[-1] != v.shape[-1]:
            raise RuntimeError(f"block {block} puts out {tuple(x.shape)}, the vector has {v.shape[-1]} numbers")
        k = (block, x.device, x.dtype)
        if k not in self.at:
            self.at[k] = v.to(x.device, x.dtype)
        x = x + self.at[k] * (self.scale * self.share)
        return (x, *out[1:]) if isinstance(out, tuple) else x

    def remove(self):
        for f in self.undo:
            f()
        self.undo = []


def steer(model, vectors, scale=1.0, share=1.0):
    """share: for an engine whose cards each compute a part of the sum, 1 / number of cards"""
    d, blocks = Dial(share), blocks_of(model)
    d.scale = scale
    for b, v in load(vectors).items():
        if b not in blocks:
            raise ValueError(f"block {b} not found; the model shows {sorted(blocks) or 'none'}")
        m = blocks[b]
        if isinstance(m, torch.nn.Module) and hasattr(m, "register_forward_hook"):
            d.undo.append(m.register_forward_hook(lambda _m, _i, out, b=b, v=v: d.add(out, b, v)).remove)
        else:
            old = m.forward
            m.forward = lambda *a, _old=old, _b=b, _v=v, **k: d.add(_old(*a, **k), _b, _v)
            d.undo.append(lambda m=m: m.__dict__.pop("forward", None))
    return d
