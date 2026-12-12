"""HF chat model wrapper: 4-bit loading, batched greedy/sampled generation, bans, digit probabilities."""
import gc
import time

from .. import generate as base_generate


class Chat:
    def __init__(self, spec):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.spec, self.hf = torch, spec, spec["hf"]
        self.cuda = torch.cuda.is_available()
        self.device = "cuda" if self.cuda else ("mps" if torch.backends.mps.is_available() else "cpu")
        rev = {"revision": spec["revision"]} if spec.get("revision") else {}  # FF: pinned Hub commit of the generator
        self.tok = AutoTokenizer.from_pretrained(self.hf, **rev)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        kw = {}
        quant = spec.get("quant", "none")
        if self.cuda:
            # T4: no bf16. spec "dtype": "auto" keeps the checkpoint's own dtype/quantisation (gpt-oss MXFP4, C2 gate)
            kw["dtype"] = "auto" if spec.get("dtype") == "auto" else torch.float16
            if quant == "4bit":
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True)
            kw["device_map"] = spec.get("device_map", {"": 0})  # "auto" spreads one model over both T4s
            if spec.get("max_memory"):
                kw["max_memory"] = {(int(k) if str(k).isdigit() else k): v for k, v in spec["max_memory"].items()}
        else:  # local smoke: fp32 + eager attention (fp16 on MPS gives garbage, see C0)
            kw["dtype"] = torch.float32
            kw["attn_implementation"] = "eager"
            if quant == "4bit":
                print(f"[llm] {self.hf}: 4-bit needs CUDA, loading full precision", flush=True)
        t = time.time()
        from ..hfload import kernel_kwargs
        self.model = AutoModelForCausalLM.from_pretrained(self.hf, **kw, **rev, **kernel_kwargs(spec))
        if not self.cuda:
            self.model.to(self.device)
        if spec.get("require_quantized"):
            check_quantized_on_gpu(self.model)
        self.model.eval()
        self.load_s = time.time() - t
        self.chat_kwargs = spec.get("chat_kwargs", {})

    @classmethod
    def wrap(cls, model, tok, spec):
        """A Chat around an already loaded model (C2: the QLoRA-SFT model right after training)."""
        import torch
        self = cls.__new__(cls)
        self.torch, self.spec, self.hf = torch, spec, spec["hf"]
        self.cuda = torch.cuda.is_available()
        self.device = "cuda" if self.cuda else "cpu"
        self.tok, self.model, self.load_s = tok, model, 0.0
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.chat_kwargs = spec.get("chat_kwargs", {})
        return self

    def unload(self):
        del self.model
        gc.collect()
        if self.cuda:
            self.torch.cuda.empty_cache()

    def render(self, conv):
        return self.tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, **self.chat_kwargs)

    def _enc(self, convs):
        texts = [self.render(c) for c in convs]
        return self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)

    def probe(self):
        """Finite logits and a non-garbage reply, else the model is skipped (fp16 can overflow, e.g. Gemma)."""
        enc = self._enc([[{"role": "user", "content": "Reply with the single word: OK"}]])
        with self.torch.no_grad():
            logits = self.model(**enc).logits[:, -1].float()
        if not bool(self.torch.isfinite(logits).all()):
            return False, "non-finite logits"
        out = self.generate([[{"role": "user", "content": "Write one short sentence about the sea."}]],
                            max_new_tokens=self.spec.get("probe_tokens", 24))[0][0]
        letters = sum(ch.isalpha() for ch in out)
        return (letters >= 8, f"probe output: {out[:60]!r}")

    def generate(self, convs, max_new_tokens=96, sample=False, n=1, temperature=0.8, top_p=0.95,
                 bans=None, bs=8, seed=0):
        """Return, for each conversation, a list of n cleaned-by-caller raw strings.
        max_new_tokens: an int, or one budget per conversation (C2: language-aware, the batch uses its largest).
        After the call, self.last_truncated holds one flag per conversation: True if (any of) its sequence(s) used
        the whole token budget without ending (the output was cut)."""
        out = []
        self.last_truncated = []
        for i in range(0, len(convs), bs):
            part = convs[i:i + bs]
            b = bans[i:i + bs] if bans else None
            mnt = max(max_new_tokens[i:i + bs]) if isinstance(max_new_tokens, (list, tuple)) else max_new_tokens
            out += self._gen_batch(part, b, int(mnt), sample, n, temperature, top_p, seed + i)
        return out

    def _gen_batch(self, convs, bans, mnt, sample, n, temperature, top_p, seed):
        torch = self.torch
        enc = gen = None
        try:
            enc = self._enc(convs)
            kw = dict(max_new_tokens=mnt, pad_token_id=self.tok.pad_token_id)
            if sample:
                torch.manual_seed(seed)
                kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=50, num_return_sequences=n)
            else:
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            if bans and any(bans):
                from transformers import LogitsProcessorList
                from .ban import BanProcessor
                kw["logits_processor"] = LogitsProcessorList([BanProcessor(bans, n if sample else 1)])
            with torch.no_grad():
                gen = self.model.generate(**enc, **kw)
            new_tok = gen[:, enc["input_ids"].shape[1]:]
            k = n if sample else 1
            ends = {t for t in (self.tok.eos_token_id, self.tok.pad_token_id) if t is not None}
            gc_ids = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
            ends |= set(gc_ids if isinstance(gc_ids, (list, tuple)) else ([gc_ids] if gc_ids is not None else []))
            cut = [new_tok.shape[1] >= mnt and int(new_tok[r, -1]) not in ends for r in range(new_tok.shape[0])]
            if not hasattr(self, "last_truncated"):
                self.last_truncated = []
            self.last_truncated += [any(cut[j * k:(j + 1) * k]) for j in range(len(convs))]
            if self.spec.get("final_channel"):  # gpt-oss (harmony): keep only the final channel, drop the reasoning
                texts = [final_channel(t) for t in
                         self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)]
            else:
                texts = self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            return [texts[j * k:(j + 1) * k] for j in range(len(convs))]
        except torch.cuda.OutOfMemoryError:
            if len(convs) == 1 and not (sample and n > 1):
                raise  # nothing left to halve: fail loudly (the shell script retries the seed with smaller batches)
        # Free memory and recurse OUTSIDE the except block: inside it the traceback still references enc/gen, so
        # empty_cache would free nothing and every halved retry would OOM again.
        enc = gen = None
        gc.collect()
        torch.cuda.empty_cache()
        if len(convs) == 1:  # one sentence still too big: split the number of sampled candidates
            n1 = n // 2
            print(f"[llm] OOM with 1 sentence x {n} samples; retrying as {n1} + {n - n1}", flush=True)
            a = self._gen_batch(convs, bans, mnt, sample, n1, temperature, top_p, seed)
            b = self._gen_batch(convs, bans, mnt, sample, n - n1, temperature, top_p, seed + 7919)
            return [a[0] + b[0]]
        h = len(convs) // 2
        print(f"[llm] OOM with batch {len(convs)}; halving", flush=True)
        return (self._gen_batch(convs[:h], bans[:h] if bans else None, mnt, sample, n, temperature, top_p, seed)
                + self._gen_batch(convs[h:], bans[h:] if bans else None, mnt, sample, n, temperature, top_p, seed + h))

    def digit_expectations(self, convs, bs=8, choices=("0", "1", "2", "3")):
        """Expected value of the answer digit from the next-token distribution restricted to `choices`."""
        torch = self.torch
        ids = [self.tok.encode(c, add_special_tokens=False)[-1] for c in choices]
        res = []
        for i in range(0, len(convs), bs):
            enc = self._enc(convs[i:i + bs])
            with torch.no_grad():
                lg = self.model(**enc).logits[:, -1, ids].float()
            p = torch.softmax(lg, dim=-1)
            vals = torch.tensor([float(c) for c in choices], device=p.device)
            res += (p * vals).sum(-1).tolist()
        return res


clean = base_generate.clean

def check_quantized_on_gpu(model):
    """gpt-oss on T4: without the MXFP4 kernels transformers silently dequantises the experts (~40 GB bf16) and offloads.
    Raise (the smoke gate then skips the model) unless the expert weights are still MXFP4 blocks and nothing sits on
    CPU, disk or meta."""
    placed = set(str(v) for v in (getattr(model, "hf_device_map", None) or {}).values())
    bad = placed & {"cpu", "disk", "meta"}
    devs = {p.device.type for p in model.parameters()} | {b.device.type for b in model.buffers()}
    if bad or devs - {"cuda"}:
        raise RuntimeError(f"model not fully on GPU (device map {sorted(placed)}, parameter devices {sorted(devs)})")
    experts = [m for m in model.modules() if type(m).__name__.endswith("Experts")]
    if not experts:
        raise RuntimeError("no expert modules found: not a gpt-oss MoE model?")
    deq = [type(m).__name__ for m in experts if not is_mxfp4_experts(m)]
    if deq:
        raise RuntimeError(f"MXFP4 expert weights were dequantised ({len(deq)}/{len(experts)} expert modules are "
                           f"{sorted(set(deq))}, not Mxfp4GptOssExperts with triton tensors)")
    for m in experts:  # the swizzled triton tensors must live on the GPU
        for proj in ("gate_up_proj", "down_proj"):
            t = getattr(m, proj, None)
            data = getattr(getattr(t, "storage", None), "data", None)
            if data is not None and data.device.type != "cuda":
                raise RuntimeError(f"MXFP4 {proj} storage on {data.device}, not on the GPU")


def is_mxfp4_experts(m):
    """transformers 5.x: Mxfp4GptOssExperts whose gate_up_proj / down_proj are triton tensors (attached with
    setattr, NOT nn.Parameters) plus `<proj>_precision_config`; there are no `*_blocks` tensors after loading
    (c2-r2 s11/s14 were rejected by the old `*_blocks` check although MXFP4 was in place). Older transformers kept
    `<proj>_blocks` parameters: accepted too."""
    if any(hasattr(m, f"{p}_blocks") for p in ("gate_up_proj", "down_proj")):
        return True
    return (type(m).__name__ == "Mxfp4GptOssExperts"
            and all(hasattr(m, f"{p}_precision_config") for p in ("gate_up_proj", "down_proj"))
            and "gate_up_proj" not in getattr(m, "_parameters", {}))


FINAL_MARK = "<|channel|>final<|message|>"
END_MARKS = ("<|return|>", "<|end|>", "<|endoftext|>", "<|start|>")


def final_channel(text):
    """Text of the harmony 'final' channel (empty if the model never reached it, e.g. reasoning cut by the length cap)."""
    i = text.rfind(FINAL_MARK)
    if i < 0:
        return ""
    out = text[i + len(FINAL_MARK):]
    for m in END_MARKS:
        j = out.find(m)
        if j >= 0:
            out = out[:j]
    return out.strip()
