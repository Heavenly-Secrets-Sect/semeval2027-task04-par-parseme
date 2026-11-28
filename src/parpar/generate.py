"""Paraphrase generators: `copy` (trivial baseline) and `llm` (prompted open model)."""
import re

LANG_NAMES = dict(FR="French", KA="Georgian", EL="Greek", HE="Hebrew", JA="Japanese", LV="Latvian",
                  FA="Persian", PL="Polish", PT="Brazilian Portuguese", RO="Romanian", SL="Slovene",
                  SV="Swedish", UK="Ukrainian", EN="English", IT="Italian")

PROMPT = (
    "The following {language} sentence contains exactly one idiomatic multiword expression. "
    "Rewrite the sentence so that this idiom (and any other fixed expression) no longer appears, "
    "replacing it with a literal, plain wording, while keeping the meaning of the whole sentence "
    "and staying in {language}. Output only the rewritten sentence.\n\nSentence: {text}"
)


def clean(output, fallback):
    """First non-empty line of the model output, quotes/labels stripped; fallback if empty."""
    for line in output.strip().splitlines():
        line = re.sub(r"^\s*(Sentence|Rewritten sentence|Paraphrase)\s*:\s*", "", line.strip(), flags=re.I)
        line = line.strip(" \"'“”«»")
        if line:
            return line
    return fallback


def copy_baseline(blind, lang):
    """Return the source unchanged. The gate scores it 0 by construction: a floor, not a system."""
    return [b["raw_text"] for b in blind]


class LLM:
    def __init__(self, model="Qwen/Qwen2.5-1.5B-Instruct", device=None, max_new_tokens=128):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available()
                                 else "cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float16 if self.device == "cuda" else torch.float32,  # fp16 gives NaN ("!!!!") on MPS
                                                          # sdpa crashes on MPS with grouped-query attention
                                                          attn_implementation="eager").to(self.device)
        self.max_new_tokens = max_new_tokens

    def __call__(self, blind, lang):
        out = []
        for b in blind:
            msgs = [{"role": "user", "content": PROMPT.format(
                language=LANG_NAMES.get(lang, lang), text=b["raw_text"])}]
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                               return_dict=True).to(self.device)
            with self.torch.no_grad():  # greedy: deterministic, no seed dependence
                gen = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False)
            text = self.tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
            out.append(clean(text, b["raw_text"]))
        return out
