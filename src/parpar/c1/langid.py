"""Wrong-language detection: fastText lid218 / GlotLID, with a Unicode-script fallback."""
import unicodedata

ACCEPT = {
    "FR": {"fra_Latn"}, "KA": {"kat_Geor"}, "EL": {"ell_Grek"}, "HE": {"heb_Hebr"}, "JA": {"jpn_Jpan"},
    "LV": {"lvs_Latn", "ltg_Latn"}, "FA": {"pes_Arab", "prs_Arab", "fas_Arab"}, "PL": {"pol_Latn"},
    "PT": {"por_Latn"}, "RO": {"ron_Latn"}, "SL": {"slv_Latn"}, "SV": {"swe_Latn"}, "UK": {"ukr_Cyrl"},
    "EN": {"eng_Latn"}, "IT": {"ita_Latn"},
}
SCRIPT = {"FR": "Latin", "KA": "Georgian", "EL": "Greek", "HE": "Hebrew", "JA": "Jpan", "LV": "Latin",
          "FA": "Arabic", "PL": "Latin", "PT": "Latin", "RO": "Latin", "SL": "Latin", "SV": "Latin",
          "UK": "Cyrillic", "EN": "Latin", "IT": "Latin"}
HF = {"lid218": ("facebook/fasttext-language-identification", "model.bin"),
      "glotlid": ("cis-lmu/glotlid", "model.bin")}


def script_of(text):
    """Dominant script of the letters in `text`: Latin, Cyrillic, Greek, Hebrew, Arabic, Georgian, Jpan, other."""
    counts = {}
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        for key, scr in (("LATIN", "Latin"), ("CYRILLIC", "Cyrillic"), ("GREEK", "Greek"), ("HEBREW", "Hebrew"),
                         ("ARABIC", "Arabic"), ("GEORGIAN", "Georgian"), ("HIRAGANA", "Jpan"),
                         ("KATAKANA", "Jpan"), ("CJK", "Jpan")):
            if name.startswith(key):
                counts[scr] = counts.get(scr, 0) + 1
                break
        else:
            counts["other"] = counts.get("other", 0) + 1
    return max(counts, key=counts.get) if counts else "none"


class LangID:
    """backend: lid218 | glotlid | script. Falls back to `script` (recorded in .backend) if fastText is missing."""

    def __init__(self, backend="lid218"):
        self.requested, self.model, self.backend = backend, None, "script"
        if backend in HF:
            try:
                import fasttext
                from huggingface_hub import hf_hub_download
                repo, fn = HF[backend]
                self.model = fasttext.load_model(hf_hub_download(repo, fn))
                self.backend = backend
            except Exception as e:  # not installed / offline: script check only
                print(f"[langid] {backend} unavailable ({type(e).__name__}: {e}); using script fallback", flush=True)

    def label(self, text):
        t = " ".join(text.split())
        if self.model is None:
            return f"script_{script_of(t)}"
        try:  # model.f.predict avoids the numpy-2 incompatibility of fasttext's python wrapper
            res = self.model.f.predict(t + "\n", 1, 0.0, "strict")
            return res[0][1].replace("__label__", "") if res else "und"
        except Exception:
            return "und"

    def wrong(self, text, lang):
        lab = self.label(text)
        if self.model is None:
            return lab != f"script_{SCRIPT[lang]}"
        return lab not in ACCEPT[lang]
