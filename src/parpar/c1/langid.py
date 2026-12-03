"""Wrong-language detection: pure-python lingua / langid (install on Kaggle Python 3.13), fastText lid218 / GlotLID
(legacy, fasttext-wheel does not build there), always with a Unicode-script fallback. The backend actually in use is
printed at start-up and kept in `.backend` (written to the score rows as backend_<requested>)."""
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
# lingua enum names and langid ISO codes of the languages we ever check (closed-set detection among these)
LINGUA = {"FR": "FRENCH", "KA": "GEORGIAN", "EL": "GREEK", "HE": "HEBREW", "JA": "JAPANESE", "LV": "LATVIAN",
          "FA": "PERSIAN", "PL": "POLISH", "PT": "PORTUGUESE", "RO": "ROMANIAN", "SL": "SLOVENE", "SV": "SWEDISH",
          "UK": "UKRAINIAN", "EN": "ENGLISH", "IT": "ITALIAN"}
LANGID = {"FR": "fr", "KA": "ka", "EL": "el", "HE": "he", "JA": "ja", "LV": "lv", "FA": "fa", "PL": "pl",
          "PT": "pt", "RO": "ro", "SL": "sl", "SV": "sv", "UK": "uk", "EN": "en", "IT": "it"}
MIN_LETTERS = 12  # shorter texts are not classified by the statistical backends: the script check decides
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


def n_letters(text):
    return sum(ch.isalpha() for ch in text)


class LangID:
    """backend: lingua | langid | lid218 | glotlid | script. Tolerant: if the requested backend cannot be loaded the
    chain lingua -> langid -> script is tried and the one in use is recorded in .backend and printed."""

    def __init__(self, backend="lingua"):
        self.requested, self.model, self.backend, self.det = backend, None, "script", None
        chain = {"lingua": ["lingua", "langid"], "langid": ["langid", "lingua"]}.get(backend, [backend])
        for b in chain:
            try:
                if b == "lingua":
                    self.det = self._load_lingua()
                elif b == "langid":
                    self.det = self._load_langid()
                elif b in HF:
                    self.model = self._load_fasttext(b)
                else:
                    break
                self.backend = b
                break
            except Exception as e:  # not installed / offline: next backend, finally the script check
                print(f"[langid] {b} unavailable ({type(e).__name__}: {e})", flush=True)
        print(f"[langid] requested={backend} backend in use={self.backend}"
              + ("  (script check only: cannot separate Latin-script languages)" if self.backend == "script" else ""),
              flush=True)

    @staticmethod
    def _load_lingua():
        from lingua import Language, LanguageDetectorBuilder
        langs = [getattr(Language, n) for n in LINGUA.values() if hasattr(Language, n)]
        if len(langs) < 2:
            raise RuntimeError("lingua exposes too few of the needed languages")
        return ("lingua", LanguageDetectorBuilder.from_languages(*langs).build())

    @staticmethod
    def _load_langid():
        from langid.langid import LanguageIdentifier, model
        ident = LanguageIdentifier.from_modelstring(model, norm_probs=True)
        ident.set_languages(sorted(set(LANGID.values())))
        return ("langid", ident)

    @staticmethod
    def _load_fasttext(backend):
        import fasttext
        from huggingface_hub import hf_hub_download
        repo, fn = HF[backend]
        return fasttext.load_model(hf_hub_download(repo, fn))

    def label(self, text):
        t = " ".join(text.split())
        if self.det is not None:
            kind, d = self.det
            try:
                if kind == "lingua":
                    r = d.detect_language_of(t)
                    return f"lingua_{r.name}" if r is not None else "und"
                return f"langid_{d.classify(t)[0]}"
            except Exception:
                return "und"
        if self.model is None:
            return f"script_{script_of(t)}"
        try:  # model.f.predict avoids the numpy-2 incompatibility of fasttext's python wrapper
            res = self.model.f.predict(t + "\n", 1, 0.0, "strict")
            return res[0][1].replace("__label__", "") if res else "und"
        except Exception:
            return "und"

    def wrong(self, text, lang):
        script_wrong = lambda: f"script_{script_of(' '.join(text.split()))}" != f"script_{SCRIPT[lang]}"
        if self.det is None and self.model is None:
            return script_wrong()
        if self.det is not None:
            t = " ".join(text.split())
            if n_letters(t) < MIN_LETTERS:  # too short for a statistical detector: script check (tolerance)
                return script_wrong()
            lab = self.label(t)
            if lab == "und":
                return script_wrong()
            kind = self.det[0]
            want = f"lingua_{LINGUA[lang]}" if kind == "lingua" else f"langid_{LANGID[lang]}"
            return lab != want
        return self.label(text) not in ACCEPT[lang]
