"""C1c prompt variants for the weak languages (HE, RO, FR). Instruction text only: no idiom, sentence or any other
content from the task data appears here (the texts were written for this repo, not copied from the annotation
guidelines or any resource used for annotation).

Variants (zero-shot, always combined with the hard ban like z3):
  local     the whole instruction is written in the target language, with explicit "keep the meaning of the idiom,
            replace its words" guidance;
  meaning   the English instruction of z3 plus a meaning-first guidance paragraph and a short language note
            (script / agreement / diacritics), so the effect of the instruction LANGUAGE is separated from the
            effect of the GUIDANCE."""

LOCAL = {
    "FR": ("La phrase suivante en français contient une expression idiomatique (une expression figée dont le sens "
           "n'est pas la somme des mots). Réécris la phrase pour que l'expression disparaisse : garde le sens de "
           "l'expression, mais remplace ses mots par des mots simples et littéraux ; n'emploie aucun mot de "
           "l'expression, sous aucune forme conjuguée ou accordée. Conserve le reste de la phrase (sens, temps, "
           "personne, registre) et écris uniquement en français. Réponds uniquement par la phrase réécrite.{hint}"
           "\n\nPhrase : {text}"),
    "RO": ("Următoarea propoziție în limba română conține o expresie idiomatică (o expresie al cărei sens nu este "
           "suma cuvintelor ei). Rescrie propoziția astfel încât expresia să dispară: păstrează sensul expresiei, "
           "dar înlocuiește cuvintele ei cu cuvinte simple, obișnuite; nu folosi niciun cuvânt al expresiei, în "
           "nicio formă flexionată. Păstrează restul propoziției (sensul, timpul, persoana, registrul) și scrie "
           "numai în limba română, cu diacriticele corecte. Răspunde doar cu propoziția rescrisă.{hint}"
           "\n\nPropoziția: {text}"),
    "HE": ("המשפט הבא בעברית מכיל ביטוי אידיומטי (ביטוי שמשמעותו אינה סכום משמעויות המילים שלו). "
           "כתוב את המשפט מחדש כך שהביטוי ייעלם: שמור על משמעות הביטוי, אך החלף את המילים שלו במילים פשוטות "
           "ומילוליות; אל תשתמש באף מילה מהביטוי, בשום הטיה. שמור על שאר המשפט (משמעות, זמן, גוף, רישום) "
           "וכתוב בעברית בלבד. החזר רק את המשפט שנכתב מחדש.{hint}\n\nמשפט: {text}"),
}
LOCAL_HINT = {"FR": "\nExpression à supprimer : {span}", "RO": "\nExpresia de eliminat: {span}",
              "HE": "\nהביטוי להסרה: {span}"}

MEANING = (" First work out what the idiom means as a whole, then say exactly that meaning in plain, literal words: "
           "do not translate the idiom word by word, do not use any of its words in any form, and leave every "
           "other part of the sentence (tense, person, number, register) unchanged.")
NOTE = {
    "FR": " Keep the verb tense and the person of the original.",
    "RO": " Use correct Romanian diacritics (ă, â, î, ș, ț) and keep the verb tense and the person of the original.",
    "HE": " Write standard Hebrew without niqqud and keep gender and number agreement correct.",
}

VARIANTS = ("local", "meaning")


def available(lang, variant):
    return variant in VARIANTS and (variant == "meaning" or lang in LOCAL)


def rewrite(lang, text, span, variant, base_rewrite):
    """Prompt text for `variant`. `base_rewrite(lang, text, span)` renders the plain English z3 prompt (passed in to
    avoid an import cycle). Languages without a local text fall back to the English prompt (never silently
    reported: gen records the variant actually used)."""
    if variant == "local" and lang in LOCAL:
        hint = LOCAL_HINT[lang].format(span=span) if span else ""
        return LOCAL[lang].format(hint=hint, text=text)
    base = base_rewrite(lang, text, span)
    if variant == "meaning":
        head, sep, tail = base.partition("\n\nSentence: ")
        return head + MEANING + NOTE.get(lang, "") + sep + tail
    return base
