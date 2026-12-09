"""Code-owned user-facing strings (the LLM never writes the disclaimer or the abstain message)."""
from __future__ import annotations

DISCLAIMER = {
    "EN": ("This is general legal information drawn from the EU texts in this corpus (PPWR, UCPD, EmpCo). "
           "It is not legal advice; consult a qualified professional for your situation."),
    "FR": ("Ceci est une information juridique générale tirée des textes de l'UE de ce corpus (PPWR, PPDC, EmpCo). "
           "Ce n'est pas un avis juridique ; consultez un professionnel qualifié pour votre situation."),
}

ABSTAIN = {
    "not_in_corpus": {
        "EN": "The documents available to me (PPWR, UCPD, EmpCo) do not contain the answer to this question.",
        "FR": "Les documents dont je dispose (PPWR, PPDC, EmpCo) ne contiennent pas la réponse à cette question.",
    },
    "insufficient_context": {
        "EN": "The retrieved passages are not sufficient to answer this question reliably.",
        "FR": "Les passages retrouvés ne suffisent pas pour répondre de façon fiable à cette question.",
    },
    "out_of_domain": {
        "EN": "This question is outside the scope of this tool, which covers only the PPWR, UCPD and EmpCo.",
        "FR": "Cette question sort du champ de cet outil, qui couvre uniquement le PPWR, la PPDC et l'EmpCo.",
    },
}

UNVERIFIED = {
    "EN": "Warning: the automatic citation check failed for this answer. Do not rely on it without checking the sources.",
    "FR": "Avertissement : la vérification automatique des citations a échoué pour cette réponse. Ne vous y fiez pas sans vérifier les sources.",
}


def abstain_message(reason: str, lang: str) -> str:
    return ABSTAIN[reason][lang]

LABELS = {
    "EN": {"plain": "In plain language", "sources": "Sources", "disclaimer": "Disclaimer"},
    "FR": {"plain": "En langage simple", "sources": "Sources", "disclaimer": "Avertissement"},
}


def render_final(lang: str, *, abstain_reason: str | None, answer: str, plain: str,
                 citations: list, warnings: list) -> str:
    lab = LABELS[lang]
    parts = []
    if abstain_reason:
        parts.append(abstain_message(abstain_reason, lang))
    else:
        parts.append(answer)
        if plain:
            parts.append(f"{lab['plain']}: {plain}")
        if citations:
            parts.append(lab["sources"] + ":\n" + "\n".join(f"- {c['parent_id']}: \"{c['quote']}\"" for c in citations))
    parts += [f"[!] {w}" for w in warnings]
    parts.append(f"{lab['disclaimer']}: {DISCLAIMER[lang]}")
    return "\n\n".join(parts)
