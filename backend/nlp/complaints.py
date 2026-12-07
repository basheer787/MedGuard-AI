"""Explainable multilingual complaint and urgency rules (not a trained model)."""

from __future__ import annotations

import re

_CATEGORY_TERMS = {
    "payment_issue": {
        "en": ("payment", "charged", "billing", "transaction", "paid twice"),
        "es": ("pago", "cobro", "facturación", "cargo"),
        "fr": ("paiement", "facturation", "débité", "prélevé"),
        "hi": ("भुगतान", "पैसे", "चार्ज", "पेमेंट"),
    },
    "delivery_issue": {
        "en": ("delivery", "shipping", "late", "delayed", "courier", "package not arrived"),
        "es": ("entrega", "envío", "retrasado", "tarde", "paquete"),
        "fr": ("livraison", "retard", "expédition", "colis"),
        "hi": ("डिलीवरी", "वितरण", "देर", "देरी", "पार्सल"),
    },
    "refund_issue": {
        "en": ("refund", "reimbursement", "return my money", "reimburse"),
        "es": ("reembolso", "devolución", "devolver el dinero"),
        "fr": ("remboursement", "rembourser", "retourner"),
        "hi": ("रिफंड", "वापसी", "पैसे वापस", "धनवापसी"),
    },
    "product_defect": {
        "en": ("broken", "defective", "damaged", "not working", "faulty", "cracked"),
        "es": ("roto", "defectuoso", "dañado", "no funciona"),
        "fr": ("cassé", "défectueux", "endommagé", "ne fonctionne pas"),
        "hi": ("टूटा", "खराब", "दोषपूर्ण", "काम नहीं", "क्षतिग्रस्त"),
    },
    "customer_service_issue": {
        "en": ("customer service", "support", "agent", "no response", "rude"),
        "es": ("atención al cliente", "soporte", "agente", "sin respuesta"),
        "fr": ("service client", "assistance", "agent", "sans réponse"),
        "hi": ("ग्राहक सेवा", "सहायता", "जवाब नहीं", "सपोर्ट"),
    },
}
_HIGH_URGENCY = {
    "en": ("fraud", "unauthorized", "stolen", "injury", "injured", "safety risk", "unsafe", "urgent", "immediately"),
    "es": ("fraude", "sin autorización", "robado", "lesión", "inseguro", "urgente", "inmediatamente"),
    "fr": ("fraude", "non autorisé", "volé", "blessure", "dangereux", "urgent", "immédiatement"),
    "hi": ("धोखाधड़ी", "बिना अनुमति", "चोरी", "चोट", "असुरक्षित", "तुरंत", "आपातकाल"),
}
_MEDIUM_URGENCY = {
    "en": ("asap", "today", "deadline", "still waiting", "second time", "again"),
    "es": ("hoy", "plazo", "aún esperando", "otra vez"),
    "fr": ("aujourd'hui", "délai", "toujours en attente", "encore"),
    "hi": ("आज", "समय सीमा", "अभी तक इंतजार", "फिर से"),
}


def _matches(text: str, phrases: tuple[str, ...], language_code: str) -> list[str]:
    folded = text.casefold()
    negations = {"en": ("no ", "not ", "never ", "without "),
                 "es": ("no ", "nunca ", "sin "),
                 "fr": ("pas de ", "ne ", "sans "),
                 "hi": ("नहीं ", "नही ", "बिना ")}
    # A negative phrase used as the category itself (e.g. "not working") is not
    # treated as a negator preceding the match.
    matches = []
    for phrase in phrases:
        needle = phrase.casefold()
        offset = folded.find(needle)
        if offset < 0:
            continue
        prefix = folded[max(0, offset - 24):offset]
        if any(re.search(rf"(?:^|\s){re.escape(negator.strip())}(?:\s+\w+){{0,2}}\s*$", prefix)
               for negator in negations.get(language_code, negations["en"])):
            continue
        matches.append(phrase)
    return matches


def classify_complaint(text: str, language_code: str = "en") -> dict:
    code = language_code if language_code in {"en", "es", "fr", "hi"} else "en"
    folded = text.casefold()
    categories = []
    for category, translations in _CATEGORY_TERMS.items():
        found = _matches(folded, translations.get(code, _CATEGORY_TERMS[category]["en"]), code)
        if found:
            categories.append({"category": category, "evidence": found})
    high = _matches(folded, _HIGH_URGENCY[code], code)
    medium = _matches(folded, _MEDIUM_URGENCY[code], code)
    urgency = "high" if high else "medium" if medium or categories else "low"
    urgency_evidence = high or medium or (["complaint category detected"] if categories else [])
    return {
        "status": "rules_baseline",
        "categories": categories,
        "is_complaint": bool(categories),
        "urgency": urgency,
        "urgency_evidence": urgency_evidence,
        "language": language_code,
        "note": "Keyword rules only; complaint categories and urgency are not trained or validated and may miss paraphrases, negation, and mixed-language text.",
    }
