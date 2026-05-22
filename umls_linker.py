"""
UMLS Entity Linker — resolves biomedical entity mentions to CUIs.

Uses SciSpacy with the UMLS knowledge base linker so that aliases like
"heart attack", "MI", and "myocardial infarction" all resolve to C0027051.
"""

import spacy
import scispacy
from scispacy.linking import EntityLinker


_nlp = None
_linker = None


def _load_pipeline():
    global _nlp, _linker
    if _nlp is not None:
        return _nlp, _linker

    _nlp = spacy.load("en_ner_bc5cdr_md")
    _nlp.add_pipe(
        "scispacy_linker",
        config={
            "resolve_abbreviations": True,
            "linker_name": "umls",
            "threshold": 0.70,
            "max_entities_per_mention": 1,
        },
    )
    _linker = _nlp.get_pipe("scispacy_linker")
    return _nlp, _linker


def link_entities(text: str) -> dict:
    """
    Extract entities from text and link each to a UMLS CUI.

    Returns:
        dict mapping CUI -> {
            "cui": str,
            "canonical_name": str,
            "aliases": list[str],   # all surface forms seen in this text
            "score": float,         # linking confidence
        }
    """
    nlp, linker = _load_pipeline()
    doc = nlp(text)

    cui_map = {}
    for ent in doc.ents:
        if not ent._.kb_ents:
            # No UMLS link found — use surface form as its own "CUI"
            pseudo_cui = f"UNLINKED:{ent.text.lower()}"
            if pseudo_cui not in cui_map:
                cui_map[pseudo_cui] = {
                    "cui": pseudo_cui,
                    "canonical_name": ent.text.lower(),
                    "aliases": [],
                    "score": 0.0,
                }
            cui_map[pseudo_cui]["aliases"].append(ent.text)
            continue

        top_cui, score = ent._.kb_ents[0]
        if top_cui not in cui_map:
            kb_entity = linker.kb.cui_to_entity[top_cui]
            cui_map[top_cui] = {
                "cui": top_cui,
                "canonical_name": kb_entity.canonical_name,
                "aliases": [],
                "score": score,
            }
        cui_map[top_cui]["aliases"].append(ent.text)

    return cui_map


def get_cui_set(text: str) -> set:
    """Return the set of CUIs (or pseudo-CUIs) found in text."""
    return set(link_entities(text).keys())


def get_cui_details(text: str) -> list:
    """Return list of (cui, canonical_name, surface_form) for debugging."""
    nlp, linker = _load_pipeline()
    doc = nlp(text)
    results = []
    for ent in doc.ents:
        if ent._.kb_ents:
            top_cui, score = ent._.kb_ents[0]
            kb_entity = linker.kb.cui_to_entity[top_cui]
            results.append((top_cui, kb_entity.canonical_name, ent.text, score))
        else:
            results.append((None, None, ent.text, 0.0))
    return results
