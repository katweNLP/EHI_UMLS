"""
EHI Score with UMLS-based Entity Normalization.

This module replaces exact string matching with CUI-grounded entity
resolution. Two entities match if and only if they resolve to the same
UMLS Concept Unique Identifier (CUI), regardless of surface form.

Example:
    "heart attack" in Generated, "myocardial infarction" in Reference
    -> both resolve to C0027051 -> counted as a match.
"""

import numpy as np
from typing import Tuple

from umls_linker import get_cui_set, get_cui_details


# ================================================================
# CORE EHI COMPUTATION (CUI-BASED)
# ================================================================

def compute_ehi(
    input_text: str,
    reference_text: str,
    generated_text: str,
) -> dict:
    """
    Compute the Entity Hallucination Index using UMLS CUI normalization.

    Args:
        input_text: Source document text.
        reference_text: Gold-standard reference summary.
        generated_text: Model-generated summary to evaluate.

    Returns:
        dict with keys: EHI, EF, PH, OF, NH, LF, EF1,
                        plus debug info (I_cuis, R_cuis, G_cuis).
    """
    I = get_cui_set(input_text)
    R = get_cui_set(reference_text)
    G = get_cui_set(generated_text)

    I_R_G = len(I & R & G)
    I_R = len(I & R)
    R_G = len(R & G)
    I_G = len(I & G)

    len_I, len_R, len_G = len(I), len(R), len(G)

    # Sub-metrics
    EF = 3 * I_R_G / (len_I + len_R + len_G) if (len_I + len_R + len_G) > 0 else 0
    PH = 2 * R_G / (len_R + len_G) if (len_R + len_G) > 0 else 0
    OF = (2 * (I_G - I_R_G)) / (len_I + len_G) if (len_I + len_G) > 0 else 0
    NH = (len_G - (R_G + I_G - I_R_G)) / len_G if len_G > 0 else 0
    LF = (len_R - (I_R - I_R_G)) / (len_R + len_G) if (len_R + len_G) > 0 else 0

    # Entity F1
    precision = R_G / len_G if len_G > 0 else 0
    recall = R_G / len_R if len_R > 0 else 0
    EF1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    # Composite EHI (softmax variant)
    EHI = _softmax_ehi(PH, EF, NH, OF, LF)

    return {
        "EHI": EHI,
        "EF": EF,
        "PH": PH,
        "OF": OF,
        "NH": NH,
        "LF": LF,
        "EF1": EF1,
        # Debug
        "I_cuis": I,
        "R_cuis": R,
        "G_cuis": G,
        "I_size": len_I,
        "R_size": len_R,
        "G_size": len_G,
    }


def _softmax_ehi(PH, EF, NH, OF, LF) -> float:
    """Softmax-based EHI normalization (from original V1)."""
    values = np.array([PH, EF, NH, OF, LF])
    exp_values = np.exp(values)
    numerator = exp_values[0] + exp_values[1]  # PH + EF
    denominator = np.sum(exp_values)
    return float(numerator / denominator)


# ================================================================
# BATCH PROCESSING
# ================================================================

def compute_ehi_batch(
    input_texts: list,
    reference_texts: list,
    generated_texts: list,
) -> list:
    """
    Compute EHI for multiple (input, reference, generated) triples.

    Returns:
        List of result dicts (same structure as compute_ehi output).
    """
    results = []
    for inp, ref, gen in zip(input_texts, reference_texts, generated_texts):
        results.append(compute_ehi(inp, ref, gen))
    return results


# ================================================================
# COMPARISON: EXACT MATCH vs UMLS-NORMALIZED
# ================================================================

def compare_matching_strategies(
    input_text: str,
    reference_text: str,
    generated_text: str,
) -> dict:
    """
    Run EHI with both exact string matching and UMLS CUI matching.
    Returns side-by-side comparison showing how alias resolution
    changes the scores.
    """
    # UMLS-normalized
    umls_result = compute_ehi(input_text, reference_text, generated_text)

    # Exact string matching (lowercase)
    I_exact = _extract_entities_exact(input_text)
    R_exact = _extract_entities_exact(reference_text)
    G_exact = _extract_entities_exact(generated_text)

    I_R_G = len(I_exact & R_exact & G_exact)
    I_R = len(I_exact & R_exact)
    R_G = len(R_exact & G_exact)
    I_G = len(I_exact & G_exact)
    len_I, len_R, len_G = len(I_exact), len(R_exact), len(G_exact)

    EF = 3 * I_R_G / (len_I + len_R + len_G) if (len_I + len_R + len_G) > 0 else 0
    PH = 2 * R_G / (len_R + len_G) if (len_R + len_G) > 0 else 0
    OF = (2 * (I_G - I_R_G)) / (len_I + len_G) if (len_I + len_G) > 0 else 0
    NH = (len_G - (R_G + I_G - I_R_G)) / len_G if len_G > 0 else 0
    LF = (len_R - (I_R - I_R_G)) / (len_R + len_G) if (len_R + len_G) > 0 else 0

    precision = R_G / len_G if len_G > 0 else 0
    recall = R_G / len_R if len_R > 0 else 0
    EF1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    EHI_exact = _softmax_ehi(PH, EF, NH, OF, LF)

    exact_result = {
        "EHI": EHI_exact, "EF": EF, "PH": PH, "OF": OF,
        "NH": NH, "LF": LF, "EF1": EF1,
    }

    # Alias resolution impact
    aliases_resolved = []
    umls_details_gen = get_cui_details(generated_text)
    umls_details_ref = get_cui_details(reference_text)

    gen_cui_to_surface = {}
    for cui, canonical, surface, score in umls_details_gen:
        if cui:
            gen_cui_to_surface.setdefault(cui, []).append(surface)

    ref_cui_to_surface = {}
    for cui, canonical, surface, score in umls_details_ref:
        if cui:
            ref_cui_to_surface.setdefault(cui, []).append(surface)

    for cui in set(gen_cui_to_surface.keys()) & set(ref_cui_to_surface.keys()):
        gen_surfaces = set(s.lower() for s in gen_cui_to_surface[cui])
        ref_surfaces = set(s.lower() for s in ref_cui_to_surface[cui])
        if gen_surfaces != ref_surfaces:
            aliases_resolved.append({
                "cui": cui,
                "in_generated": list(gen_surfaces),
                "in_reference": list(ref_surfaces),
                "would_miss_with_exact_match": True,
            })

    return {
        "umls_normalized": umls_result,
        "exact_match": exact_result,
        "aliases_resolved": aliases_resolved,
        "improvement": {
            "EHI_delta": umls_result["EHI"] - EHI_exact,
            "EF1_delta": umls_result["EF1"] - EF1,
            "NH_delta": umls_result["NH"] - NH,
        },
    }


def _extract_entities_exact(text: str) -> set:
    """Simple SpaCy NER without UMLS linking (for baseline comparison)."""
    import spacy
    try:
        nlp = spacy.load("en_ner_bc5cdr_md")
    except OSError:
        nlp = spacy.load("en_core_web_sm")
    doc = nlp(text)
    return {ent.text.lower() for ent in doc.ents}
