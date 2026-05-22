# EHI-UMLS: Entity Hallucination Index with Domain-Specific Knowledge Base Integration

## Overview

This repository demonstrates that the **Entity Hallucination Index (EHI)** -- validated on general-purpose summarization benchmarks (XSUM, XLSUM, SummEval) -- extends seamlessly to **domain-specific hallucination detection** by integrating a knowledge base for entity normalization.

In biomedical and clinical text, a single concept has multiple valid surface forms (e.g., "myocardial infarction" = "heart attack" = "MI"). Without normalization, these aliases are incorrectly flagged as hallucination. By substituting the NER layer with **UMLS CUI resolution**, the same EHI formula correctly distinguishes:

- **Faithful summaries** using domain synonyms (NH=0, no false positives)
- **Hallucinated summaries** fabricating entities (NH>0, correctly detected)

## Why EHI Over Existing Metrics?

| Capability | ROUGE | EF1 | FactCC | EHI | EHI + UMLS |
|-----------|-------|-----|--------|-----|------------|
| Detects entity fabrication (NH) | No | Partial | Partial | Yes | Yes |
| Detects entity omission (LF) | No | Partial | No | Yes | Yes |
| Detects over-extraction (OF) | No | No | No | Yes | Yes |
| Rewards useful abstraction (PH) | No | Partial | No | Yes | Yes |
| Classifies hallucination TYPE | No | No | No | Yes | Yes |
| Handles domain aliases | No | No | No | No | **Yes** |
| Adapts to specialized domains | No | No | No | No | **Yes** |

## Architecture

```
+---------------------------+         +-------------------------------+
|   EHI CORE                |         |   ENTITY EXTRACTION LAYER    |
|   (Validated on XSUM,     |         |   (Pluggable per domain)     |
|    XLSUM, SummEval)       |  <---   |                              |
|                           |         |   General:    Flair NER      |
|   Input:  Sets I, R, G   |         |   Biomedical: SciSpacy+UMLS  |
|   Output: EF, PH, OF,    |         |   Chemistry:  ChEBI IDs      |
|           NH, LF, EHI    |         |   Genomics:   Gene Ontology  |
+---------------------------+         +-------------------------------+
```

The EHI formula remains **mathematically identical** across all domains. Only the entity normalization function changes.

## Repository Structure

```
EHI-UMLS/
|-- ehi_umls.py                      # Core EHI computation with UMLS normalization
|-- umls_linker.py                   # UMLS entity linking via SciSpacy
|-- app.py                           # Streamlit demo app (interactive)
|-- demo_good_vs_bad_hallucination.py  # CLI demo script
|-- requirements.txt                 # Python dependencies
|-- README.md                        # This file
|-- LICENSE                          # MIT License
|-- docs/
|   |-- thesis_paragraph.tex         # LaTeX text for thesis/synopsis integration
|   |-- scenarios.md                 # Description of 4 evaluation scenarios
```

## Installation

```bash
# Clone the repository
git clone https://github.com/katweNLP/EHI-UMLS.git
cd EHI-UMLS

# Install dependencies
pip install -r requirements.txt

# Download SciSpacy biomedical NER model (for live UMLS linking)
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz
```

## Usage

### Streamlit App (Interactive Demo)

```bash
streamlit run app.py
```

Opens a browser-based interactive demonstration with 4 tabs:
1. **Why Existing Metrics Fail** -- ROUGE/EF1/FactCC limitations explained
2. **4 Scenarios** -- Interactive analysis with all metrics computed side-by-side
3. **Head-to-Head Comparison** -- Summary table and visualization
4. **Domain Adaptation (UMLS)** -- Alias resolution with/without UMLS comparison

### Command-Line Demo

```bash
python demo_good_vs_bad_hallucination.py
```

### Python API

```python
from ehi_umls import compute_ehi, compute_ehi_batch, compare_matching_strategies

# Single computation
result = compute_ehi(
    input_text="Patient presented with myocardial infarction...",
    reference_text="Patient had a heart attack...",
    generated_text="Patient suffered cardiac arrest..."
)

print(result["EHI"])   # Composite score
print(result["NH"])    # Negative Hallucination factor
print(result["EF1"])   # Entity F1
```

## Four Evaluation Scenarios

The demo includes four carefully designed scenarios that expose metric blind spots:

| Scenario | Description | ROUGE | FactCC | EHI |
|----------|------------|-------|--------|-----|
| A: Faithful (aliases) | Uses "heart attack", "Lasix", "STEMI" | LOW (penalizes synonyms) | Uncertain | **NH=0 (correct)** |
| B: Entity Swap | Swaps LAD->RCA, adds "aortic dissection" | **HIGH (fooled)** | Partially passes | **Detects NH** |
| C: Over-Extractive | Copies source verbatim | **HIGH (fooled)** | **PASS (fooled)** | **Detects OF** |
| D: Incomplete | Correct but omits key entities | Low | **PASS (fooled)** | **Detects LF** |

## EHI Metrics

| Factor | Formula | Meaning |
|--------|---------|---------|
| EF (Extractiveness) | 3\*\|I&R&G\| / (\|I\|+\|R\|+\|G\|) | Faithful entities across all three sets |
| PH (Positive Hallucination) | 2\*\|R&G\| / (\|R\|+\|G\|) | Desirable abstraction (rewards) |
| OF (Over-Focus) | 2\*(\|I&G\|-\|I&R&G\|) / (\|I\|+\|G\|) | Irrelevant extraction (penalizes) |
| NH (Negative Hallucination) | (\|G\|-(\|R&G\|+\|I&G\|-\|I&R&G\|)) / \|G\| | Fabricated entities (penalizes) |
| LF (Lost Focus) | (\|R\|-(\|I&R\|-\|I&R&G\|)) / (\|R\|+\|G\|) | Omitted key entities (penalizes) |
| **EHI** | (e^PH + e^EF) / (e^PH + e^EF + e^NH + e^OF + e^LF) | Composite score (0-1, higher=better) |

## Domain Generalization

The same approach extends to any specialized domain:

| Domain | Knowledge Base | Entity ID Type |
|--------|---------------|----------------|
| Biomedical | UMLS (this repo) | CUI (e.g., C0027051) |
| Clinical | SNOMED-CT | SCTID |
| Genomics | Gene Ontology / HGNC | GO term / Gene symbol |
| Chemistry | ChEBI / PubChem | ChEBI ID / CID |
| Pharmacology | RxNorm / DrugBank | RxCUI / DB ID |

## Citation

If you use this work, please cite:

```bibtex
@article{katwe2025entity,
  title={Entity Hallucination Index for Text Summarization Models},
  author={Katwe, Praveen Kumar and Balabantaray, Rakesh Chandra and Vittala, Kali Prasad},
  journal={SN Computer Science},
  year={2025}
}
```

## Related Work

- [EHI Score Calculator](https://github.com/katweNLP/EHIscore) -- Original EHI implementation and human evaluation tool
- EHI Paper: Entity Hallucination Index for Text Summarization Models (Katwe et al.)

## License

MIT License -- see [LICENSE](LICENSE)
