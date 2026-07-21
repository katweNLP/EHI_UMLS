# CLAUDE.md

Guidance for Claude Code (and other AI assistants) working in this repository.

## What this repository is

EHI-UMLS demonstrates that the **Entity Hallucination Index (EHI)** — a
metric for detecting hallucinated entities in generated text summaries —
generalizes from general-domain summarization (its original validation on
XSUM/XLSUM/SummEval) to **biomedical/clinical text** by swapping the entity
extraction layer for UMLS CUI (Concept Unique Identifier) resolution instead
of exact string matching. This lets synonyms like "heart attack" / "MI" /
"myocardial infarction" be recognized as the same entity instead of being
flagged as fabrications.

This is a research-demo repository (single paper/thesis artifact), not a
production package. There is no CI, no test suite, and no packaging
publish workflow — treat changes accordingly.

## Repository layout

```
EHI-UMLS/
├── ehi_umls.py                         # Core EHI computation using LIVE UMLS/SciSpacy linking
├── umls_linker.py                      # SciSpacy + UMLS KB entity linker (CUI resolution)
├── app.py                              # Streamlit interactive demo (4 tabs)
├── demo_good_vs_bad_hallucination.py   # CLI demo script
├── requirements.txt                    # pip dependencies
├── setup.py                            # packaging metadata (py_modules: ehi_umls, umls_linker)
├── EHI-UMLS.zip                        # ⚠ archival snapshot of the repo (see note below)
├── README.md
└── LICENSE                             # MIT
```

**Note on `EHI-UMLS.zip`**: this archive contains a snapshot of the project
including a `docs/` directory (`docs/scenarios.md`, `docs/thesis_paragraph.tex`)
that referenced by `README.md` but **does not exist in the working tree**.
If you need those files, extract them from the zip
(`unzip -o EHI-UMLS.zip -d /tmp/extracted`) rather than assuming they're
present on disk. Don't delete or rewrite the zip casually — it may be the
only copy of that documentation.

## Key architectural convention: three independent EHI implementations

The EHI formula is implemented **three separate times** in this repo, and
they are **not** wired together via imports:

| File | Entity source | Purpose |
|---|---|---|
| `ehi_umls.py` (+ `umls_linker.py`) | **Live** SciSpacy NER + UMLS KB linking (`en_ner_bc5cdr_md` model) | The "real" library API (`compute_ehi`, `compute_ehi_batch`, `compare_matching_strategies`) |
| `app.py` | **Hardcoded** `UMLS_CUI_MAP` alias dictionary + hardcoded scenario text (`SCENARIO_A`–`D`) | Streamlit demo — runs standalone, no scispacy model download required |
| `demo_good_vs_bad_hallucination.py` | Same hardcoded-alias-map pattern as `app.py` | CLI demo — also standalone |

**If you change the EHI math (the `EF`/`PH`/`OF`/`NH`/`LF`/softmax formula),
you must update it in all three places** — `_softmax_ehi()` /
`compute_ehi()` in `ehi_umls.py`, and the duplicated `compute_ehi()` /
`softmax_ehi()` functions in both `app.py` and
`demo_good_vs_bad_hallucination.py`. There is no shared module for this
logic today; consolidating it would be a reasonable refactor if asked for,
but don't do it silently as a side effect of an unrelated change.

### The EHI formula (for reference)

Given entity sets `I` (input/source), `R` (reference summary), `G`
(generated summary):

| Factor | Formula | Meaning |
|---|---|---|
| EF (Extractiveness) | `3·|I∩R∩G| / (|I|+|R|+|G|)` | Faithful entities present in all three |
| PH (Positive Hallucination) | `2·|R∩G| / (|R|+|G|)` | Desirable abstraction (reward) |
| OF (Over-Focus) | `2·(|I∩G|-|I∩R∩G|) / (|I|+|G|)` | Irrelevant extraction (penalty) |
| NH (Negative Hallucination) | `(|G|-(|R∩G|+|I∩G|-|I∩R∩G|)) / |G|` | Fabricated entities (penalty) |
| LF (Lost Focus) | `(|R|-(|I∩R|-|I∩R∩G|)) / (|R|+|G|)` | Omitted key entities (penalty) |
| **EHI** | `(e^PH + e^EF) / (e^PH + e^EF + e^NH + e^OF + e^LF)` | Composite score, 0–1, higher = better |

In `ehi_umls.py`, set membership is by **UMLS CUI** (via
`umls_linker.get_cui_set`), so aliases collapse to one entity. In the
demo files, membership is CUI via the hardcoded `UMLS_CUI_MAP` lookup
table rather than a live linker call.

## Working with `umls_linker.py`

- Lazily loads a global SciSpacy pipeline (`_nlp`, `_linker` module
  globals) on first use via `_load_pipeline()` — the `en_ner_bc5cdr_md`
  model plus a `scispacy_linker` pipe (`linker_name="umls"`,
  `threshold=0.70`, `max_entities_per_mention=1`).
- Entities with no confident UMLS match get a synthetic
  `UNLINKED:<lowercased text>` pseudo-CUI instead of being dropped — this
  preserves them as "different" entities in set comparisons instead of
  silently vanishing. Keep this behavior if you touch `link_entities()`.
- Loading the SciSpacy model is slow and requires network access on first
  run (downloads the model + UMLS KB data) — expect this step to be slow
  or to fail in sandboxed/offline environments. `app.py` and the CLI demo
  deliberately avoid this dependency at runtime.

## Setup & running things

```bash
pip install -r requirements.txt

# Only needed for ehi_umls.py / umls_linker.py (live UMLS linking):
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz
```

- **Streamlit demo** (no scispacy model needed): `streamlit run app.py`
- **CLI demo** (no scispacy model needed): `python demo_good_vs_bad_hallucination.py`
- **Library usage** (requires the scispacy model above):
  ```python
  from ehi_umls import compute_ehi
  result = compute_ehi(input_text=..., reference_text=..., generated_text=...)
  ```

There is no `pytest`/test directory in this repo. If you add tests, note
that anything exercising `umls_linker.py` needs the SciSpacy model
installed and network access for the UMLS KB — prefer testing `app.py`'s
and the CLI demo's hardcoded-alias-map logic when a fast, offline-friendly
test is what's needed.

## Conventions

- Python 3.9+ (see `setup.py`'s `python_requires`).
- No linter/formatter config is checked in (no `.flake8`, `pyproject.toml`,
  `black` config, etc.) — match the existing style (plain functions,
  docstrings on public functions, `# ===...===` banner comments dividing
  sections) rather than introducing a new style or tool.
- No CI workflow exists (`.github/workflows` is absent). Nothing runs
  automated checks on push — be extra careful with manual verification
  (`python demo_good_vs_bad_hallucination.py`, `streamlit run app.py`)
  before considering a change complete.
- Commit history is minimal ("Add files via upload") — this was bootstrapped
  via GitHub's web upload, not built up incrementally. Don't infer
  team conventions from commit message style.

## Domain-generalization intent

The README documents this UMLS integration as one instance of a general
pattern — the EHI *formula* stays fixed while only the entity-extraction/
normalization layer changes per domain (UMLS CUIs for biomedical,
SNOMED-CT for clinical, ChEBI/PubChem for chemistry, Gene Ontology/HGNC for
genomics, RxNorm/DrugBank for pharmacology). If asked to add a new domain,
follow the existing shape: a `<domain>_linker.py` exposing a
`get_<id>_set(text) -> set` function, consumed the same way
`umls_linker.get_cui_set` is consumed in `ehi_umls.py`.

## Related repository

[`EHIscore`](https://github.com/katweNLP/EHIscore) is the original
(non-UMLS) EHI implementation and human-evaluation tool referenced by the
README. It is not part of this workspace's repo scope — don't assume its
code is available locally.
