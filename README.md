# Clinical RAG for Smart-Ward and Ward-Round Workflows

A locally deployable research prototype for evidence-grounded clinical
retrieval-augmented generation. The system was developed as the RAG subsystem
of a physical-AI smart-ward research project.

## Overview

The prototype combines token-aware hierarchical retrieval, metadata-based
patient and encounter filtering, cross-encoder reranking, calibrated relevance
thresholds, source-grounded generation, and claim-level evidence validation.
Local Qwen generation is the default; sending retrieved text to an external
provider requires explicit authorization.

## Key features

- Bilingual clinical-document ingestion with PDF and optional OCR support
- Token-aware child, parent, and document-router hierarchy
- Patient, encounter, time, document-status, and clinical-division filtering
- Always-on fallback retrieval followed by cross-encoder reranking
- Calibrated relevance thresholds and fail-closed clinical retrieval
- Exact-quote and numerical-claim grounding validation
- Division-specific ward-round prompt workflows
- Local-model defaults with explicit external-transmission controls
- Dependency-light tests for retrieval, grounding, thresholds, metadata, and ward-round logic

## Important limitation

This repository is an engineering research prototype, not a medical device or
clinical decision-support product. It has not been clinically validated and
must not be used to diagnose, treat, or manage patients. Public examples are
entirely synthetic.

## Detailed implementation manuals

- `Clinical_RAG_v3_Implementation_Guide_EN.docx` — English engineering manual with file-by-file pseudocode, the five-stage prompt process, exact CLI reference, and RAG/prompt/model test procedures.
- `Clinical_RAG_v3_Implementation_Guide_ZH.docx` — corresponding Chinese engineering manual.

This release assumes that operator-supplied documents live in `./papers`, directly under the v3 project root. The public repository should contain only synthetic or appropriately licensed examples; never commit identifiable clinical records.

## What changed

1. **Model/library-specific relevance rejection**
   - The universal `distance <= 0.60` rule is gone.
   - Each embedding model starts with a conservative bootstrap value.
   - While a collection remains explicitly uncalibrated, a bounded nearest-neighbor pool is allowed to reach the cross-encoder reranker so an overly conservative bootstrap value cannot reject every test result before reranking.
   - Calibrated thresholds and explicit `--max-child-distance` overrides remain hard fail-closed gates; the retrieval trace and result metadata state when uncalibrated reranker recovery was used.
   - `calibrate-threshold` learns a cutoff from labeled question/passage examples and saves it in the collection-specific manifest.
   - `--require-calibrated-threshold` prevents clinical queries from running on the bootstrap value.

2. **No silent embedding truncation in hierarchy construction**
   - Chunk sizes are measured with the selected embedding model's tokenizer.
   - Child, parent, and router text is clamped below the model's real maximum sequence length.
   - Each document's beginning, middle, and end are stored as separate router nodes, so later samples cannot be silently removed by tokenizer truncation.

3. **Always-on fallback recall**
   - Children are searched inside routed parents.
   - A second child search always runs across the routed documents.
   - Both pools are merged before thresholding and reranking. A mediocre parent hit cannot suppress a better fallback result.

4. **Clinical text is local by default**
   - Local Qwen is the default generator.
   - The existence of `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` never selects an external provider automatically.
   - GPT requires `--generator gpt`; Claude requires `--generator claude`; both require `--allow-external-generation`.
   - The latter means retrieved text will be sent to the configured API endpoint. It is not a substitute for organizational approval or de-identification.

5. **Claim-level evidence validation**
   - Generators must return structured JSON.
   - Every factual claim must include a source number and an exact evidence quote.
   - The validator checks that the source exists, the quote occurs in that source, numeric facts occur in the quotes, and the claim has lexical/entity overlap with its evidence.
   - Invalid output is regenerated once by default and then withheld rather than printed.

6. **Cross-encoder reranking instead of additive hand-written scoring**
   - Child, parent, and document distances are no longer combined with arbitrary weights.
   - Surgery-specific regex bonuses and penalties were removed.
   - A bilingual BGE cross-encoder reranks the merged candidate pool. Cosine distance is used only for candidate rejection and as a tie-breaker.

7. **Division-based ward-round prompt engineering**
   - Implements the five prompt-engineering dimensions from Chapter 2 of *AI Agents in Depth*: tone/role, structured prompting, workflow-first instructions, detailed division rules and fixed examples/debug fixtures.
   - Uses the PRC National Health Commission diagnosis-and-treatment subject codes as canonical routing keys.
   - Includes all 34 first-level subjects plus Internal Medicine `03.01`–`03.10` and Surgery `04.01`–`04.08` subprofiles.
   - Orthopedics is `04.03` under the Surgical Family and adds laterality, neurovascular, alignment, weight-bearing, VTE and rehabilitation requirements.
   - Diseases remain patient problems and retrieval content. They never select or mutate the division prompt.
   - Patient and encounter scope is supplied through explicit sidecar metadata and applied as a hard retrieval filter.
   - Required facets are retrieved independently and packed by coverage rather than by one global top-k.
   - Reports use `ward_round_report.v1`; every patient-specific item requires an exact source quote and missing facets must be declared.
   - In v3.0.2, the application—not the language model—sets `schema_version` and the request-derived `report_meta` envelope. This prevents harmless model-copy errors from withholding a report while leaving all clinical-content and grounding checks unchanged.

## Project layout

```text
rag_library.py                 familiar entry point
clinical_rag/
  cli.py                       command-line arguments
  core.py                      shared data structures and safe defaults
  documents.py                 PDF/OCR loading and token-aware hierarchy
  embeddings.py                embedding and cross-encoder wrappers
  storage.py                   Chroma and transactional rebuild
  thresholds.py                labeled threshold calibration
  retrieval.py                 routing, merged fallback and reranking
  generation.py                local/GPT generation and evidence validation
  pipeline.py                  command orchestration
  ward_round/                  division registry, prompt compiler, retrieval and validation
tests/                         dependency-light logic tests
examples/calibration_example.jsonl
examples/orthopedics_evidence.json
examples/clinical_note.txt.meta.json.example
papers/                        operator-supplied input root (empty except for its README in the package)
```

## Clinical metadata sidecars

Ward-round retrieval refuses to infer patient identity, encounter, time or division from a diagnosis or filename. Add a sidecar named `<document-name>.meta.json` beside each clinical document before ingestion:

```json
{
  "patient_id": "SYNTH-P001",
  "encounter_id": "SYNTH-E001",
  "event_time": "2026-08-05T06:20:00-04:00",
  "source_kind": "progress_note",
  "division_code": "04.03",
  "document_status": "active"
}
```

See `examples/clinical_note.txt.meta.json.example`. Rebuild the index with v3 because the metadata-aware storage schema is version 5.

## Installation on macOS

From Terminal, enter the project folder and create an isolated environment:

```bash
cd "/path/to/clinical-rag-divisions-v3"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For scanned PDFs, install the OCR additions:

```bash
python -m pip install -r requirements-ocr.txt
brew install tesseract tesseract-lang
```

The first non-offline run downloads the embedding model and reranker. After they are cached, pass `--local-models-only` to prohibit network model loading.

## 1. Rebuild the index

For your existing papers folder:

```bash
python rag_library.py ingest \
  --documents papers \
  --library rag_library \
  --ocr auto
```

Important differences from the old arguments:

- `--chunk-size`, `--overlap`, `--parent-chunk-size`, `--parent-overlap`, and `--document-router-size` now mean **embedding-model tokens**, not Chinese characters or English words.
- Oversized values are automatically clamped below the selected model limit and the effective sizes are saved in the manifest.
- The existing collection is replaced through a staging/backup swap only after every new node is written and verified.

## 2. Test retrieval before generation

```bash
python rag_library.py ask "患者接受了什么手术？" \
  --library rag_library \
  --retrieve-only \
  --show-hierarchy
```

The default reranker is `BAAI/bge-reranker-base`. Disabling it is permitted only as an explicit diagnostic comparison:

```bash
python rag_library.py ask "患者接受了什么手术？" \
  --library rag_library \
  --retrieve-only \
  --reranker-model none
```

## 3. Calibrate the relevance threshold

Create a JSONL file containing real question/passage pairs from your intended documents and query distribution:

```json
{"question":"患者接受了什么手术？","passage":"患者在全身麻醉下行机器人辅助全髋关节置换术。","relevant":true}
{"question":"患者接受了什么手术？","passage":"术前给予患者焦虑评估与心理护理。","relevant":false}
```

Use substantially more than four examples in real evaluation. Include:

- clearly relevant passages;
- hard negatives mentioning the same disease or treatment but not answering the question;
- questions whose answer is absent;
- Chinese, English, OCR-noisy, fact, summary and ward-round-report queries in proportions resembling deployment.

Then run:

```bash
python rag_library.py calibrate-threshold "/path/to/clinical_calibration.jsonl" \
  --library rag_library \
  --minimum-precision 0.90
```

The command chooses the highest-recall distance cutoff satisfying the requested precision. If none does, it saves the best F0.5 cutoff and prints a warning.

For clinical-mode retrieval, enforce calibration:

```bash
python rag_library.py ask "患者接受了什么手术？" \
  --library rag_library \
  --retrieve-only \
  --require-calibrated-threshold
```

## 4. Generate locally with Qwen

The default local model folder remains `~/Desktop/qwen`. Override it with `--qwen-model-path` or `QWEN_MODEL_PATH`.

```bash
python rag_library.py ask "患者接受了什么手术？" \
  --library rag_library \
  --generator qwen \
  --qwen-device cpu \
  --require-calibrated-threshold
```

Qwen context packing retains complete source blocks. It does not cut a source in half. If even Source 1 cannot fit, the command stops with a clear error instead of silently corrupting the citation context.

## 5. Use GPT only with explicit authorization

```bash
export OPENAI_API_KEY="your-key"
python rag_library.py ask "患者接受了什么手术？" \
  --library rag_library \
  --generator gpt \
  --allow-external-generation \
  --require-calibrated-threshold
```

Without `--allow-external-generation`, the program refuses to transmit the evidence even if an API key is present.

## 5A. Use Claude only with explicit authorization

Use an official Anthropic API key from the issuing account. Never store the key in source code, a committed `.env` file, command history, documents or prompts. Export it for the current terminal session and specify an exact model ID enabled for that Anthropic account:

```bash
read -s "ANTHROPIC_API_KEY?Paste replacement Anthropic key: "
export ANTHROPIC_API_KEY
echo
export ANTHROPIC_MODEL="your-enabled-claude-model-id"

python rag_library.py ask "患者接受了什么手术？" \
  --library rag_library \
  --generator claude \
  --claude-model "$ANTHROPIC_MODEL" \
  --claude-max-tokens 1000 \
  --allow-external-generation \
  --grounding-attempts 2
```

Claude uses the same exact-quote grounding validator and retry/withhold behavior as GPT and Qwen. For `ward-round`, the default `--claude-max-tokens` is 1,800. The API model is intentionally not hard-coded because model availability belongs to the provider account and changes independently of this repository.

## 6. Inspect division profiles and compiled prompts

List every implemented canonical profile:

```bash
python rag_library.py list-divisions
```

Compile the Orthopedics `04.03` prompt using the synthetic fixture without loading Chroma, embeddings or a generator:

```bash
python rag_library.py prompt-debug \
  --patient-id SYNTH-P001 \
  --encounter-id SYNTH-E001 \
  --division-code 04.03 \
  --as-of 2026-08-05T08:00:00-04:00 \
  --evidence-json examples/orthopedics_evidence.json
```

The trace shows the base prompt version, family, division profile, covered facets, missing facets, source count and output schema. Runtime patient data is appended in the user message and never changes the static system prefix.

## 7. Generate a division-based ward-round report

After adding metadata sidecars, rebuilding the index and calibrating its threshold:

```bash
python rag_library.py ward-round \
  --patient-id P-001 \
  --encounter-id E-001 \
  --division-code 04.03 \
  --as-of 2026-08-05T08:00:00-04:00 \
  --report-type morning_round \
  --library "/path/to/rag_library" \
  --require-calibrated-threshold \
  --emit-prompt-trace
```

Ward-round retrieval is hard-filtered to the requested patient, encounter and active-document status. Evidence without a valid `event_time`, or evidence after `--as-of`, is withheld from the generated prompt. Retrieval runs independently for each required division facet and selects sources by coverage.

The default local Qwen output allowance is 1,400 tokens for ward-round reports. If the complete compiled prompt does not fit, generation stops with an explicit error rather than silently dropping a required source.

The model is still asked to emit the complete JSON report instance. Before strict validation, Python replaces only the deterministic application-owned envelope (`schema_version`, patient ID, encounter ID, division code, cutoff time and report type) with values from the validated request. It does not repair, invent or relax any clinical statement, quote, source, date, facet or plan.

## 8. Taxonomy and profile governance

The canonical codes follow the National Health Commission *Medical Institution Diagnosis and Treatment Subject Catalog* ([official coded government publication](https://wsjkw.cq.gov.cn/ztzl_242/fzjs/gz/gwybmgz/202006/t20200601_7527761_wap.html)). Local ward names are aliases only. In particular, Orthopedics is `04.03` under Surgery `04`; it is not selected from fracture or other disease terms.

Profile changes should be small, versioned and reviewed by an appropriately qualified clinician from that division. Add a failing fixture and regression test before changing a division rule or example. Do not add disease-specific system profiles; diseases belong in retrieved patient evidence and the active problem list.

## Tests

The included logic tests do not download models or require Chroma:

```bash
python -m unittest discover -s tests -v
```

They cover:

- threshold selection;
- token-window clamping and document-end sampling;
- the previous fallback suppression failure;
- exact-quote grounding;
- rejection of invented numbers and nonexistent quotes.
- all 34 authoritative first-level division profiles;
- Internal Medicine and Surgical subprofile routing;
- explicit clinical metadata sidecars;
- division prompt compilation and patient-data placement;
- facet-aware evidence selection;
- report cutoff enforcement and structured report grounding.

## Remaining clinical validation requirement

No code change can prove clinical accuracy by itself. Before deployment, evaluate retrieval recall, precision, abstention accuracy and claim faithfulness on a held-out set reviewed by qualified clinicians. The program records whether the distance cutoff was calibrated, but the quality and representativeness of that calibration set remain your responsibility.
