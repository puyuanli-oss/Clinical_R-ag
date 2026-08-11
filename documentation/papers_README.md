# `papers/` input contract

Place deployment documents in this directory before running ingestion. Supported source formats are plain text (`.txt`, `.md`) and PDF; scanned PDFs require the optional OCR dependencies.

For patient-specific ward-round retrieval, add an adjacent metadata sidecar named `<document-name>.meta.json`. For example, `progress-note.pdf` requires `progress-note.pdf.meta.json`. Start from `../examples/clinical_note.txt.meta.json.example` and supply an explicit patient ID, encounter ID, event time with UTC offset, source kind, canonical division code, and document status.

Do not infer identity, encounter, time, or division from filenames or diagnosis text. Do not commit or distribute identifiable clinical records. The release archive intentionally contains no papers or patient data beyond this handling guide.

From the v3 project root, ingest this directory with:

```bash
python rag_library.py ingest \
  --documents papers \
  --library rag_library \
  --ocr auto
```
