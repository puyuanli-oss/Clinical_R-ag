import json
import tempfile
import unittest
from pathlib import Path

from clinical_rag.documents import load_clinical_metadata


class ClinicalMetadataTests(unittest.TestCase):
    def test_loads_explicit_patient_scope_from_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            document = Path(directory) / "note.txt"
            document.write_text("synthetic note", encoding="utf-8")
            sidecar = Path(str(document) + ".meta.json")
            sidecar.write_text(
                json.dumps(
                    {
                        "patient_id": "P-001",
                        "encounter_id": "E-001",
                        "event_time": "2026-08-05T06:00:00-04:00",
                        "source_kind": "progress_note",
                        "division_code": "04.03",
                    }
                ),
                encoding="utf-8",
            )
            metadata = load_clinical_metadata(document)
            self.assertEqual(metadata["patient_id"], "P-001")
            self.assertEqual(metadata["division_code"], "04.03")
            self.assertEqual(metadata["document_status"], "active")

    def test_rejects_unknown_metadata_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            document = Path(directory) / "note.txt"
            sidecar = Path(str(document) + ".meta.json")
            sidecar.write_text('{"unexpected":"value"}', encoding="utf-8")
            with self.assertRaises(RuntimeError):
                load_clinical_metadata(document)


if __name__ == "__main__":
    unittest.main()
