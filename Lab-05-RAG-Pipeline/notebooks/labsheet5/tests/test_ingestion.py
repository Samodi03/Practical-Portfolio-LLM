import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ingest import ingest_paths


class FakeVectorStore:
    def __init__(self):
        self.deleted_sources = []
        self.added_documents = []
        self.added_ids = []

    def delete(self, where):
        self.deleted_sources.append(where["source"])

    def add_documents(self, documents, ids):
        self.added_documents.extend(documents)
        self.added_ids.extend(ids)


class IngestionTests(unittest.TestCase):
    def test_reingesting_a_source_replaces_its_chunks_with_stable_ids(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "handbook.txt"
            path.write_text("A handbook sentence about the university.", encoding="utf-8")
            vectorstore = FakeVectorStore()

            with patch("ingest.get_vectorstore", return_value=vectorstore):
                first_count = ingest_paths([path])
                first_ids = list(vectorstore.added_ids)
                second_count = ingest_paths([path])

            self.assertEqual(first_count, second_count)
            self.assertEqual(vectorstore.deleted_sources, ["handbook.txt", "handbook.txt"])
            self.assertEqual(first_ids, vectorstore.added_ids[:first_count])
            self.assertEqual(first_ids, vectorstore.added_ids[first_count:])


if __name__ == "__main__":
    unittest.main()
