import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

import main


class RagSearchTests(unittest.TestCase):
    def test_pdf_search_returns_relevant_page_citation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            knowledge_dir = Path(temp_dir)
            pdf_path = knowledge_dir / "handbook.pdf"
            with pymupdf.open() as pdf:
                first_page = pdf.new_page()
                first_page.insert_text((72, 72), "General enrollment information.")
                second_page = pdf.new_page()
                second_page.insert_text(
                    (72, 72), "Core subject: Advanced Mathematics for Computing."
                )
                pdf.save(pdf_path)

            with patch.object(main, "KNOWLEDGE_DIR", knowledge_dir):
                index = main.build_rag_index()

            with patch.object(main, "RAG_INDEX", index):
                result = main.rag_search.invoke(
                    {"query": "Core subject Advanced Mathematics Computing"}
                )

        self.assertIn("[Source: handbook.pdf, Page: 2]", result)
        self.assertIn("Advanced Mathematics for Computing", result)


if __name__ == "__main__":
    unittest.main()
