import unittest

from langchain_core.documents import Document

from retrieval import bm25_rank, hybrid_rerank, reciprocal_rank_fusion, tokenize


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.module_document = Document(
            page_content="CS403.3 Artificial Intelligence is a core module.",
            metadata={"source": "handbook.pdf", "page": 14},
        )
        self.guidelines_document = Document(
            page_content="The Computer Science programme follows ACM and IEEE guidelines.",
            metadata={"source": "handbook.pdf", "page": 12},
        )
        self.documents = [self.guidelines_document, self.module_document]

    def test_tokenizer_preserves_academic_module_codes(self):
        self.assertIn("cs403.3", tokenize("CS403.3 Artificial Intelligence"))

    def test_bm25_ranks_exact_module_code_match_first(self):
        ranked = bm25_rank("CS403.3", self.documents)
        self.assertIs(ranked[0][0], self.module_document)

    def test_reciprocal_rank_fusion_combines_both_lists(self):
        fused = reciprocal_rank_fusion(
            [
                [self.guidelines_document, self.module_document],
                [self.module_document, self.guidelines_document],
            ]
        )
        self.assertEqual(
            fused[("handbook.pdf", "12", self.guidelines_document.page_content)],
            fused[("handbook.pdf", "14", self.module_document.page_content)],
        )

    def test_hybrid_reranking_can_promote_keyword_match(self):
        hits = hybrid_rerank(
            "CS403.3",
            self.documents,
            [
                (self.guidelines_document, 0.1),
                (self.module_document, 0.2),
            ],
            k=2,
            candidate_k=2,
        )
        self.assertIs(hits[0].document, self.module_document)
        self.assertEqual(hits[0].bm25_rank, 1)


if __name__ == "__main__":
    unittest.main()
