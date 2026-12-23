"""Automated tests for core RAG modules (and FastAPI endpoints when installed).

Run with:
    FAKE_MODELS=1 python3 -m unittest discover -s tests -v
or:
    FAKE_MODELS=1 pytest -v
"""
import importlib.util
import os
import shutil
import tempfile
import unittest

os.environ["FAKE_MODELS"] = "1"

from app import chunker, config as C, images, llm, rag, store

C.FAKE_MODELS = True


class TestChunker(unittest.TestCase):
    def test_respects_section_and_pages(self):
        pages = [
            {
                "page": 1,
                "text": (
                    "11.1 Production of Sound\n"
                    "Sound is produced by vibrating objects. " * 12
                    + "\n11.2 Propagation of Sound\n"
                    + "Sound travels through a medium as compressions and rarefactions. " * 12
                ),
            }
        ]
        chunks = chunker.chunk_pages(pages, target_words=60, overlap_words=15)
        self.assertGreaterEqual(len(chunks), 2)
        sections = {c["section"] for c in chunks}
        self.assertIn("11.1 Production of Sound", sections)
        self.assertIn("11.2 Propagation of Sound", sections)
        for c in chunks:
            self.assertEqual(c["pages"], [1])

    def test_overlap_carries_context_across_boundary(self):
        sentences = [f"Sentence number {i} explains how sound waves move through air." for i in range(1, 20)]
        pages = [{"page": 2, "text": " ".join(sentences)}]
        chunks = chunker.chunk_pages(pages, target_words=50, overlap_words=20)
        self.assertGreaterEqual(len(chunks), 2)
        # Overlap means the last sentence of chunk 0 should also appear in chunk 1
        last_sent_c0 = chunks[0]["text"].split(".")[-2].strip()
        self.assertIn(last_sent_c0, chunks[1]["text"])


class TestStoreSecurity(unittest.TestCase):
    def test_blocks_path_traversal(self):
        for bad_id in ["../../etc", "../secret", "a/b", "id with space", ""]:
            with self.assertRaises(ValueError):
                store.tdir(bad_id)

    def test_save_and_reload_from_disk(self):
        tmp_dir = tempfile.mkdtemp()
        old_dir = C.DATA_DIR
        C.DATA_DIR = tmp_dir
        try:
            chunks = [{"id": "c000", "text": "Sound is produced by vibration.", "pages": [1], "section": "11.1"}]
            vecs = llm.embed(["search_document: " + chunks[0]["text"]])
            store.save("abc123", chunks, vecs, filename="sound.pdf", sha256="deadbeef", pages=1)
            store.clear_cache()  # simulate server restart
            loaded = store.load("abc123")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded[0][0]["id"], "c000")
            self.assertIsNotNone(store.find_by_hash("deadbeef"))
        finally:
            C.DATA_DIR = old_dir
            shutil.rmtree(tmp_dir, ignore_errors=True)


class TestRAGAndImages(unittest.TestCase):
    def test_refusal_gate_skips_llm_and_returns_no_image(self):
        chunks = [
            {"id": "c000", "text": "A vibrating school bell produces sound waves in air.", "pages": [1], "section": "11.1"}
        ]
        vecs = llm.embed(["search_document: " + chunks[0]["text"]])
        res = rag.answer("cricket world cup winner", chunks, vecs)
        self.assertFalse(res["grounded"])
        self.assertEqual(res["answer"], rag.REFUSAL_TEXT)

        items = images.load_images()
        iv = images.build_image_index(items)
        img = images.pick_image("cricket world cup winner", res["answer"], items, iv, grounded=res["grounded"])
        self.assertIsNone(img)

    def test_all_six_images_exist_and_match_metadata(self):
        items = images.load_images()
        self.assertEqual(len(items), 6)
        iv = images.build_image_index(items)
        self.assertEqual(iv.shape[0], 6)

    def test_bell_question_picks_bell_image(self):
        items = images.load_images()
        iv = images.build_image_index(items)
        img = images.pick_image(
            "How does a school bell produce sound vibration?",
            "When a school bell is struck, it vibrates and produces sound.",
            items,
            iv,
            grounded=True,
            min_sim=0.1,
        )
        self.assertIsNotNone(img)
        self.assertEqual(img["id"], "img_001")

    def test_hybrid_retrieve_runs(self):
        chunks = [
            {"id": "c000", "text": "Sound travels via compression and rarefaction.", "pages": [3], "section": "11.2"},
            {"id": "c001", "text": "An echo happens due to reflection of sound.", "pages": [8], "section": "11.3"},
        ]
        vecs = llm.embed(["search_document: " + c["text"] for c in chunks])
        hits = rag.retrieve("echo reflection", chunks, vecs, k=2, use_hybrid=True)
        self.assertEqual(hits[0][0], 1)


@unittest.skipUnless(importlib.util.find_spec("fastapi"), "fastapi not installed in this environment")
class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from app.main import app
        cls.client = TestClient(app)

    def test_health_endpoint(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["mode"], "fake_models")

    def test_reject_fake_pdf_magic_bytes(self):
        r = self.client.post("/upload", files={"file": ("notes.pdf", b"not a real pdf", "application/pdf")})
        self.assertEqual(r.status_code, 400)

    def test_reject_non_pdf_extension(self):
        r = self.client.post("/upload", files={"file": ("notes.txt", b"%PDF-1.4", "text/plain")})
        self.assertEqual(r.status_code, 400)

    def test_chat_unknown_topic_returns_404(self):
        r = self.client.post("/chat", json={"topicId": "doesnotexist", "question": "What is sound?"})
        self.assertEqual(r.status_code, 404)

    def test_chat_invalid_topic_returns_400(self):
        r = self.client.post("/chat", json={"topicId": "../etc", "question": "What is sound?"})
        self.assertEqual(r.status_code, 400)

    def test_chat_empty_question_returns_422(self):
        r = self.client.post("/chat", json={"topicId": "abc123", "question": "   "})
        self.assertEqual(r.status_code, 422)


if __name__ == "__main__":
    unittest.main()
