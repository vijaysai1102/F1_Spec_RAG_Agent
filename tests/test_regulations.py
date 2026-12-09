from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
import pymupdf
import requests
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cli
import ingestion
from rag_agent import F1RAGAgent
from regulations import PROJECT_DIR, RULEBOOKS, resolve_seasons, source_url
from up_to_date_skill import UpToDateAnswerSkill, WebSource


def evidence(year: int) -> Document:
    rulebook = RULEBOOKS[year]
    return Document(
        page_content=f"Test evidence for {year}.",
        metadata={
            "season": year, "issue": rulebook.issue, "page": 3,
            "source": rulebook.url, "article": "C5.4.3", "future_years": False,
        },
    )


class LocalTestEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [1.0, float(len(text)), float(text.count("engine"))]


class SeasonScopeTests(unittest.TestCase):
    def test_defaults_and_explicit_years(self):
        self.assertEqual(resolve_seasons("What is the wheelbase?"), (2026,))
        self.assertEqual(resolve_seasons("What is the wheelbase?", 2027), (2027,))
        self.assertEqual(resolve_seasons("2027 chassis", 2026), (2027,))
        self.assertEqual(resolve_seasons("2027 versus 2026 versus 2027"), (2027, 2026))
        self.assertEqual(resolve_seasons("Compare 2025 and 2027"), (2025, 2027))
        self.assertEqual(resolve_seasons("What does the 12026 mm value mean?"), (2026,))

    def test_comparison_retrieves_both_editions_and_prioritizes_explicit_article(self):
        agent = F1RAGAgent()
        agent._llm = Mock()
        agent._llm.invoke.return_value = AIMessage(content="Cited answer")
        indexes = {year: Mock() for year in RULEBOOKS}
        for year, index in indexes.items():
            index.similarity_search.return_value = [evidence(year)]

        question = "Compare article C5.4.3 in 2026 and 2027"
        with patch("rag_agent.open_rulebook_index", side_effect=lambda rulebook: indexes[rulebook.season]):
            response = agent.query(question)

        self.assertEqual(response["answer"], "Cited answer")
        self.assertEqual([doc.metadata["season"] for doc in response["context"]], [2026, 2027])
        for year, index in indexes.items():
            index.similarity_search.assert_any_call(question, k=3, filter={"article": "C5.4.3"})
            prompt = agent._llm.invoke.call_args.args[0][1].content
            self.assertIn(RULEBOOKS[year].title, prompt)
            self.assertIn(source_url(evidence(year).metadata), prompt)

    def test_unsupported_year_does_not_query_another_season_or_gemini(self):
        agent = F1RAGAgent()
        with patch("rag_agent.open_rulebook_index") as index, patch("rag_agent.ChatGoogleGenerativeAI") as llm:
            response = agent.query("What is the 2025 fuel limit?")
        self.assertIn("No FIA technical rulebook is indexed for 2025", response["answer"])
        self.assertEqual(response["context"], [])
        index.assert_not_called()
        llm.assert_not_called()


class IngestionTests(unittest.TestCase):
    def test_interrupted_build_recovers_and_ignores_legacy_collection(self):
        with TemporaryDirectory(ignore_cleanup_errors=sys.platform == "win32") as folder:
            directory = Path(folder)
            rulebook = RULEBOOKS[2027]
            pdf_path = directory / rulebook.filename
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((72, 72), "ARTICLE C1: GENERAL PRINCIPLES  2")
                page = pdf.new_page()
                page.insert_text((72, 72), "ARTICLE C1: GENERAL PRINCIPLES")
                page.insert_text((72, 96), "C1.1 The engine must comply.")
                page.insert_text((72, 120), "Editorial comment only.", color=(0, 0.5, 0))
                page.insert_text((72, 144), "C1.2 Binding revision.", color=(0.7, 0, 0.7))
                pdf.save(pdf_path)
            rulebook = replace(
                rulebook, first_rule_page=2, sha256=sha256(pdf_path.read_bytes()).hexdigest()
            )
            index_root = directory / "legacy" / "technical"
            client = chromadb.PersistentClient(path=str(index_root.parent))
            client.create_collection("langchain", embedding_function=None)
            settings = {
                "index_directory": index_root, "download_directory": directory,
                "embeddings": LocalTestEmbeddings(),
            }

            add_documents = Chroma.add_documents

            def fail_after_one(store, documents, **kwargs):
                if kwargs["ids"] != ["0"]:
                    raise RuntimeError("Simulated interruption")
                return add_documents(store, documents, **kwargs)

            with (
                patch.object(ingestion, "BATCH_SIZE", 1),
                patch.object(Chroma, "add_documents", autospec=True, side_effect=fail_after_one),
                self.assertRaisesRegex(RuntimeError, "Simulated interruption"),
            ):
                ingestion.open_rulebook_index(rulebook, **settings)

            store = ingestion.open_rulebook_index(rulebook, **settings)
            indexed = store.get(include=["documents", "metadatas"])
            self.assertEqual(len(indexed["ids"]), 3)
            self.assertTrue(all(meta["season"] == 2027 and meta["page"] == 1 for meta in indexed["metadatas"]))
            self.assertIn("C1.2 Binding revision.", indexed["documents"])
            self.assertNotIn("Editorial comment", "\n".join(indexed["documents"]))
            self.assertEqual(client.get_collection("langchain").count(), 0)
            with patch.object(ingestion, "download_rulebook") as download:
                reopened = ingestion.open_rulebook_index(rulebook, **settings)
                self.assertEqual(reopened.get(include=[])["ids"], indexed["ids"])
                download.assert_not_called()

    def test_wrong_download_is_rejected_and_missing_file_has_recovery_message(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            rulebook = RULEBOOKS[2026]
            response = Mock()
            response.iter_content.return_value = [b"not the FIA rulebook"]
            with patch("ingestion.requests.get") as get:
                get.return_value.__enter__.return_value = response
                with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                    ingestion.download_rulebook(rulebook, directory)
                get.side_effect = requests.ConnectionError("offline")
                with self.assertRaisesRegex(RuntimeError, "Save the official PDF"):
                    ingestion.download_rulebook(rulebook, directory)
            self.assertEqual(list(directory.iterdir()), [])

    def test_struck_text_is_excluded(self):
        self.assertFalse(ingestion.is_binding_span({"color": 0, "char_flags": 1}))
        self.assertTrue(ingestion.is_binding_span({"color": 0xFF00FF, "char_flags": 0}))
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            revision_color = (0.6, 0, 0.8)
            page.insert_text((72, 96), "Keep this. Deleted text.", color=revision_color)
            start = 72 + pymupdf.get_text_length("Keep this. ")
            end = 72 + pymupdf.get_text_length("Keep this. Deleted text.")
            for height in (91.9, 93.1):
                page.draw_rect((start, height, end, height + 0.6), color=None, fill=revision_color)
            self.assertEqual(ingestion.extract_page_text(page, "2026-10-19"), "Keep this.")


class InterfaceTests(unittest.TestCase):
    def test_cli_uses_default_season_and_prints_source_link(self):
        with patch("cli.F1RAGAgent") as agent, patch.object(cli.console, "input", side_effect=["wheelbase", "exit"]):
            agent.return_value.query.return_value = self.answer(2027)
            with cli.console.capture() as capture:
                cli.run_cli(2027)
        agent.return_value.query.assert_called_once_with("wheelbase", season=2027)
        self.assertIn(RULEBOOKS[2027].title, capture.get())
        self.assertIn(source_url(evidence(2027).metadata), capture.get())

    def test_streamlit_selector_chat_sources_and_clear(self):
        with patch("rag_agent.F1RAGAgent.query", return_value=self.answer(2027)) as query:
            app = AppTest.from_file(str(PROJECT_DIR / "src" / "app.py")).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox[0].value, 2026)
            app.selectbox[0].select(2027).run()
            app.chat_input[0].set_value("wheelbase").run()
            query.assert_called_once_with("wheelbase", season=2027)
            self.assertFalse(app.exception)
            self.assertTrue(any(source_url(evidence(2027).metadata) in item.value for item in app.markdown))
            app.selectbox[0].select(2026).run()
            self.assertEqual(len(app.chat_message), 2)
            app.button[0].click().run()
            self.assertEqual(len(app.chat_message), 0)

    @staticmethod
    def answer(year: int) -> dict:
        return {
            "answer": "Cited answer", "context": [evidence(year)],
            "skill_active": False, "web_sources": [], "skill_error": None,
        }


class LiveSourcesTests(unittest.TestCase):
    def test_unavailable_providers_do_not_block_regulation_answers(self):
        skill = UpToDateAnswerSkill()
        with patch("up_to_date_skill.requests.get", side_effect=requests.ConnectionError):
            result = skill.run("latest 2027 power unit update", seasons=(2027,))
        self.assertTrue(result.active)
        self.assertTrue(result.error)
        self.assertEqual(result.sources, [])
        self.assertFalse(skill.should_activate("What is renewal?"))

    def test_article_season_uses_the_summary_and_ignores_the_rss_date(self):
        source = WebSource(
            "F1 fuel flow", "https://fia.com/news/example",
            "Mon, 19 Oct 2026 00:00:00 GMT | Fuel flow for the 2027 F1 season",
        )
        self.assertTrue(UpToDateAnswerSkill._matches_seasons(source, (2027,)))
        self.assertFalse(UpToDateAnswerSkill._matches_seasons(source, (2026,)))
