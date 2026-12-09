# F1 Regulations RAG Agent

Ask technical questions about the 2026 and 2027 FIA Formula 1 Technical Regulations (Section C) in a terminal or a Streamlit chat. Answers cite the season, article when available, and the official PDF page.

| Season | Indexed FIA rulebook |
| --- | --- |
| 2026 | [Section C, Issue 21, October 19, 2026](https://www.fia.com/system/files/documents/fia_2026_f1_regulations_-_section_c_technical_-_iss_21_-_2026-10-19.pdf) |
| 2027 | [Section C, Issue 04, October 19, 2026](https://www.fia.com/system/files/documents/fia_2027_f1_regulations_-_section_c_technical_-_iss_04_-_2026-10-19.pdf) |

## Setup

Use Python 3.11 or newer. From the repository root, install the dependencies in your Python environment.

~~~powershell
python -m pip install -r requirements.txt
~~~

Copy .env.example to .env and set GOOGLE_API_KEY. Set GEMINI_MODEL if you want to use a different Gemini model available to your API key. The default is gemini-3.5-flash-lite.

Build both indexes ahead of your first question.

~~~powershell
python src/ingestion.py
~~~

Use --season 2026 or --season 2027 to prepare one index. The CLI and Streamlit can also build the requested indexes on first use. The first build downloads the FIA PDFs and the local embedding model. If automatic PDF download fails, save the linked documents to data/downloads/fia-2026-section-c-issue-21.pdf and data/downloads/fia-2027-section-c-issue-04.pdf, then rerun ingestion.

New indexes are stored in vector_db/technical. Existing installations can build the new indexes directly alongside the original index.

## Usage

~~~powershell
python src/cli.py
python src/cli.py --season 2027
python -m streamlit run src/app.py
~~~

Questions default to 2026. Set a different default with --season in the CLI or **Regulation year** in Streamlit. A year named in a question takes priority. Mention both years to compare them.

- What is the wheelbase limit?
- How is the compression ratio measured under the 2027 rules?
- Compare compression-ratio testing under Article C5.4.3 in 2026 and 2027.

Prompts with words such as “latest” or “recent” can also check Formula 1 news feeds and DuckDuckGo for current information. The FIA PDFs support claims about binding technical rules. Check the [FIA regulations index](https://www.fia.com/regulation/category/110) for newer issues and other regulation sections.

## Tests

~~~powershell
python -m unittest discover -s tests -v
~~~
