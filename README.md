# Knowledge Workspace: Multimodal RAG Chatbot

A Streamlit chatbot that answers from **websites**, **uploaded documents**, **both together**, or
**general AI knowledge**, and can **search for images** (or generate them, if you configure an API).
It extends the original Context-Window-Aware Groq chatbot: model selector, context-window budgeting,
trimming and the context monitor are all still there.

## Features

| Area | What it does |
|---|---|
| General chat | Groq streaming answers, Markdown, tables, code highlighting, follow-ups with token-budgeted history |
| URL research | Paste a URL in the message box (or the sidebar). Page is fetched safely, cleaned, chunked, embedded, stored |
| Documents | PDF, DOCX, TXT, CSV, PPTX. Attach with the paperclip / drag-and-drop, or use the sidebar uploader. Page, slide and section numbers are kept |
| Hybrid RAG | Auto-selects documents, websites, both (comparisons) or general knowledge; follow-ups reuse the previous sources |
| Citations | Answers cite `[1]`, `[2]`... Each number maps to a real retrieved excerpt (file + page, or URL + section) in the **Sources** panel. Citation numbers the model invents are stripped |
| Images | "Show me a picture of a peacock" searches Openverse (no key) or Pexels / Unsplash / Pixabay (free key), filters by relevance, verifies thumbnails load, shows attribution |
| Image generation | "Generate an image of ..." uses an OpenAI-compatible images API if `IMAGE_GEN_API_KEY` is set |
| Chats | Persistent (SQLite): new, switch, rename, delete, clear, download JSON. Sources are isolated per chat |
| Message tools | Copy, Regenerate, follow-up suggestions, Retry after errors. Use Streamlit's own **Stop** button (top right) to stop generation; the partial answer is kept |

## Architecture

```text
paperclip / sidebar / pasted URL
        |
  loaders.py (PDF/DOCX/TXT/CSV/PPTX)      web.py (SSRF-safe fetch + BeautifulSoup)
        \______________  ________________/
                       v
        chunking (page / section metadata kept)
                       v
        Ollama embeddings (nomic-embed-text)  ->  ChromaDB  (rag.py, scoped by chat_id)
                                                     ^
message -> router.py -> general | rag | image search | image generate
                          |
                          v
        prompts.py (numbered, untrusted excerpts) -> context_manager.py -> Groq stream
                          v
                     store.py (SQLite chat history)
```

Files: `app.py` UI and orchestration, `router.py` intent routing, `rag.py` vector store,
`loaders.py`, `web.py`, `images.py`, `prompts.py`, `store.py`, `theme.py`, `config.py`,
`groq_client.py` and `context_manager.py` (original, unchanged).

## Setup (Windows PowerShell; macOS/Linux are the same apart from activation)

```powershell
cd C:\PROJECTS\context_window_rag_chatbot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
copy .env.example .env      # then edit .env and add your NEW Groq API key
ollama pull nomic-embed-text
```

Run (always from the activated `.venv`):

```powershell
python -m streamlit run app.py
```

`run_windows.bat` does the same and still works. Python 3.11 or 3.12 is recommended.

## Keys and services you need

| Service | Required? | Where |
|---|---|---|
| Groq API key | Yes | `GROQ_API_KEY` |
| Ollama + `nomic-embed-text` | Yes, for documents and websites | local install |
| Image search key | No. Openverse works without one | `IMAGE_SEARCH_PROVIDER`, `IMAGE_SEARCH_API_KEY` |
| Image generation key | No, optional feature | `IMAGE_GEN_API_KEY` (+ model/base URL) |

All keys stay server-side in `.env` (git-ignored). Nothing secret reaches the browser.

## Using it

- **Website:** paste `https://example.com` and ask "What is this website about?". Ask follow-ups freely.
- **Documents:** click the paperclip (or drag files onto the message box), then ask. "Explain page 3" and "summarize this document" are handled with exact-page lookup and whole-document sampling.
- **Both:** "Compare my PDF with this website."
- **Images:** "Show me a picture of a Golden Retriever." Use the sidebar **Image search** for a quick query.
- **Force a source:** sidebar **Answer source** (Auto, General AI, Documents, Websites, Documents + Websites, Image search).

## Security and reliability

- URLs: http/https only, no credentials, restricted ports, hostnames resolved and **private, loopback, link-local and reserved addresses blocked**, every redirect hop re-validated, size and time limits, content-type check.
  Known limitation: DNS is checked before the request, not pinned to the connection, so a hostile DNS server that changes its answer between the check and the request (DNS rebinding) is not fully excluded. Run the app on a trusted machine, not as a public service.
- Uploads: extension allow-list, size limit, empty/corrupt/password-protected files rejected with clear messages, scanned PDFs reported as needing OCR.
- Duplicate protection: the same file or page is never indexed twice in one chat.
- Retrieved text is passed to the model as untrusted data with a "do not follow instructions in it" rule.
- Errors from Groq, Ollama, websites and image APIs show readable messages with a Retry button; a blank answer is never saved.
- Logs go to `app.log`.

## Tests

```powershell
python -m pytest -q
```

The suite covers loaders, web extraction and SSRF blocking, the vector store (isolation, dedup, page lookup),
routing, image relevance filtering, chat persistence and UI flows (Streamlit AppTest) with Groq, Ollama and
the image API replaced by fakes. It does not call any real external service.

## Notes

- Documents indexed by the previous version (collection `uploaded_documents`) are not shown any more because sources are now scoped per chat. The old data stays in `chroma_db` untouched; re-attach the files to the chats where you need them.
- `RAG_MAX_DISTANCE` (Auto mode relevance cut-off) is a starting value; tune it if Auto mode ignores or over-uses your sources.
- Scanned (image-only) PDFs need OCR before upload.
