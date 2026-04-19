# Agentic Research Assistant

An autonomous, multi-node research agent built with **LangGraph** that decomposes complex queries, searches the live web, scrapes and vectorizes pages with **RAG (Retrieval-Augmented Generation)**, synthesizes structured Markdown reports, and self-reviews its own output for quality — all through a clean **Streamlit** interface.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
  - [Node Pipeline](#node-pipeline)
  - [Conditional Review Loop](#conditional-review-loop)
- [How RAG Works in This System](#how-rag-works-in-this-system)
  - [Scraping](#1-scraping)
  - [Chunking](#2-chunking)
  - [Embedding & Indexing](#3-embedding--indexing)
  - [Semantic Retrieval](#4-semantic-retrieval)
  - [Augmented Generation](#5-augmented-generation)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Environment Variables](#environment-variables)
- [Usage](#usage)
- [State Schema](#state-schema)
- [Node Details](#node-details)
- [Tool Details](#tool-details)
- [Limitations](#limitations)
- [License](#license)

---

## Features

- **Query Decomposition** — Automatically breaks a broad research topic into 3–5 targeted sub-questions.
- **Live Web Search** — Searches the internet in real-time via the Tavily API to find current, relevant data.
- **Deep Web Scraping** — Visits the top URLs from search results and extracts clean, readable text using BeautifulSoup.
- **RAG Pipeline** — Chunks scraped text, embeds it into a FAISS vector store, and retrieves only the most relevant passages for each sub-question.
- **Structured Report Synthesis** — Generates a professional Markdown report with an Executive Summary, Detailed Findings, Key Insights, and a numbered References section.
- **Automated Quality Review** — A dedicated Reviewer node validates the draft against coverage, citation, and structural criteria. If the report fails review, the agent automatically loops back to gather more data (up to 2 revision cycles).
- **Streamlit UI** — A minimal, dark-themed interface inspired by shadcn/ui for inputting queries, tracking node progress in real-time, viewing reports, and downloading them.

---

## Architecture

### Node Pipeline

The agent is built as a **LangGraph StateGraph** with five sequential nodes. Each node reads from and writes to a shared state object that persists across the entire execution.

```
┌─────────┐    ┌────────────┐    ┌──────────┐    ┌──────────────┐    ┌──────────┐
│ Planner │───▶│ Researcher │───▶│ Scraper  │───▶│ Synthesizer  │───▶│ Reviewer │
└─────────┘    └────────────┘    └──────────┘    └──────────────┘    └──────────┘
  Llama 3.1      Tavily API       BS4 + FAISS      Llama 3.3          Llama 3.1
  8B instant                      RAG Pipeline      70B versatile      8B instant
```

| Node | Model / Tool | Responsibility |
|------|-------------|----------------|
| **Planner** | Llama 3.1 8B | Decomposes the user query into 3–5 searchable sub-questions |
| **Researcher** | Tavily Search API | Executes web searches for each sub-question, collects titles, URLs, and snippets |
| **Scraper** | BeautifulSoup + FAISS | Visits top URLs, extracts text, chunks it, embeds into a vector store, and retrieves relevant passages |
| **Synthesizer** | Llama 3.3 70B | Writes the structured Markdown report from all gathered context |
| **Reviewer** | Llama 3.1 8B | Evaluates the draft for completeness, citations, and structure; returns PASS or FAIL with feedback |

### Conditional Review Loop

After the Reviewer evaluates the draft, a **conditional edge** determines the next step:

```
Reviewer ──▶ PASS ──▶ END (output report)
         │
         └─▶ FAIL + revision_count < 2 ──▶ Researcher (re-search with feedback)
         │
         └─▶ FAIL + revision_count >= 2 ──▶ END (output best-effort report)
```

This prevents infinite loops while still allowing the agent to iteratively improve its output.

---

## How RAG Works in This System

RAG (Retrieval-Augmented Generation) is the core technique that prevents the LLM from hallucinating by grounding its output in real, retrieved data. Here is exactly how it operates at each stage:

### 1. Scraping

After the Researcher node returns a list of URLs from Tavily, the Scraper node visits each URL using `requests` and parses the HTML with **BeautifulSoup**. It strips out non-content elements (scripts, styles, navigation, footers, forms, sidebars) and extracts only the visible body text.

```python
# Simplified scraping logic
soup = BeautifulSoup(response.text, "html.parser")
for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
    tag.decompose()
text = soup.get_text(separator="\n", strip=True)
```

### 2. Chunking

Raw scraped text from a single page can be thousands of words long. Feeding all of it to the LLM would be wasteful and exceed token limits. Instead, the text is split into **chunks of ~400 words each**:

```python
def chunk_text(text, chunk_size=400):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        if len(chunk) > 50:  # discard tiny fragments
            chunks.append(chunk)
    return chunks
```

### 3. Embedding & Indexing

Each chunk is converted into a dense vector using **HuggingFace's `sentence-transformers/all-MiniLM-L6-v2`** model. This model runs **locally** (no API calls, no cost). The resulting vectors are stored in a **FAISS** (Facebook AI Similarity Search) in-memory index for fast nearest-neighbor lookup.

```python
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
store = FAISS.from_documents(documents, embeddings)
```

The embedding model is loaded once and cached as a singleton to avoid re-initialization across multiple scraping calls.

### 4. Semantic Retrieval

For each sub-question from the Planner, the system queries the FAISS index to find the **top-k most semantically similar chunks** (default k=2). This means only the most relevant passages are selected, not the entire page.

```python
results = store.similarity_search(query, k=2)
```

Each retrieved chunk is tagged with its source URL:
```
[Source: https://example.com/article]
The retrieved passage text goes here...
```

### 5. Augmented Generation

The Synthesizer node receives all retrieved chunks (the `context_library`) plus the original search snippets. The LLM prompt explicitly instructs it to:
- Use **only** the provided context for factual claims
- Cite sources inline using `[Source: URL]` format
- State limitations clearly if information is unavailable
- Never hallucinate beyond the provided data

This is what makes it "retrieval-**augmented**" — the LLM's generation is constrained and grounded by the retrieved passages.

---

## Tech Stack

| Component | Technology | Cost |
|-----------|-----------|------|
| Orchestration | LangGraph (StateGraph) | Free / open-source |
| LLM (heavy) | Groq — Llama 3.3 70B Versatile | Free tier (30 RPM) |
| LLM (fast) | Groq — Llama 3.1 8B Instant | Free tier (30 RPM) |
| Web Search | Tavily API | Free tier (1,000 searches/month) |
| Web Scraping | BeautifulSoup4 + Requests | Free / open-source |
| Vector Store | FAISS (faiss-cpu) | Free / local |
| Embeddings | HuggingFace sentence-transformers | Free / local |
| Frontend | Streamlit | Free / open-source |

---

## Project Structure

```
genai_milestone2/
├── .env                          # API keys (git-ignored)
├── .gitignore
├── .streamlit/
│   └── config.toml               # Streamlit dark theme settings
├── requirements.txt              # Python dependencies
├── app.py                        # Streamlit UI entry point
├── agent/
│   ├── __init__.py
│   ├── state.py                  # AgentState TypedDict definition
│   ├── graph.py                  # LangGraph assembly & compilation
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── planner.py            # Query → sub-task decomposition
│   │   ├── researcher.py         # Sub-tasks → web search results
│   │   ├── scraper.py            # URLs → scraped text → FAISS → relevant chunks
│   │   ├── synthesizer.py        # Context → structured Markdown report
│   │   └── reviewer.py           # Draft → PASS/FAIL quality gate
│   └── tools/
│       ├── __init__.py
│       ├── search_tool.py        # Tavily search wrapper
│       └── scrape_tool.py        # BS4 scraper + FAISS RAG retriever
└── README.md
```

---

## Setup & Installation

### Prerequisites

- Python 3.9+
- A Groq API key ([console.groq.com](https://console.groq.com/) — free, no credit card)
- A Tavily API key ([app.tavily.com](https://app.tavily.com/) — free tier)

### Steps

```bash
# 1. Clone or navigate to the project
cd genai_milestone2

# 2. Create a virtual environment
python3 -m venv venv

# 3. Activate it
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Configure your API keys
# Open .env and replace the placeholder values (see next section)

# 6. Run the application
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## Environment Variables

Create or edit the `.env` file in the project root:

```env
GROQ_API_KEY=gsk_your_actual_groq_key_here
TAVILY_API_KEY=tvly-your_actual_tavily_key_here
```

| Variable | Where to Get It | What It Does |
|----------|----------------|--------------|
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com/) → API Keys → Create | Authenticates all LLM calls (Planner, Synthesizer, Reviewer) |
| `TAVILY_API_KEY` | [app.tavily.com](https://app.tavily.com/) → Dashboard | Authenticates web search queries in the Researcher node |

No other API keys are required. Embeddings and FAISS run entirely locally.

---

## Usage

1. Open `http://localhost:8501` in your browser.
2. Type a research topic into the input field (e.g., "What are the latest breakthroughs in quantum computing?").
3. Click **Start Research**.
4. Watch the execution graph update as each node completes.
5. Read the generated report directly in the browser.
6. Click **Download Document** to save the report as a `.md` file.

The sidebar displays:
- The 5-node architecture overview
- Current API connection status
- Recent query history for the session

---

## State Schema

The `AgentState` is a `TypedDict` that acts as the shared memory across all nodes:

| Field | Type | Purpose |
|-------|------|---------|
| `research_query` | `str` | The original user input |
| `task_list` | `list[str]` | Sub-questions generated by the Planner |
| `completed_tasks` | `list[str]` | Tracks which sub-tasks have been handled |
| `search_results` | `list[dict]` | Raw search results (title, url, snippet) |
| `scraped_urls` | `list[str]` | URLs already visited (avoids re-scraping on loops) |
| `context_library` | `Annotated[list[str], operator.add]` | Accumulated RAG-retrieved chunks (uses a reducer to append, not overwrite) |
| `citations` | `dict[str, str]` | Maps content snippets to their source URLs |
| `report_draft` | `str` | The current Markdown report |
| `revision_count` | `int` | Number of review cycles completed (max 2) |
| `reviewer_feedback` | `str` | Specific feedback from the Reviewer on what to improve |
| `status` | `str` | Current pipeline stage identifier |

The `context_library` field uses LangGraph's `Annotated` reducer pattern (`operator.add`), which means each node's output is **appended** to the existing list rather than replacing it. This is critical for the review loop — when the agent goes through a second research cycle, the new context accumulates alongside the original.

---

## Node Details

### Planner (`agent/nodes/planner.py`)
- **Model**: Llama 3.1 8B Instant (fast, low latency)
- **Input**: `research_query`
- **Output**: `task_list` (3–5 sub-questions as a JSON array)
- **Fallback**: If JSON parsing fails, falls back to using the original query as a single task

### Researcher (`agent/nodes/researcher.py`)
- **Tool**: Tavily Search API
- **Input**: `task_list` + `reviewer_feedback` (on retry loops)
- **Output**: `search_results` (list of {title, url, snippet} dicts)
- **Behavior on loop**: Appends the reviewer's feedback as an additional search query to fill gaps

### Scraper (`agent/nodes/scraper.py`)
- **Tools**: BeautifulSoup, FAISS, HuggingFace Embeddings
- **Input**: `search_results` (URLs), `task_list` (queries for retrieval)
- **Output**: `context_library` (relevant chunks), `citations` (chunk→URL mapping)
- **Limits**: Processes up to 6 URLs per cycle; skips already-scraped URLs on retry loops

### Synthesizer (`agent/nodes/synthesizer.py`)
- **Model**: Llama 3.3 70B Versatile (best for long-form generation)
- **Input**: `context_library`, `search_results`, `task_list`, `reviewer_feedback`
- **Output**: `report_draft` (structured Markdown)
- **Context window management**: Truncates context to ~12,000 chars and snippets to ~4,000 chars to avoid token overflow

### Reviewer (`agent/nodes/reviewer.py`)
- **Model**: Llama 3.1 8B Instant
- **Input**: `report_draft`, `task_list`, `research_query`
- **Output**: `status` (complete or needs_revision), `reviewer_feedback`, `revision_count`
- **Criteria**: Sub-topic coverage, citation presence, structural compliance, coherence
- **Decision logic**: Returns "PASS" or "FAIL: [specific feedback]"

---

## Tool Details

### Search Tool (`agent/tools/search_tool.py`)
- Wraps `TavilySearch` from `langchain-tavily`
- Returns up to 5 results per query
- Includes retry logic with a 2-second backoff on failure

### Scrape Tool (`agent/tools/scrape_tool.py`)
- `scrape_url(url)` — Fetches and parses HTML, strips non-content tags, returns clean text
- `chunk_text(text, chunk_size=400)` — Splits text into word-based chunks
- `retrieve_relevant_chunks(texts, query, k=3)` — Builds an ephemeral FAISS index and retrieves the top-k most relevant chunks
- Embedding model is cached as a module-level singleton to avoid reloading on every call

---

## Limitations

- **Groq free tier rate limits**: ~30 requests per minute. A single research query uses 5–10 LLM calls, which is well within limits for individual use, but rapid successive queries may hit throttling.
- **Tavily free tier**: 1,000 searches per month. Each research query uses 3–6 searches.
- **Scraping restrictions**: Some websites block automated requests (403 errors, CAPTCHAs). The scraper falls back gracefully and continues with other URLs.
- **Context window**: The Synthesizer truncates input to avoid exceeding Groq's token limits. Very broad research topics may lose some context.
- **No JavaScript rendering**: The scraper uses static HTML parsing. Single-page applications (SPAs) and JS-rendered content will not be extracted.

---

## License

This project is provided as-is for educational and research purposes.
