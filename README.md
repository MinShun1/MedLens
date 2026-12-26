# MedLens

**Clinical Document Intelligence**

MedLens answers plain-language questions about 1,000 synthetic medical bills and discharge summaries. Every answer shows which records it used and how they were found.

![The MedLens Overview page](assets/screenshots/overview.png)

> **For education and research only.** MedLens does not provide medical diagnosis, treatment or professional advice, and has not been validated for clinical use. The records are synthetic.

**Contents:** [Project overview](#project-overview) · [Key features](#key-features) · [Tech stack](#tech-stack) · [Project structure](#project-structure) · [Installation and setup](#installation-and-setup) · [How to run](#how-to-run) · [Configuration](#configuration) · [How it works](#how-it-works) · [Important notes](#important-notes)

> **In a hurry?** The search index is included, so nothing has to be built. Follow the four steps in [Installation and setup](#installation-and-setup), then [start the app](#how-to-run). Without an API key you can still browse the records.

## Project overview

**The problem.** Medical records are often stored as scanned images. Their contents cannot be searched, and answering a simple question means opening files one by one.

**The approach.** MedLens turns the images into structured, searchable records, then uses retrieval-augmented generation (RAG). It finds the relevant records first, then asks a language model to answer from them.

## Key features

| Page | Purpose | Needs an API key |
| --- | --- | --- |
| **Overview** | What the collection contains, and a tour of the pipeline with real examples | No |
| **Assistant** | Ask a question. Each answer comes with the records behind it | Yes |
| **Documents** | Search and filter the records, open one, and see its closest neighbours | No |
| **Retrieval insights** | How each candidate record scored, and the exact text the model received | Yes |
| **System** | Status, models, settings, architecture and limitations | No |

- **Three ways to retrieve.** Naming a file looks it up exactly. Naming a patient uses a summary of all of that patient's records, plus the most relevant ones in full. Any other question uses semantic search.
- **A context budget.** The prompt is capped at 24,000 characters, even for a patient with more than 100 records.
- **Identifiers masked on screen.** Dates of birth show only the year, and medical record numbers only their last three digits.
- **Instructions kept apart from data.** Records are wrapped in tags that the model is told to treat as data.

| Assistant: the answer and its evidence | Documents: search, filters and one record |
| --- | --- |
| ![An answered question with its evidence panel](assets/screenshots/assistant.png) | ![The Documents page](assets/screenshots/documents.png) |
| **Retrieval insights: how the records scored** | **System: what is loaded and how it works** |
| ![The Retrieval insights page](assets/screenshots/retrieval.png) | ![The System page](assets/screenshots/system.png) |

## Tech stack

| Part | Technology |
| --- | --- |
| Interface | [Streamlit](https://streamlit.io), with a custom theme and stylesheet |
| Answers and structured extraction | Gemini 3.5 Flash-Lite, through the Google Gen AI SDK (`google-genai`) |
| Embeddings | Gemini Embedding 001, with 3,072 dimensions |
| Vector search | FAISS, with an exact `IndexFlatL2` index |
| OCR, offline pipeline only | Tesseract, through `pytesseract` and Pillow |
| Data and charts | NumPy, pandas, Altair |
| Storage | Files only: JSON, a FAISS index and pickled metadata. There is no database |
| Tests | pytest |

## Project structure

```text
MedLens/
├── app.py                        Entry point: navigation and shared layout
├── app_pages/                    One file per page
├── src/
│   ├── config.py                 Paths, models, limits, API key
│   ├── chatbot.py                Answer generation and error handling
│   ├── retrieval.py              The three retrieval routes and the context budget
│   ├── knowledge_base.py         Index, metadata, vectors and similarity
│   ├── patients.py, privacy.py   Patient summaries, masking of identifiers
│   ├── prompt.py, results.py     Instructions, and what an answer contains
│   ├── embedding.py, indexing.py Gemini client, FAISS index
│   ├── ui/                       Shared interface parts, charts and session state
│   ├── ocr.py, ocr_dataset.py    Pipeline step 1: read the images
│   ├── information_extraction.py, extraction_dataset.py   Step 2: extract the fields
│   └── build_index.py            Step 3: build the index
├── data/                         The 1,000 extracted records (JSON)
├── index/                        FAISS index and metadata, ready to use
├── assets/                       Stylesheet, logo and screenshots
├── docs/architecture.md          Modules, request sequence and failure handling
├── tests/                        Offline test suite
├── .streamlit/config.toml        Theme and server settings
├── .env.example                  Template for the API key
└── requirements.txt              Dependencies
```

## Installation and setup

**You need** Windows 10 or 11, Git, and [Python 3.10 or later](https://www.python.org/downloads/). The commands below use Python 3.12. To ask questions, you also need a [Gemini API key](https://aistudio.google.com/apikey).

**1. Get the project:**

```powershell
git clone https://github.com/MinShun1/MedLens.git
cd MedLens
```

**2. Create a virtual environment:**

```powershell
py -3.12 -m venv .venv
```

The commands below call the environment's own Python, `.venv\Scripts\python.exe`, directly. You do not need to activate the environment, so PowerShell's script policy cannot block you, and no other Python on your computer is used by mistake.

**3. Install the dependencies:**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**4. Add your API key.** Create the `.env` file and open it:

```powershell
Copy-Item .env.example .env
notepad .env
```

Put your key after the equals sign, then save the file:

```ini
GEMINI_API_KEY=your-key
```

Git ignores `.env`, so the key stays on your computer. Never put a real key in `.env.example`.

## How to run

In the project folder:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit opens the app in your browser. If it does not, go to **<http://localhost:8501>**. Press `Ctrl+C` in PowerShell to stop the app.

**Questions to try**

| Question | What happens |
| --- | --- |
| `Summarize med_doc_bill_100001_noisy.jpg` | Exact lookup of one record |
| `Who is Amit Singh?` | Patient retrieval: a summary of all 107 records, plus the 10 most relevant in full |
| `Compare Amit Singh and Neha Gupta` | Two summaries, plus 6 full records for each patient |
| `What is hypertension?` | Semantic search over all records |

| Problem | Solution |
| --- | --- |
| "Gemini key not set" | Check that `.env` is in the project folder and contains the key, then restart the app |
| "Gemini rejected the request" | The key is not valid or not active. Create a new one in Google AI Studio |
| "The Gemini usage limit was reached" | Wait a minute, then ask again |
| Port 8501 is busy | Run `.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502` and open <http://localhost:8502> |
| A different app opens | Another Streamlit app is still running on the same port, and Streamlit does not always warn about it. Stop the other app with `Ctrl+C`, or use another port as above |
| `No module named streamlit` | The dependencies are not in `.venv` yet. Repeat step 3 of the installation |
| `Failed to fetch dynamically imported module` | The browser still holds the page of another Streamlit app that used the same address. Press `Ctrl+F5`. If it comes back, make sure you start the app with the command above |
| Streamlit asks for an email address on first use | Press Enter to skip it |

### Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The tests run offline and need no API key. They cover retrieval, masking, error handling and every page of the app. They do not measure the quality of Gemini's answers.

### Rebuilding the index

You need this only if you change the data, the document template or the embedding model:

```powershell
.\.venv\Scripts\python.exe -m src.build_index
```

It makes 1,000 embedding requests with your key and takes at least 11 minutes, because it pauses to respect rate limits. If it fails, the existing index is kept.

To start from your own images, install [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) and prepare a CSV with the columns `filename` and `document_type`:

```powershell
.\.venv\Scripts\python.exe -m src.ocr_dataset --documents data/documents.csv --images data/images
.\.venv\Scripts\python.exe -m src.extraction_dataset
.\.venv\Scripts\python.exe -m src.build_index --input data/extraction_results.json
```

### Activating the environment (optional)

If you prefer to work in an activated environment, run `.\.venv\Scripts\Activate.ps1`. If PowerShell says that running scripts is disabled, run `Set-ExecutionPolicy -Scope Process Bypass` first. It applies only to that window. Then start the app with `python -m streamlit run app.py`.

## Configuration

| Setting | Where | Notes |
| --- | --- | --- |
| `GEMINI_API_KEY` | `.env`, or an environment variable | Used by the app and the pipeline. An environment variable takes priority over `.env` |
| `GEMINI_API_KEY` | `.streamlit/secrets.toml` | Optional, for the app only. Takes priority over both. Useful on Streamlit Community Cloud |
| Models, `TOP_K`, patient and prompt limits | [`src/config.py`](src/config.py) | Rebuild the index after changing the embedding model |
| Theme and fonts | [`.streamlit/config.toml`](.streamlit/config.toml) | The fonts are loaded from Google Fonts |
| `server.address` | [`.streamlit/config.toml`](.streamlit/config.toml) | `localhost`: only this computer can open the app |

Git ignores both files that can hold a key.

## How it works

```mermaid
flowchart LR
    subgraph offline["Offline pipeline"]
        direction TB
        A[Document images] --> B[Tesseract OCR]
        B --> C["Structured extraction<br/>Gemini 3.5 Flash-Lite"]
        C --> D["Embedding<br/>Gemini Embedding 001"]
    end

    subgraph online["Every question"]
        direction TB
        Q[Question] --> R{"Names<br/>a file?"}
        R -- Yes --> X["Exact lookup<br/>by filename"]
        R -- No --> E["Embed the question"]
        E --> P{"Names<br/>a patient?"}
        P -- Yes --> PS["Summary of all records<br/>+ most relevant in full"]
        P -- No --> S["Semantic search<br/>7 nearest records"]
        X --> L["Answer generation<br/>Gemini 3.5 Flash-Lite"]
        PS --> L
        S --> L
        L --> O["Answer + evidence"]
    end

    offline --> K[("FAISS index<br/>+ metadata<br/>1,000 records")] --> online
```

Similarity scores are used only to rank records. They do not measure whether an answer is correct. Module responsibilities, the request sequence and failure handling are in [docs/architecture.md](docs/architecture.md).

## Important notes

### Privacy

- **Sent to Gemini:** the question and the retrieved records, in full. Do not use real patient data.
- **On screen:** dates of birth and record numbers are masked. Names stay visible, because questions use them.
- **In answers:** the model is told to leave out dates of birth and record numbers unless asked for them. This is an instruction, not a guarantee.

### Limitations

- **Answer quality has not been measured.** Answers can be wrong or incomplete.
- **Patients are found by full name only.** "Amit" alone uses semantic search. At most 3 patients are used per question.
- **Extraction errors remain in the data.** For example, OCR read the ICD-10 code `I10` as `110` in 86 of 176 hypertension records.
- **Search always returns something.** There is no relevance threshold, so unrelated records can reach the model.
- **Questions about the whole collection get partial answers,** because semantic search sends only the 7 closest records.
- **Each question stands alone.** Earlier messages are shown but not used for follow-ups, and conversations are not saved.

### Not included in this repository

The original images, their OCR text and the ground-truth file. The app does not need them. They are available from the dataset page below.

### Dataset and licence

The records come from [*Noisy Medical Document Images (OCR)*](https://www.kaggle.com/datasets/devp1866/noisy-medical-document-images-ocr) by Devkumar Patel, published on Kaggle ([DOI 10.34740/kaggle/dsv/16402426](https://doi.org/10.34740/kaggle/dsv/16402426)) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The publisher describes the data as programmatically generated, with no real patient data. Using it here does not imply that the creator endorses this project.

These files are adaptations of the dataset, so they are shared under **CC BY-SA 4.0**. If you share them, credit the creator, link the licence, say what you changed, and keep the same licence.

| Path | Changes from the dataset |
| --- | --- |
| `data/extraction_results_final_1000.json` | The images were read with Tesseract, and Gemini extracted the fields |
| `index/metadata.pkl` | The same fields, plus each record written out as text |
| `index/medical_index.faiss` | One embedding vector per record, computed from that text |
| `assets/screenshots/*.png` | Pictures of the app showing records, with identifiers masked |

**Everything else, including the source code,** is under the [MIT License](LICENSE), copyright (c) 2026 MinShun1.
