# Architecture

The system has two parts that share only the files in `index/`:

- The **offline pipeline** turns images into an index. It runs rarely.
- The **application** answers questions from that index. It never changes it.

## One question, step by step

```mermaid
sequenceDiagram
    actor User
    participant Page as Assistant page
    participant Bot as chatbot.py
    participant Ret as retrieval.py
    participant KB as knowledge_base.py
    participant API as Gemini API

    User->>Page: Question
    Page->>Bot: retrieve(question)
    alt Names a known file
        Bot->>Ret: retrieve(question)
        Ret->>KB: Look up each filename
        KB-->>Ret: Those records
    else Names only unknown files
        Ret-->>Bot: Route "not_found"
        Note over Bot,API: Gemini is not called
    else Names up to 3 patients
        Ret->>API: Embed the question
        API-->>Ret: Query vector
        Ret->>KB: Each patient's records, ranked by similarity
        KB-->>Ret: Summary of all records + most relevant in full
        Note over Ret: Drop the least relevant full records<br/>until the prompt fits 24,000 characters
    else Any other question
        Ret->>API: Embed the question
        API-->>Ret: Query vector
        Ret->>KB: search(query, 7)
        KB-->>Ret: 7 nearest records and their similarity
    end
    Ret-->>Bot: Retrieval (route, records, scores, prompt text)
    Bot-->>Page: Route and coverage, shown while the answer is written
    Page->>Bot: generate(retrieval)
    Bot->>API: System instruction + tagged records + question
    API-->>Bot: Answer
    Bot-->>Page: Answer, or AnswerError
    Page-->>User: Answer with evidence
```

Retrieval and generation are separate calls, so the page can show which records were found before the answer arrives. The Retrieval insights page uses `retrieve()` alone to test a query without generating an answer.

## Modules

### Application

| Module | Responsibility |
| --- | --- |
| `app.py` | Page configuration, navigation, logo, shared rail status and footer |
| `app_pages/overview.py` | Collection summary, pipeline tour with real examples, records by diagnosis, data source |
| `app_pages/assistant.py` | Conversation, progress while answering, evidence and hand-off to Retrieval insights |
| `app_pages/documents.py` | Search, filters, results table, record details, similar records |
| `app_pages/retrieval.py` | Similarity chart, ranked records, the exact message sent to the model, test queries |
| `app_pages/system.py` | Status cards, settings, architecture diagrams, privacy notes and limitations |
| `src/ui/state.py` | Session state, cached knowledge base and chatbot, API key lookup, page hand-offs |
| `src/ui/components.py` | Shared page parts: headers, badges, record details, the record dialog, notices |
| `src/ui/charts.py` | The diagnosis bar chart and the similarity histogram |

### Retrieval and generation

| Module | Responsibility | Depends on |
| --- | --- | --- |
| `src/chatbot.py` | `retrieve()`, `generate()` and `ask()`. Converts API failures into `AnswerError` | `retrieval`, `prompt`, `embedding` |
| `src/retrieval.py` | Chooses the route, selects records, applies the context budget, builds the user message | `knowledge_base`, `patients`, `prompt`, `embedding` |
| `src/knowledge_base.py` | Index, metadata and stored vectors. Cosine similarity, search and nearest neighbours | `indexing`, `patients` |
| `src/patients.py` | Finds full patient names in a question. Builds a summary of all of a patient's records | `indexing` |
| `src/results.py` | Data classes for a retrieval and an answer, and the coverage text | None |
| `src/prompt.py` | System instruction, record and summary tags, the user message | None |
| `src/privacy.py` | Masks dates of birth and medical record numbers for display | None |
| `src/embedding.py` | Creates the Gemini client, with retries and a timeout, and embeds text | `config` |
| `src/indexing.py` | Document template. Builds, saves, loads and checks the index | None |
| `src/config.py` | Paths, model names, limits, dataset details, API key | None |

### Offline pipeline

| Module | Responsibility |
| --- | --- |
| `src/ocr.py`, `src/ocr_dataset.py` | Step 1: OCR of the images |
| `src/information_extraction.py`, `src/extraction_dataset.py` | Step 2: structured extraction |
| `src/build_index.py` | Step 3: embedding and indexing |

## Retrieval routes

| Route | When | Records in the prompt | Scores shown |
| --- | --- | --- | --- |
| `document` | The question contains `med_doc_….jpg` names that exist | Exactly those records | None. They were found by name |
| `not_found` | Every named file is unknown | None. Gemini is not called | None |
| `patient` | The question contains the full name of 1 to 3 patients | A summary of all records of each patient, plus 10, 6 or 4 records in full for 1, 2 or 3 patients | Similarity of every record of those patients |
| `semantic` | Anything else | The 7 nearest records | Similarity of all 1,000 records |

Patient names are matched in full, ignoring case and extra spaces. The extracted name "Sneha lyer", an OCR error, is treated as "Sneha Iyer". If more than 3 patients are named, the first 3 mentioned are used and the rest are reported as left out.

**Context budget.** The user message is limited to 24,000 characters. While it is longer, the least relevant full record of the patient with the most full records is removed. At least one full record per patient is kept, and summaries are never removed.

**Similarity.** For unit-length vectors, cosine similarity equals 1 − d²/2, where d is the L2 distance. The app computes it from the stored vectors, so the scores shown are the ones that ranked the records. The ranking for semantic questions is FAISS's own order. Scores are never sent to the model.

## Files in `index/`

| File | Contents |
| --- | --- |
| `medical_index.faiss` | `IndexFlatL2` with 1,000 unit-length vectors of 3,072 dimensions |
| `metadata.pkl` | A list of 1,000 records with `filename`, `text` and `prediction` |

Vector *n* belongs to record *n*. This link is by position only, so the two files must always be built together. The application checks that their sizes match when it starts.

`text` is the exact text that was embedded, and the same text is sent to the model. `json_to_document()` must therefore keep its current format unless the index is rebuilt. A test compares all 1,000 documents.

## Failure handling

| Failure | Where it is handled | What the user sees |
| --- | --- | --- |
| No API key | `state.bot()` returns nothing | Setup steps on the Assistant page. Question input and test queries are disabled. The rail shows "Gemini key not set" |
| Missing, damaged or mismatched index | `load_knowledge_base()` raises `IndexLoadError`. `state.require_knowledge_base()` stops the page | What is wrong and the rebuild command. The System page shows "Not loaded" with the reason |
| Rate limit, server error, network error | The client makes up to 3 attempts, then `chatbot.py` raises `AnswerError` | A short explanation. The records that were selected stay visible. Details go to the log |
| Empty or blocked response | `generate()` raises `AnswerError` | A suggestion to rephrase |
| Unknown filename | `retrieve()` returns route `not_found` | The name that was not found. Gemini is not called |

## Security and privacy notes

- The API key is read from Streamlit secrets, the environment or `.env`. It is never logged or displayed.
- `metadata.pkl` is loaded with a restricted unpickler that accepts plain data only. An ordinary pickle file can run code when opened.
- The instructions are sent as a system instruction, separately from the records. Each record is wrapped in a `<record>` tag, and its text is escaped so it cannot close the tag. This reduces, but does not remove, the risk that text inside a record influences the model.
- Dates of birth and medical record numbers are masked wherever the interface shows record text. The model is told to leave them out of answers unless asked.
- Questions and retrieved records are sent to Google's Gemini API.
