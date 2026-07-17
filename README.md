# Semantic Book Recommender

App Link : https://ahbiswasbookrecommendersystem.streamlit.app/

## Description
A book recommendation app that lets a user describe the kind of book they want in plain
English, then returns semantically similar books filtered by category and sorted by
emotional tone (happy, sad, suspenseful, etc.).

The pipeline: raw metadata → data cleaning → category classification → emotion
scoring → vector embeddings → a Streamlit search UI.

## Architecture

```mermaid
flowchart TD
    A["Kaggle: 7k Books with Metadata\n(kagglehub)"] --> B

    subgraph NB1["data-exploration.ipynb"]
        B["Clean data:\ndrop incomplete rows,\nfilter short descriptions,\nbuild tagged_description"]
    end
    B --> C1[books_cleaned.csv]

    subgraph NB2["text-classification.ipynb"]
        C2["Map raw categories to\nFiction / Nonfiction /\nChildren's Fiction / Nonfiction\n(manual rules + zero-shot\nBART-MNLI classifier)"]
    end
    C1 --> C2 --> D1[books_with_categories.csv]

    subgraph NB3["sentiment-analysis.ipynb"]
        D2["Score each description's\nemotions (joy, anger, fear,\nsadness, surprise, ...)\nwith DistilRoBERTa classifier"]
    end
    D1 --> D2 --> E1[books_with_emotions.csv]

    subgraph NB4["vector-search.ipynb"]
        E2["Embed tagged_description.txt\nwith MiniLM sentence-transformer\ninto a Chroma vector store"]
    end
    C1 -.->|"tagged_description.txt"| E2

    E1 --> F["app.py (Streamlit)"]
    E2 --> F

    F --> G["load_data_and_db()\n(cached at startup)"]
    G --> H["User enters a description\n+ category + tone filters"]
    H --> I["Chroma similarity_search\n(top 50 candidates)"]
    I --> J["Filter by category,\nsort by emotion score"]
    J --> K["Render book grid:\ncover + title + authors + blurb"]
```

## Pipeline stages

| Stage | Notebook | Input | Output |
|---|---|---|---|
| 1. Ingest & clean | `data-exploration.ipynb` | Kaggle "7k Books with Metadata" | `books_cleaned.csv`, `tagged_description.txt` |
| 2. Categorize | `text-classification.ipynb` | `books_cleaned.csv` | `books_with_categories.csv` |
| 3. Emotion-score | `sentiment-analysis.ipynb` | `books_with_categories.csv` | `books_with_emotions.csv` |
| 4. Embed & search (prototype) | `vector-search.ipynb` | `tagged_description.txt` | in-memory Chroma vector store |
| 5. Serve | `app.py` | `books_with_emotions.csv`, `tagged_description.txt` | Streamlit web app |

Each stage's notebook writes the CSV/text file consumed by the next stage, so they must
be run in order the first time (steps 1-3), while `app.py` re-builds the embeddings and
vector store itself at startup from `tagged_description.txt`.

## Models used

- **Zero-shot category classification**: `facebook/bart-large-mnli`
- **Emotion classification**: `j-hartmann/emotion-english-distilroberta-base`
- **Sentence embeddings**: `sentence-transformers/all-MiniLM-L6-v2`

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file with:

```
HF_TOKEN=<your Hugging Face access token>
```

## Running the pipeline (optional — pre-built CSVs are already included)

Run the notebooks in order to regenerate the data from scratch:

1. `data-exploration.ipynb`
2. `text-classification.ipynb`
3. `sentiment-analysis.ipynb`

`vector-search.ipynb` is a standalone prototype of the semantic search used in `app.py`
and isn't required to run the app.

## Running the app

```bash
streamlit run app.py
```

Enter a description of the kind of book you're looking for (e.g. *"A story about
forgiveness"*), optionally filter by category and emotional tone, and click
**Find recommendations**.
