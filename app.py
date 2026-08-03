# Imports and environment setup: pandas/numpy for data handling, LangChain +
# Chroma + HuggingFace embeddings for semantic search, Streamlit for the UI,
# and dotenv to load any API keys/config from a .env file.
import pandas as pd
import numpy as np
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

import streamlit as st

load_dotenv()

# Configure the Streamlit page (title shown in the browser tab, wide layout).
st.set_page_config(page_title="Book recommender", layout="wide")


# Load the enriched books dataset and build/cache the Chroma vector store.
# Cached with @st.cache_resource so this expensive setup only runs once per
# session instead of on every Streamlit rerun.
@st.cache_resource
def load_data_and_db():
    books = pd.read_csv("books_with_emotions.csv")
    books["large_thumbnail"] = books["thumbnail"] + "&fife=w800"
    books["large_thumbnail"] = np.where(
        books["large_thumbnail"].isna(),
        "cover-not-found.jpg",
        books["large_thumbnail"],
    )

    with open("tagged_description.txt", encoding="utf-8") as f:
        documents = [Document(page_content=line.strip())
                     for line in f if line.strip()]

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    db_books = Chroma.from_documents(documents, embedding=embeddings)

    return books, db_books


# Load the data and vector store once at app startup (cached above).
books, db_books = load_data_and_db()


# Run a semantic similarity search for the user's query, then filter the
# results by category and re-sort by emotional tone (using the precomputed
# emotion scores in books_with_emotions.csv).
def retrieve_semantic_recommendations(
        query: str,
        category: str = None,
        tone: str = None,
        initial_top_k: int = 50,
        final_top_k: int = 16,
) -> pd.DataFrame:

    recs = db_books.similarity_search(query, k=initial_top_k)
    books_list = [int(rec.page_content.strip('"').split()[0]) for rec in recs]
    book_recs = (books.set_index("isbn13")
                  .reindex(books_list)        # keeps YOUR order
                  .dropna(subset=["title"])
                  .reset_index())

    if category != "All":
        book_recs = book_recs[book_recs["simple_categories"] == category].head(final_top_k)
    else:
        book_recs = book_recs.head(final_top_k)

    if tone == "Happy":
        book_recs = book_recs.sort_values(by="joy", ascending=False)
    elif tone == "Surprising":
        book_recs = book_recs.sort_values(by="surprise", ascending=False)
    elif tone == "Angry":
        book_recs = book_recs.sort_values(by="anger", ascending=False)
    elif tone == "Suspenseful":
        book_recs = book_recs.sort_values(by="fear", ascending=False)
    elif tone == "Sad":
        book_recs = book_recs.sort_values(by="sadness", ascending=False)

    return book_recs


# Build the (thumbnail, caption) pair shown under each recommended book:
# truncates the description to 30 words and formats the author list
# ("A", "A and B", or "A, B, and C").
def build_caption(row) -> tuple[str, str]:
    description = row["description"]
    truncated_desc_split = description.split()
    truncated_description = " ".join(truncated_desc_split[:30]) + "..."

    authors_split = row["authors"].split(";")
    if len(authors_split) == 2:
        authors_str = f"{authors_split[0]} and {authors_split[1]}"
    elif len(authors_split) > 2:
        authors_str = f"{', '.join(authors_split[:-1])}, and {authors_split[-1]}"
    else:
        authors_str = row["authors"]

    caption = f"**{row['title']}** by {authors_str}\n\n{truncated_description}"
    return row["large_thumbnail"], caption


st.title("Book recommender")

# Query form: free-text book description plus category and emotional-tone
# filters, laid out in three columns with a submit button.
with st.form("query_form"):
    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        user_query = st.text_input(
            "Please enter a description of a book:",
            placeholder="e.g., A story about forgiveness",
        )

    with col2:
        categories = ["All"] + sorted(books["simple_categories"].unique())
        category = st.selectbox("Select a category:", categories, index=0)

    with col3:
        tones = ["All", "Happy", "Surprising", "Angry", "Suspenseful", "Sad"]
        tone = st.selectbox("Select an emotional tone:", tones, index=0)

    submitted = st.form_submit_button("Find recommendations")

st.markdown("## Recommendations")

# On submit, fetch recommendations for the query/filters and render them as
# a grid of book covers (4 per row) with title, authors, and description.
if submitted:
    if not user_query.strip():
        st.warning("Please enter a description of a book.")
    else:
        with st.spinner("Finding recommendations..."):
            recommendations = retrieve_semantic_recommendations(user_query, category, tone)

        if recommendations.empty:
            st.info("No matching books found. Try a different description or filters.")
        else:
            n_cols = 4
            rows = [recommendations.iloc[i:i + n_cols] for i in range(0, len(recommendations), n_cols)]

            for row_chunk in rows:
                cols = st.columns(n_cols)
                for col, (_, row) in zip(cols, row_chunk.iterrows()):
                    thumbnail, caption = build_caption(row)
                    with col:
                        st.image(thumbnail, use_container_width=True)
                        st.markdown(caption)
else:
    st.caption("Enter a description above and click **Find recommendations** to get started.")
