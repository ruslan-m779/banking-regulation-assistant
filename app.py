"""Dashboard: streamlit run app.py"""
import pandas as pd
import streamlit as st

from regassist.answer import build_chain, load_model
from regassist.documents import load_chunks, load_sources
from regassist.evaluate import RESULTS, summarise
from regassist.retrieval import METHODS, LocalEmbeddings, RegulationRetriever, SearchIndex

st.set_page_config(page_title="Banking regulation assistant", layout="wide")


@st.cache_resource(show_spinner="Reading the documents and building the index")
def get_index() -> SearchIndex:
    return SearchIndex(load_chunks(), LocalEmbeddings())


st.title("Banking regulation assistant")
index = get_index()

with st.sidebar:
    method = st.selectbox("Search method", METHODS, index=METHODS.index("hybrid"))
    k = st.slider("Excerpts per question", 3, 12, 6)
    use_model = st.toggle("Write an answer with the language model", value=True)
    st.subheader("Documents")
    for source in load_sources():
        st.markdown(f"- [{source['title']}]({source['url']})")

ask_tab, evaluation_tab = st.tabs(["Ask", "Evaluation"])

with ask_tab:
    question = st.text_input("Question", placeholder="Which confidence level does expected shortfall use?")
    if question:
        retriever = RegulationRetriever(index=index, method=method, k=k)
        excerpts = None
        if use_model:
            try:
                with st.spinner("Reading the excerpts"):
                    result = build_chain(retriever, load_model()).invoke(question)
            except Exception as error:
                st.error(f"The language model could not answer: {error}")
            else:
                excerpts = result.excerpts
                if not result.answerable:
                    st.warning("The excerpts found do not contain the answer.")
                else:
                    st.markdown(result.answer)
                    if not result.trusted:
                        st.warning("The quotes do not fully back this answer. Check it by hand.")
                for c in result.citations:
                    mark = "Verified" if c.verified else "NOT FOUND IN SOURCE"
                    st.markdown(f"> {c.quote}\n\n{c.title}, page {c.page}. **{mark}**")
        if excerpts is None:
            excerpts = retriever.invoke(question)
        st.subheader("Excerpts found")
        for i, doc in enumerate(excerpts, start=1):
            with st.expander(f"{i}. {doc.metadata['title']}, page {doc.metadata['page']}"):
                st.text(doc.page_content)

with evaluation_tab:
    path = RESULTS / "retrieval.csv"
    if path.exists():
        table = pd.read_csv(path)
        st.write("Share of test questions where the page with the answer was found in the top 1, 3 or 6 excerpts.")
        st.dataframe(summarise(table).round(2))
        st.write("Position of the first correct excerpt per question. Empty means not in the top 6.")
        st.dataframe(table.pivot(index="question", columns="method", values="rank")[list(METHODS)])
    else:
        st.info("Run `python -m regassist.evaluate` first.")
    answers = RESULTS / "answers.csv"
    if answers.exists():
        st.write("Language model answers")
        st.dataframe(pd.read_csv(answers), hide_index=True)
