import streamlit as st

from rag_agent import F1RAGAgent
from regulations import APP_NAME, DEFAULT_SEASON, RULEBOOKS, source_title, source_url


st.set_page_config(page_title=APP_NAME, page_icon="🏎️", layout="wide")
st.title(f"🏎️ {APP_NAME}")
st.markdown(
    "Ask about the **2026 and 2027 FIA Technical Regulations**. "
    "Mention both years in a question to compare them."
)


@st.cache_resource
def load_rag_agent():
    return F1RAGAgent()


def render_answer(response: dict) -> None:
    st.markdown(response["answer"])
    if response["context"]:
        with st.expander("View regulation sources"):
            for document in response["context"]:
                title = source_title(document.metadata)
                url = source_url(document.metadata)
                st.markdown(f"[{title}]({url})")
                st.write(document.page_content)
                st.divider()

    if response["skill_active"]:
        with st.expander("Live web sources"):
            if response["skill_error"]:
                st.warning(response["skill_error"])
            for source in response["web_sources"]:
                st.markdown(f"[{source['title']}]({source['url']})")
                st.write(source["snippet"])
                st.divider()


if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    season = st.selectbox(
        "Regulation year",
        options=list(RULEBOOKS),
        index=list(RULEBOOKS).index(DEFAULT_SEASON),
        help="A year named in your question takes priority.",
    )
    rulebook = RULEBOOKS[season]
    st.markdown(f"[View FIA Rulebook (PDF)]({rulebook.url})")
    if st.button("Clear Chat"):
        st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if "response" in message:
            render_answer(message["response"])
        else:
            st.markdown(message["content"])

if prompt := st.chat_input("Ask about an FIA technical rule"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving regulations and checking live updates when needed..."):
            try:
                response = load_rag_agent().query(prompt, season=season)
            except Exception as exc:
                st.error(f"Error generating answer: {exc}")
            else:
                st.session_state.messages.append({"role": "assistant", "response": response})
                render_answer(response)
