"""Streamlit chat interface for DocuMind."""

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="DocuMind", page_icon="📄", layout="wide")


def api(method: str, path: str, **kwargs):
    with httpx.Client(base_url=API_URL, timeout=120) as client:
        response = client.request(method, path, **kwargs)
    if response.status_code >= 400:
        detail = response.json().get("detail", response.text) if response.content else ""
        raise RuntimeError(f"{response.status_code}: {detail}")
    return response.json() if response.content else None


# ---------- Sidebar: documents ----------

with st.sidebar:
    st.title("📄 DocuMind")
    st.caption("Ask questions about your documents.")

    uploads = st.file_uploader(
        "Upload documents",
        type=["pdf", "png", "jpg", "jpeg", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploads and st.button("Index documents", type="primary", use_container_width=True):
        with st.spinner("Extracting text and creating embeddings..."):
            try:
                files = [("files", (f.name, f.getvalue(), f.type)) for f in uploads]
                indexed = api("POST", "/documents", files=files)
                st.success(f"Indexed {len(indexed)} document(s).")
            except Exception as exc:
                st.error(f"Upload failed: {exc}")

    st.divider()
    st.subheader("Indexed documents")
    try:
        documents = api("GET", "/documents")
    except Exception as exc:
        documents = []
        st.error(f"API not reachable at {API_URL}: {exc}")

    if not documents:
        st.caption("No documents yet.")
    for doc in documents:
        col1, col2 = st.columns([5, 1])
        col1.write(f"**{doc['filename']}**  \n{doc['chunks']} chunks")
        if col2.button("🗑", key=doc["id"], help="Delete"):
            api("DELETE", f"/documents/{doc['id']}")
            st.rerun()


# ---------- Chat ----------

st.header("Ask your documents")

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_meta(meta: dict) -> None:
    badges = ["✅ Grounded" if meta["grounded"] else "⚠️ Not fully verified"]
    if meta["cached"]:
        badges.append("⚡ Cached")
    badges.append(f"{meta['latency_ms']} ms")
    if meta["rewrites"]:
        badges.append(f"{meta['rewrites']} query rewrite(s)")
    st.caption(" · ".join(badges))
    if meta["citations"]:
        with st.expander("Sources"):
            for source in meta["citations"]:
                st.write(f"- {source}")


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("meta"):
            render_meta(message["meta"])

if question := st.chat_input("e.g. How many days of annual leave do employees get?"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"), st.spinner("Searching, checking and answering..."):
        try:
            result = api("POST", "/ask", json={"question": question})
            st.markdown(result["answer"])
            render_meta(result)
            st.session_state.messages.append(
                {"role": "assistant", "content": result["answer"], "meta": result}
            )
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
