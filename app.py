from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings

from scripts.build_index import (
    attach_chunk_metadata,
    check_ollama_api as check_ollama_model,
    existing_ids,
)
from scripts.load_folder import (
    DEFAULT_EXTENSIONS,
    iter_text_paths,
    load_text_documents,
    split_documents,
)

try:
    from langchain.chains import create_retrieval_chain
    from langchain.chains.combine_documents import create_stuff_documents_chain
except (ImportError, ModuleNotFoundError):
    from langchain_classic.chains import create_retrieval_chain
    from langchain_classic.chains.combine_documents import create_stuff_documents_chain


APP_NAME = "LocusMind"
DB_DIR = Path(os.environ.get("LOCUSMIND_DB_DIR", "db/chroma_storage"))
STATE_DIR = Path(os.environ.get("LOCUSMIND_STATE_DIR", ".locusmind"))
RESET_FLAG_PATH = STATE_DIR / "pending_reset.json"
COLLECTION_NAME = os.environ.get("LOCUSMIND_COLLECTION_NAME", "locusmind_docs")
OLLAMA_BASE_URL = os.environ.get("LOCUSMIND_OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_CHAT_MODEL = os.environ.get("LOCUSMIND_CHAT_MODEL", "llama3.1")
EMBEDDING_MODEL = os.environ.get("LOCUSMIND_EMBEDDING_MODEL", "nomic-embed-text")

STATE_DIR.mkdir(parents=True, exist_ok=True)


def normalize_path(path: str | Path) -> Path:
    return Path(path).expanduser()


def check_ollama_connection(
    base_url: str = OLLAMA_BASE_URL,
    timeout_sec: float = 3.0,
) -> bool:
    try:
        with urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=timeout_sec):
            return True
    except (HTTPError, TimeoutError, URLError):
        return False


@st.cache_data(show_spinner=False, ttl=10)
def get_ollama_models() -> list[str]:
    try:
        result = subprocess.run(
            ["ollama", "list"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
    except (
        FileNotFoundError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        OSError,
    ):
        return []

    models: list[str] = []
    for line in result.stdout.splitlines()[1:]:
        parts = line.split()
        if parts:
            models.append(parts[0])
    return models


@st.cache_resource(show_spinner="ChromaDBを読み込み中...")
def load_vector_store() -> Chroma:
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(normalize_path(DB_DIR)),
    )


@st.cache_data(show_spinner=False)
def get_chroma_chunk_count() -> int:
    if not normalize_path(DB_DIR).exists():
        return 0
    vector_store = load_vector_store()
    result = vector_store.get()
    return len(result.get("ids", []))


def clear_db_caches() -> None:
    load_vector_store.clear()
    load_rag_chain.clear()
    get_chroma_chunk_count.clear()
    gc.collect()


def write_pending_reset_flag(error: str) -> None:
    state_dir = normalize_path(STATE_DIR)
    state_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "db_dir": str(normalize_path(DB_DIR).resolve()),
        "last_error": error,
    }
    normalize_path(RESET_FLAG_PATH).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def clear_pending_reset_flag() -> None:
    flag_path = normalize_path(RESET_FLAG_PATH)
    if flag_path.exists():
        flag_path.unlink()


def delete_chroma_db() -> tuple[bool, str | None]:
    db_dir = normalize_path(DB_DIR).resolve()
    workspace_dir = Path.cwd().resolve()

    if not db_dir.is_relative_to(workspace_dir):
        return False, f"ワークスペース外のDB削除を中止しました: {db_dir}"

    clear_db_caches()

    try:
        if db_dir.exists():
            shutil.rmtree(db_dir)
        clear_pending_reset_flag()
        return True, None
    except OSError as exc:
        write_pending_reset_flag(str(exc))
        return False, str(exc)


def retry_pending_db_reset() -> None:
    flag_path = normalize_path(RESET_FLAG_PATH)
    if not flag_path.exists():
        return

    ok, error = delete_chroma_db()
    if ok:
        st.success("前回失敗したDB削除を再試行し、Chroma DBを初期化しました。")
    else:
        st.warning(
            "前回失敗したDB削除を再試行しましたが、まだ削除できません。"
            "Streamlitや関連プロセスを停止してから再起動してください。"
        )
        if error:
            st.caption(error)


def create_prompt_template() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "あなたはLocusMindのローカルRAGアシスタントです。"
                "建築IT、BIM、計算幾何、設計実務の文書を扱う前提で回答してください。\n\n"
                "厳守事項:\n"
                "1. 回答は必ずcontextの内容だけを根拠にする。context外の推測、一般知識の補完、法規解釈の創作をしない。\n"
                "2. contextに根拠がない場合は「提供された文書からは判断できません」と明記する。\n"
                "3. 数値、寸法、面積、高さ、勾配、角度、座標、単位は原文の値と単位を保持する。単位換算が必要な場合は、換算根拠と丸めを明示する。\n"
                "4. 法規番号、条文番号、告示番号、仕様書番号、図面番号、部材符号、階名、通り芯名は一字一句を慎重に扱い、曖昧なら断定しない。\n"
                "5. mm、m、inch、ft、㎡、坪などの単位混在に注意し、文書中で確認できる単位だけを使う。\n"
                "6. BIM/Revit/IFC/CAD/APIに関する回答では、バージョン、座標系、内部単位、トランザクション、ファイル形式の制約をcontextに基づいて確認する。\n"
                "7. 結論を先に述べ、必要に応じて根拠、注意点、未確認事項を短く分ける。\n\n"
                "context:\n{context}",
            ),
            ("human", "{input}"),
        ]
    )


@st.cache_resource(show_spinner="RAGチェーンを初期化中...")
def load_rag_chain(
    chat_model: str,
    temperature: float,
    top_p: float,
    search_k: int,
):
    vector_store = load_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": search_k})

    llm = ChatOllama(
        model=chat_model,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        top_p=top_p,
    )

    document_chain = create_stuff_documents_chain(llm, create_prompt_template())
    return create_retrieval_chain(retriever, document_chain)


def source_name(document: Document) -> str:
    source = str(document.metadata.get("source", "unknown"))
    return normalize_path(source).name if source != "unknown" else source


def format_sources(context: list[Document]) -> list[str]:
    sources: list[str] = []
    seen: set[str] = set()

    for document in context:
        name = source_name(document)
        if name in seen:
            continue
        seen.add(name)
        sources.append(name)

    return sources


def format_snippets(context: list[Document], max_chars: int = 900) -> list[dict[str, str]]:
    snippets: list[dict[str, str]] = []
    for index, document in enumerate(context, start=1):
        content = " ".join(document.page_content.split())
        source = str(document.metadata.get("source", "unknown"))
        snippets.append(
            {
                "title": f"{index}. {source_name(document)}",
                "source": str(normalize_path(source)) if source != "unknown" else source,
                "content": content[:max_chars],
            }
        )
    return snippets


def initialize_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []


def render_assistant_metadata(message: dict) -> None:
    sources = message.get("sources", [])
    snippets = message.get("snippets", [])

    if sources:
        st.caption("参照ドキュメント: " + ", ".join(sources))

    if snippets:
        with st.expander("根拠スニペットを確認"):
            for snippet in snippets:
                st.markdown(f"**{snippet['title']}**")
                st.caption(snippet["source"])
                st.write(snippet["content"])


def render_chat_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message["role"] == "assistant":
                render_assistant_metadata(message)


def render_sidebar() -> tuple[str, float, float, int, str, bool, bool]:
    with st.sidebar:
        st.header("インデックス管理")
        st.metric("Chroma DB 総チャンク数", get_chroma_chunk_count())

        folder_path = st.text_input(
            "フォルダパス",
            placeholder="読み込ませたい資料フォルダのパス",
        )

        build_col, reset_col = st.columns(2)
        with build_col:
            build_requested = st.button(
                "インデックス構築開始",
                type="primary",
                disabled=not folder_path.strip(),
                use_container_width=True,
            )
        with reset_col:
            reset_requested = st.button("Reset DB", use_container_width=True)

        st.divider()
        st.header("生成設定")

        installed_models = get_ollama_models()
        if not installed_models:
            st.warning(
                "Ollamaのモデル一覧を取得できませんでした。Ollamaを起動し、"
                "`ollama list` が実行できる状態にしてください。"
            )
            installed_models = [DEFAULT_CHAT_MODEL]
        elif DEFAULT_CHAT_MODEL not in installed_models:
            installed_models = [DEFAULT_CHAT_MODEL, *installed_models]

        chat_model = st.selectbox(
            "Ollamaモデル",
            options=installed_models,
            index=installed_models.index(DEFAULT_CHAT_MODEL),
            help="`ollama list` で取得したローカルモデル一覧です。",
        )

        temperature = st.slider(
            "temperature",
            min_value=0.0,
            max_value=1.5,
            value=0.1,
            step=0.05,
            help="値を上げるほど回答の揺らぎが大きくなります。",
        )
        top_p = st.slider(
            "top_p",
            min_value=0.1,
            max_value=1.0,
            value=0.9,
            step=0.05,
            help="候補トークンの累積確率を制御します。",
        )
        search_k = st.slider(
            "検索チャンク数",
            min_value=1,
            max_value=10,
            value=4,
            step=1,
            help="回答生成に渡す検索結果の数です。",
        )

        if st.button("対話履歴をクリア"):
            st.session_state.messages = []
            st.rerun()

    return chat_model, temperature, top_p, search_k, folder_path, build_requested, reset_requested


def build_index_from_app(folder_path: str) -> bool:
    source_folder = normalize_path(folder_path)

    with st.status("インデックス構築中...", expanded=True) as status:
        progress = st.progress(0.0)

        try:
            status.write("Ollama APIとEmbeddingモデルを確認中...")
            check_ollama_model(OLLAMA_BASE_URL, EMBEDDING_MODEL)
        except RuntimeError as exc:
            status.update(label="インデックス構築に失敗しました", state="error")
            st.error("Ollamaを起動してください。起動後、再度インデックス構築を実行してください。")
            st.caption(str(exc))
            return False

        try:
            paths = iter_text_paths(source_folder, DEFAULT_EXTENSIONS)
        except (FileNotFoundError, NotADirectoryError) as exc:
            status.update(label="インデックス構築に失敗しました", state="error")
            st.error(str(exc))
            return False

        if not paths:
            status.update(label="対象ファイルがありません", state="error")
            st.warning(".txt または .md ファイルが見つかりません。")
            return False

        def on_file(path: Path, index: int, total: int) -> None:
            status.write(f"読み込み中 ({index}/{total}): {normalize_path(path).name}")
            progress.progress(index / total)

        documents = load_text_documents(
            source_folder,
            DEFAULT_EXTENSIONS,
            on_file=on_file,
        )

        status.write("チャンク化中...")
        chunks = split_documents(documents, chunk_size=800, chunk_overlap=120)
        chunks, ids = attach_chunk_metadata(chunks)

        status.write("ChromaDBを読み込み中...")
        embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL,
        )
        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(normalize_path(DB_DIR)),
        )

        status.write("既存チャンクを確認中...")
        registered_ids = existing_ids(vector_store, ids)
        new_documents: list[Document] = []
        new_ids: list[str] = []

        for chunk, chunk_id in zip(chunks, ids, strict=True):
            if chunk_id in registered_ids:
                continue
            new_documents.append(chunk)
            new_ids.append(chunk_id)

        if new_documents:
            status.write(f"ベクトル化・保存中: {len(new_documents)} chunks")
            vector_store.add_documents(documents=new_documents, ids=new_ids)
        else:
            status.write("追加対象の新規チャンクはありません。")

        progress.progress(1.0)
        status.update(label="インデックス構築が完了しました", state="complete")

    clear_db_caches()
    st.success(
        f"インデックス構築完了: files={len(documents)}, "
        f"chunks={len(chunks)}, added={len(new_documents)}, "
        f"skipped={len(chunks) - len(new_documents)}"
    )
    return True


def reset_chroma_db() -> bool:
    ok, error = delete_chroma_db()
    if ok:
        st.session_state.messages = []
        st.success("Chroma DBを初期化しました。")
        return True

    st.error("Chroma DBの削除に失敗しました。次回起動時に削除を再試行します。")
    if error:
        st.caption(error)
    return False


@st.dialog("Reset DBの確認")
def confirm_reset_db() -> None:
    st.warning("db/chroma_storage を完全に削除します。この操作は元に戻せません。")
    st.caption("ファイルロック等で削除に失敗した場合は、次回起動時に自動で再試行します。")

    col_cancel, col_reset = st.columns(2)
    with col_cancel:
        if st.button("キャンセル", use_container_width=True):
            st.rerun()
    with col_reset:
        if st.button("完全に初期化", type="primary", use_container_width=True):
            reset_chroma_db()
            st.rerun()


def main() -> None:
    st.set_page_config(page_title=APP_NAME, layout="wide")
    initialize_session_state()

    st.title(APP_NAME)
    st.caption("Ollama + LangChain + Chroma によるローカルRAG")

    retry_pending_db_reset()

    (
        chat_model,
        temperature,
        top_p,
        search_k,
        folder_path,
        build_requested,
        reset_requested,
    ) = render_sidebar()

    if reset_requested:
        confirm_reset_db()

    if build_requested:
        build_index_from_app(folder_path)

    if not check_ollama_connection():
        st.error("Ollamaを起動してください。Ollama APIに接続できません。")
        return

    if not normalize_path(DB_DIR).exists():
        st.warning(
            "ChromaDBが見つかりません。サイドバーからフォルダパスを指定して、"
            "インデックスを構築してください。"
        )
        return

    render_chat_history()

    question = st.chat_input("読み込んだドキュメントについて質問してください")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    chain = load_rag_chain(chat_model, temperature, top_p, search_k)

    with st.chat_message("assistant"):
        with st.spinner("検索・回答生成中..."):
            result = chain.invoke({"input": question})

        answer = result.get("answer", "回答を生成できませんでした。")
        context = result.get("context", [])
        sources = format_sources(context)
        snippets = format_snippets(context)

        st.write(answer)
        render_assistant_metadata({"sources": sources, "snippets": snippets})

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "snippets": snippets,
        }
    )


if __name__ == "__main__":
    main()
