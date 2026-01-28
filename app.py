import os
import json
import numpy as np
import streamlit as st
import streamlit_authenticator as stauth
import google.generativeai as genai
try:
    from google import genai as genai2
except Exception:
    genai2 = None  # type: ignore
from dotenv import load_dotenv
import os as _os
import typing as _t

try:
    import tomllib as _toml  # Python 3.11+
except Exception:
    import tomli as _toml    # Python 3.10 fallback


def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / max(n, eps)


def load_index(index_dir: str):
    X = np.load(os.path.join(index_dir, "embeddings.npy"))
    with open(os.path.join(index_dir, "records.json"), "r", encoding="utf-8") as f:
        records = json.load(f)
    return X, records


_GENAI2_CLIENT = None


def configure_genai(api_key: str):
    genai.configure(api_key=api_key)
    global _GENAI2_CLIENT
    if genai2 is not None:
        _GENAI2_CLIENT = genai2.Client(api_key=api_key)


def _extract_embedding(obj):
    try:
        if hasattr(obj, "embeddings"):
            emb = obj.embeddings
            if isinstance(emb, list) and emb:
                item = emb[0]
                if hasattr(item, "values"):
                    return list(item.values)
                if isinstance(item, list):
                    return list(item)
        if hasattr(obj, "embedding"):
            emb = getattr(obj, "embedding")
            if hasattr(emb, "values"):
                return list(emb.values)
            if isinstance(emb, list):
                return list(emb)
    except Exception:
        pass
    if isinstance(obj, dict):
        emb = obj.get("embedding")
        if isinstance(emb, dict) and "values" in emb:
            return list(emb["values"])  # type: ignore[index]
        if isinstance(emb, list):
            return list(emb)
    return None


def embed_query(text: str, model: str = "gemini-embedding-001"):
    if _GENAI2_CLIENT is not None:
        resp = _GENAI2_CLIENT.models.embed_content(model=model, contents=text)
        vec = _extract_embedding(resp)
        if vec is None:
            raise RuntimeError("No embedding returned")
        return vec
    resp = genai.embed_content(model=model, content=text, task_type="retrieval_query")
    vec = _extract_embedding(resp)
    if vec is None:
        raise RuntimeError("No embedding returned")
    return vec


def search_cosine(X: np.ndarray, records, query_vec, top_k: int = 5):
    q = l2_normalize(np.asarray(query_vec, dtype=np.float32))
    scores = X @ q
    idx = np.argsort(-scores)[:top_k]
    return [(float(scores[i]), records[i]) for i in idx]


def generate_answer(query: str, contexts, model: str = "gemini-2.0-flash") -> str:
    ctx_strings = []
    for i, r in enumerate(contexts, start=1):
        snippet = (r.get("data_text") or "").strip()
        url = r.get("data_url") or ""
        src = r.get("source_title") or ""
        ctx_strings.append(f"[Doc {i}] source: {src} | url: {url}\n{snippet}")
    prompt = (
        "You are a helpful assistant. Use ONLY the provided documents to answer the question. "
        "Cite specific docs (Doc 1, Doc 2, ...) when relevant. If the answer isn't in the docs, say so.\n\n"
        + "\n\n".join(ctx_strings)
        + f"\n\nQuestion: {query}\nAnswer:"
    )
    model_obj = genai.GenerativeModel(model)
    resp = model_obj.generate_content(prompt)
    return getattr(resp, "text", "")


load_dotenv()
st.set_page_config(page_title="Telegram RAG", layout="wide")

# --- Authentication ---
def _load_local_secrets_toml() -> dict:
    try:
        base_dir = _os.path.dirname(__file__)
        path = _os.path.join(base_dir, ".streamlit", "secrets.toml")
        if _os.path.exists(path):
            with open(path, "rb") as f:
                return _toml.load(f) or {}
    except Exception:
        pass
    return {}

_LOCAL_SECRETS = _load_local_secrets_toml()

def get_secret(name: str, default: str | None = None):
    # Try Streamlit secrets: top-level and common nested sections via indexing
    try:
        try:
            v = st.secrets[name]  # type: ignore[index]
            return v
        except Exception:
            pass
        for section in ("secrets", "auth"):
            try:
                sec = st.secrets[section]  # type: ignore[index]
                if isinstance(sec, dict) and name in sec:
                    return sec[name]
            except Exception:
                pass
    except Exception:
        pass
    # Try local secrets.toml (top-level and nested sections)
    try:
        if name in _LOCAL_SECRETS:
            return _LOCAL_SECRETS.get(name)
        for section in ("secrets", "auth"):
            sec = _LOCAL_SECRETS.get(section)
            if isinstance(sec, dict) and name in sec:
                return sec.get(name)
    except Exception:
        pass
    # Fallback to environment
    return os.getenv(name, default)

def get_secret_list(name: str):
    # Try Streamlit secrets first (top-level and nested sections) via indexing
    try:
        candidates = []
        try:
            v = st.secrets[name]  # type: ignore[index]
            candidates.append(v)
        except Exception:
            pass
        for section in ("secrets", "auth"):
            try:
                sec = st.secrets[section]  # type: ignore[index]
                if isinstance(sec, dict) and name in sec:
                    candidates.append(sec[name])
            except Exception:
                pass
        for v in candidates:
            if isinstance(v, list):
                return list(v)
            if isinstance(v, str) and v.strip():
                import json as _json
                try:
                    parsed = _json.loads(v)
                    if isinstance(parsed, list):
                        return parsed
                except Exception:
                    pass
    except Exception:
        pass
    # Try local secrets.toml
    try:
        candidates = []
        if name in _LOCAL_SECRETS:
            candidates.append(_LOCAL_SECRETS.get(name))
        for section in ("secrets", "auth"):
            sec = _LOCAL_SECRETS.get(section)
            if isinstance(sec, dict) and name in sec:
                candidates.append(sec.get(name))
        for v in candidates:
            if isinstance(v, list):
                return list(v)
            if isinstance(v, str) and v.strip():
                import json as _json
                try:
                    parsed = _json.loads(v)
                    if isinstance(parsed, list):
                        return parsed
                except Exception:
                    pass
    except Exception:
        pass
    # Fallback to env var: support JSON list or comma-separated
    env_v = os.getenv(name, "")
    if env_v:
        env_v = env_v.strip()
        # JSON list
        if env_v.startswith("["):
            import json as _json
            try:
                parsed = _json.loads(env_v)
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                pass
        # Comma-separated
        return [s.strip() for s in env_v.split(",") if s.strip()]
    return []

def authenticate():
    # Simple password gate first (optional): if APP_PASSWORD is set, use it and skip multi-user auth
    app_pw = str(get_secret("APP_PASSWORD", ""))
    if app_pw:
        if not st.session_state.get("auth_ok"):
            with st.form("app_password_form"):
                pw = st.text_input("Enter app password", type="password")
                submit = st.form_submit_button("Enter")
            if submit:
                if pw == app_pw:
                    st.session_state["auth_ok"] = True
                else:
                    st.error("Incorrect password")
        if not st.session_state.get("auth_ok"):
            st.stop()
        return

    names = get_secret_list("AUTH_NAMES")
    usernames = get_secret_list("AUTH_USERNAMES")
    hashed_passwords = get_secret_list("AUTH_HASHED_PASSWORDS")
    cookie_name = get_secret("AUTH_COOKIE_NAME", "telegram_rag_auth")
    signature_key = get_secret("AUTH_SIGNATURE_KEY", "supersecret")
    expiry_days = int(get_secret("AUTH_COOKIE_EXPIRY_DAYS", 30))

    # Optional debug (safe): show lengths only
    debug = str(get_secret("AUTH_DEBUG", "")).lower() in ("1", "true", "yes")
    if debug:
        try:
            st.info(f"Auth config lengths — names={len(names)}, usernames={len(usernames)}, hashed={len(hashed_passwords)}")
        except Exception:
            pass

    # If APP_PASSWORD not set and AUTH_* not provided, continue without auth (useful for internal testing)
    if not (names and usernames and hashed_passwords):
        return
    if not (len(names) == len(usernames) == len(hashed_passwords)):
        st.error("Auth lists must have the same length: AUTH_NAMES, AUTH_USERNAMES, AUTH_HASHED_PASSWORDS.")
        st.stop()

    # Build credentials dict expected by streamlit-authenticator
    credentials = {"usernames": {}}
    for n, u, p in zip(names, usernames, hashed_passwords):
        credentials["usernames"][u] = {"name": n, "password": p}

    authenticator = stauth.Authenticate(
        credentials,
        cookie_name,
        signature_key,
        cookie_expiry_days=expiry_days,
    )
    name, auth_status, username = authenticator.login("Login", "main")
    if auth_status is False:
        st.error("Username/password incorrect")
        st.stop()
    if auth_status is None:
        st.warning("Please enter your username and password")
        st.stop()
    st.sidebar.write(f"Signed in as {name}")
    authenticator.logout("Logout", "sidebar")

authenticate()

st.title("Telegram RAG — Local Retrieval")

api_key = get_secret("GOOGLE_AI_STUDIO_API_KEY", "")
index_dir = get_secret("INDEX_DIR", "index")

col1, col2 = st.columns(2)
with col1:
    query = st.text_area("Query", value="What happened in Aden protests?")
with col2:
    top_k = st.slider("Top-k docs", min_value=1, max_value=50, value=5)

run_retrieval = st.button("Retrieve")
run_answer = st.button("Generate Answer")

if run_retrieval or run_answer:
    if not api_key:
        st.error("Missing GOOGLE_AI_STUDIO_API_KEY secret")
    else:
        try:
            configure_genai(api_key)
            X, records = load_index(index_dir)
            q_emb = embed_query(query)
            hits = search_cosine(X, records, q_emb, top_k=top_k)
            st.subheader("Top results")
            for rank, (score, r) in enumerate(hits, start=1):
                with st.expander(f"{rank}) score={score:.4f} | source={r.get('source_title')} | url={r.get('data_url')}"):
                    st.write((r.get("data_text") or "").strip())
            if run_answer:
                ctx = [r for _, r in hits]
                st.subheader("Answer")
                ans = generate_answer(query, ctx)
                st.write(ans)
        except Exception as e:
            st.error(f"Error: {e}")
