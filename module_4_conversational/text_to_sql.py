import json, pathlib, re, sqlite3, urllib.request
from pydantic import BaseModel, Field, ValidationError, field_validator

OLLAMA_URL = "http://" + "127.0.0.1:11434/api/generate"
MODEL_NAME = "gemma3:4b"
DEFAULT_DB = "../module_3_automation/spectra_events.db"
FORBIDDEN = ("DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE", "REPLACE", "TRUNCATE", "ATTACH", "DETACH", "PRAGMA", "VACUUM")

class ValidatedSQLQuery(BaseModel):
    sql: str = Field(..., min_length=6)

    @field_validator("sql")
    @classmethod
    def check_read_only(cls, raw: str) -> str:
        c = raw.strip().strip(chr(96)).strip()
        if c.lower().startswith("sqlite"): c = c[6:].strip()
        elif c.lower().startswith("sql"): c = c[3:].strip()
        c = c.rstrip(";").strip()
        if ";" in c: raise ValueError("Multiple SQL statements blocked.")
        if not re.match(r"SELECT\b", c, flags=re.IGNORECASE): raise ValueError("Only SELECT queries allowed.")
        for kw in FORBIDDEN:
            if re.search(r"\b" + kw + r"\b", c, flags=re.IGNORECASE): raise ValueError(f"Forbidden SQL keyword: {kw}")
        if not re.search(r"\bLIMIT\b", c, flags=re.IGNORECASE): c = f"{c} LIMIT 50"
        return c

def connect_ro(db_path: str):
    pt = pathlib.Path(db_path)
    conn = sqlite3.connect(f"{pt.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn

def ask_ollama(prompt: str, temp: float = 0.0) -> str:
    payload = json.dumps({"model": MODEL_NAME, "prompt": prompt, "stream": False, "options": {"temperature": temp}}).encode()
    req = urllib.request.Request(OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode()).get("response", "").strip()

def ask_database(question: str, db_path: str = DEFAULT_DB):
    with connect_ro(db_path) as conn:
        schema = "\n".join(r["sql"] for r in conn.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL").fetchall())
    raw_sql = ask_ollama(f"Schema:\n{schema}\nWrite ONE SQLite SELECT query only. No markdown.\nQuestion: {question}", temp=0.0)
    try:
        safe_sql = ValidatedSQLQuery(sql=raw_sql).sql
    except ValidationError as exc:
        return {"question": question, "blocked": True, "reason": str(exc), "raw_sql": raw_sql}
    with connect_ro(db_path) as conn:
        rows = [dict(r) for r in conn.execute(safe_sql).fetchall()]
    ans = "No matching records found." if not rows else ask_ollama(f"Question: {question}\nRows: {json.dumps([{k: v for k, v in r.items() if k != "metadata_json"} for r in rows[:10]])}\nSummarize concisely in 1-2 sentences.", temp=0.2)
    return {"question": question, "sql": safe_sql, "row_count": len(rows), "answer": ans}
