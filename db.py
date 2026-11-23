"""Where the data lives - portable by design.

The project folder is the source of truth, so copying the folder to another
computer takes everything with it:

  data/gestures.csv            hand gesture samples (one row = one frame)
  data/training_runs.jsonl     result of every train.py run
  data/presentations.jsonl     every presentation (time per slide, actions)
  gesture_model.joblib         the trained model the app uses
  confusion_matrix.png         from the last training

MongoDB is a mirror of those files (database "hand_slides": collections
gestures, training_runs, presentations) for browsing in MongoDB Compass.
When the app connects it syncs MongoDB to the files, so on a new computer
with MongoDB the data appears there automatically; without MongoDB the app
just uses the files.
"""
import csv
import datetime as dt
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
GESTURES_CSV = os.path.join(DATA_DIR, "gestures.csv")
RUNS_FILE = os.path.join(DATA_DIR, "training_runs.jsonl")
PRES_FILE = os.path.join(DATA_DIR, "presentations.jsonl")

MONGO_URI = os.environ.get("HAND_SLIDES_MONGO", "mongodb://localhost:27017")
DB_NAME = os.environ.get("HAND_SLIDES_DB", "hand_slides")
FEATURE_COLS = [f"{a}{i}" for i in range(21) for a in "xy"]   # see common.features
META_COLS = ["person", "label", "hand", "session", "created_at"]

_db = None  # None = not tried yet, False = not available


# ---------------------------------------------------------------- files
def now_iso():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _read_csv():
    if not os.path.exists(GESTURES_CSV):
        return pd.DataFrame(columns=META_COLS + FEATURE_COLS)
    df = pd.read_csv(GESTURES_CSV)
    for c, default in (("hand", "Right"), ("session", ""), ("created_at", "")):
        if c not in df.columns:           # older files had only person, label, features
            df[c] = default
    return df[META_COLS + FEATURE_COLS]


def _write_csv(df):
    os.makedirs(DATA_DIR, exist_ok=True)
    df[META_COLS + FEATURE_COLS].to_csv(GESTURES_CSV, index=False)


def _read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _append_jsonl(path, doc):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(doc, ensure_ascii=False) + "\n")


def _to_mongo(doc):
    """created_at text -> real date, so Compass can sort and filter by it."""
    d = dict(doc)
    try:
        d["created_at"] = dt.datetime.fromisoformat(d["created_at"])
    except Exception:
        pass
    return d


def _gesture_docs(df):
    feats = df[FEATURE_COLS].to_numpy(dtype=float).round(5).tolist()
    return [_to_mongo({"person": r.person, "label": r.label, "hand": r.hand,
                       "session": str(r.session), "created_at": str(r.created_at), "features": f})
            for r, f in zip(df[META_COLS].itertuples(index=False), feats)]


# ---------------------------------------------------------------- MongoDB mirror
def _dump(db, coll, path):
    """MongoDB has data the folder doesn't (made before files were the source): save it."""
    for d in db[coll].find({}, {"_id": 0}).sort("created_at", 1):
        if isinstance(d.get("created_at"), dt.datetime):
            d["created_at"] = d["created_at"].isoformat(timespec="seconds")
        _append_jsonl(path, d)


def _sync(db):
    """Make MongoDB match the files in data/ (never the other way round, except
    once when the folder has no file yet but MongoDB already has data)."""
    n_mongo = db.gestures.count_documents({})
    if not os.path.exists(GESTURES_CSV) and n_mongo:
        rows = list(db.gestures.find({}, {"_id": 0}))
        df = pd.DataFrame([{**{c: r.get(c, "") for c in META_COLS},
                            **dict(zip(FEATURE_COLS, r["features"]))} for r in rows])
        df["created_at"] = df["created_at"].astype(str)
        _write_csv(df)
    df = _read_csv()
    if n_mongo != len(df):
        db.gestures.delete_many({})
        if len(df):
            db.gestures.insert_many(_gesture_docs(df))
    for coll, path in (("training_runs", RUNS_FILE), ("presentations", PRES_FILE)):
        n = db[coll].count_documents({})
        if not os.path.exists(path) and n:
            _dump(db, coll, path)
        docs = _read_jsonl(path)
        if n != len(docs):
            db[coll].delete_many({})
            if docs:
                db[coll].insert_many([_to_mongo(d) for d in docs])


def get_db():
    """The MongoDB mirror, or None when MongoDB is not on this computer / not running."""
    global _db
    if _db is None:
        try:
            from pymongo import MongoClient
            client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=1500)
            client.admin.command("ping")
            _db = client[DB_NAME]
            have = set(_db.list_collection_names())
            for name in ("gestures", "training_runs", "presentations"):
                if name not in have:
                    _db.create_collection(name)
            _db.gestures.create_index([("person", 1), ("label", 1)])
            _sync(_db)
        except Exception:
            _db = False
    return None if _db is False else _db


def backend():
    if get_db() is not None:
        return f"โฟลเดอร์ data + MongoDB ({DB_NAME})"
    return "โฟลเดอร์ data (ไม่มี MongoDB ในเครื่องนี้)"


# ---------------------------------------------------------------- gestures
def save_samples(person, label, rows, session):
    """rows = [(hand 'Left'/'Right', features array of 63)] for one key press."""
    if not rows:
        return
    t = now_iso()
    df = pd.DataFrame([{"person": person, "label": label, "hand": hand, "session": session,
                        "created_at": t, **dict(zip(FEATURE_COLS, [round(float(v), 5) for v in f]))}
                       for hand, f in rows])
    os.makedirs(DATA_DIR, exist_ok=True)
    new = not os.path.exists(GESTURES_CSV)
    df[META_COLS + FEATURE_COLS].to_csv(GESTURES_CSV, mode="a", header=new, index=False)
    db = get_db()
    if db is not None:
        db.gestures.insert_many(_gesture_docs(df))


def load_samples():
    """DataFrame with columns person, label, hand, session, created_at, x0, y0, z0, ..."""
    return _read_csv()


def count_by_label():
    return _read_csv()["label"].value_counts().to_dict()


def total_samples():
    return len(_read_csv())


def count_by_person():
    """{person: {label: n}}"""
    out = {}
    for (p, l), n in _read_csv().groupby(["person", "label"]).size().items():
        out.setdefault(p, {})[l] = int(n)
    return out


def delete_person(person):
    """Remove every sample of one person (folder and MongoDB). Returns how many."""
    df = _read_csv()
    keep = df[df["person"] != person]
    _write_csv(keep)
    db = get_db()
    if db is not None:
        db.gestures.delete_many({"person": person})
    return len(df) - len(keep)


# ---------------------------------------------------------------- training runs / presentations
def _save_doc(path, coll, doc):
    doc = {"created_at": now_iso(), **doc}
    _append_jsonl(path, doc)
    db = get_db()
    if db is not None:
        db[coll].insert_one(_to_mongo(doc))
    return doc


def save_training_run(doc):
    return _save_doc(RUNS_FILE, "training_runs", doc)


def last_training_run():
    runs = _read_jsonl(RUNS_FILE)
    return runs[-1] if runs else None


def save_presentation(doc):
    return _save_doc(PRES_FILE, "presentations", doc)
