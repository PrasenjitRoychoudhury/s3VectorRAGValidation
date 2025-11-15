# lambda_function.py — Aurora pgvector retrieval evaluation (aligned with S3 Vector evaluation)
from __future__ import annotations
import os, io, csv, json, math, time, logging, hashlib, statistics
from typing import Dict, List, Tuple, Any, Optional

import boto3
from botocore.config import Config

# ========= Config =========
REGION         = os.getenv("AWS_REGION_USE", "us-east-1")
EMBED_MODEL_ID = os.getenv("EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")

# Aurora (RDS Data API)
AURORA_CLUSTER_ARN = os.getenv("AURORA_CLUSTER_ARN")
AURORA_SECRET_ARN  = os.getenv("AURORA_SECRET_ARN")
AURORA_DB_NAME     = os.getenv("AURORA_DB_NAME", "postgres")
AURORA_TABLE       = os.getenv("AURORA_TABLE", "kb_chunks")
AURORA_PROBES      = int(os.getenv("AURORA_PROBES", "0"))  # if >0, SET ivfflat.probes

# Metrics parameters — identical to S3 Vector
TOP_K     = int(os.getenv("TOP_K", "10"))
DIAG_K    = int(os.getenv("DIAG_K", "30"))
TOP1_DIST_CUTOFF = float(os.getenv("TOP1_DIST_CUTOFF", "0.2"))

EXPORT_S3_URI = os.getenv("EXPORT_S3_URI")  # optional CSV export (s3://bucket/path.csv or s3://bucket/prefix/)

# Service limits
MAX_TOPK = 1000  # Aurora doesn’t have the 30 hard limit like S3 Vector

# Column names for CSV parsing (consistent with S3 Vector)
COL_QID   = "query_id"
COL_QTXT  = "query_text"
COL_REL_Q = "query_id"
COL_REL_K = "doc_key"
COL_REL_R = "relevance"
COL_REL_U = "s3_uri"
COL_REL_I = "chunk_index"

# ========= Logging =========
log = logging.getLogger()
if not log.handlers:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
log.setLevel(logging.INFO)

log.info("Environment check:")
log.info("  AURORA_TABLE = %r", AURORA_TABLE)
log.info("  TOP_K = %s", TOP_K)
log.info("  DIAG_K = %s", DIAG_K)
log.info("  TOP1_DIST_CUTOFF = %s", TOP1_DIST_CUTOFF)
log.info("  EMBED_MODEL_ID = %s", EMBED_MODEL_ID)

# ========= AWS clients =========
cfg        = Config(retries={"max_attempts": 3, "mode": "standard"})
session    = boto3.session.Session(region_name=REGION)
bedrock_rt = session.client("bedrock-runtime", region_name=REGION, config=cfg)
rds        = session.client("rds-data",        region_name=REGION, config=cfg)
s3_client  = session.client("s3",              region_name=REGION, config=cfg)

# ========= Test Data (aligned with S3 Vector — 50 queries + duplicate header row) =========
QUERIES_CSV = """query_id,query_text
query_id,query_text
Q1,What is Mercury's average distance from the Sun?
Q2,Why is Venus called the Morning Star?
Q3,What is the distance from Earth to the Sun?
Q4,What is the gravity on Mars?
Q5,Which planet has the most moons?
Q6,Which planet has rings?
Q7,What is the axial tilt of Uranus?
Q8,Which planet is farthest from the Sun?
Q9,Is Pluto classified as a dwarf planet?
Q10,What is the average distance from Earth to its Moon?
Q11,What is Phobos?
Q12,Name Mars's smaller moon.
Q13,Which moon is the most volcanically active in the Solar System?
Q14,Which Jovian moon is thought to have a subsurface ocean?
Q15,Which is the largest moon in the Solar System?
Q16,Which Jovian moon is heavily cratered and ancient?
Q17,Which moon has a thick atmosphere and methane lakes?
Q18,Which moon has geysers of water-ice?
Q19,Which Saturnian moon has wispy terrain?
Q20,Which Saturnian moon shows bright cliffs and ice?
Q21,Which Saturnian moon has the large Odysseus crater?
Q22,Which moon is known for the Herschel crater resembling the Death Star?
Q23,Which moon has a two-tone coloration with a dark leading hemisphere?
Q24,Which Uranian moon is heavily cratered and named after a Shakespeare character?
Q25,Which is the largest moon of Uranus?
Q26,Which Uranian moon appears darkest?
Q27,Which Uranian moon has dramatic terraced 'chevron' features?
Q28,Which Uranian moon shows signs of resurfacing and valleys?
Q29,Which moon orbits Neptune in a retrograde direction?
Q30,What is Pluto's largest moon?
Q31,Which document contains planetary freshness experiment notes?
Q32,Name all planets in the Solar System with ring systems.
Q33,Which planet has the most extreme axial tilt?
Q34,Which planet has the fastest rotation?
Q35,Which planet has the hottest surface temperature?
Q36,Which planet is known as the Red Planet?
Q37,Which is the smallest planet in the Solar System?
Q38,Which is the largest planet in the Solar System?
Q39,Which planet hosts the Great Red Spot?
Q40,Which planet appears deep blue due to methane in its atmosphere?
Q41,Which planet is often called Earth's twin?
Q42,How many natural satellites does Earth have?
Q43,Name the two moons of Mars.
Q44,List the four Galilean moons of Jupiter.
Q45,Name two Saturnian moons associated with subsurface oceans or active geology.
Q46,Which is Neptune's largest moon?
Q47,Describe the Pluto–Charon binary system at a high level.
Q48,Which planet has moons named after Shakespearean characters?
Q49,Which planet has the strongest magnetic field?
Q50,Which planet is closest to the Sun?
"""

# Updated to match S3 Vector qrels (31 docs; stable-key mapping)
QRELS_CSV = """query_id,doc_key,relevance,s3_uri,chunk_index
Q1,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_mercury.txt,0
Q2,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_venus.txt,0
Q3,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_earth.txt,0
Q4,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_mars.txt,0
Q5,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_jupiter.txt,0
Q5,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_saturn.txt,0
Q6,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_saturn.txt,0
Q7,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_uranus.txt,0
Q8,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_neptune.txt,0
Q9,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_pluto.txt,0
Q10,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_moon.txt,0
Q11,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_phobos.txt,0
Q12,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_deimos.txt,0
Q13,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_io.txt,0
Q14,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_europa.txt,0
Q15,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_ganymede.txt,0
Q16,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_callisto.txt,0
Q17,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_titan.txt,0
Q18,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_enceladus.txt,0
Q19,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_rhea.txt,0
Q20,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_dione.txt,0
Q21,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_tethys.txt,0
Q22,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_mimas.txt,0
Q23,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_iapetus.txt,0
Q24,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_oberon.txt,0
Q25,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_titania.txt,0
Q26,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_umbriel.txt,0
Q27,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_miranda.txt,0
Q28,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_ariel.txt,0
Q29,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_triton.txt,0
Q30,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_charon.txt,0
Q31,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/lab_freshness_planetary.txt,0
Q32,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_saturn.txt,0
Q32,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_jupiter.txt,0
Q32,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_uranus.txt,0
Q32,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_neptune.txt,0
Q33,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_uranus.txt,0
Q34,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_jupiter.txt,0
Q35,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_venus.txt,0
Q36,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_mars.txt,0
Q37,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_mercury.txt,0
Q38,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_jupiter.txt,0
Q39,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_jupiter.txt,0
Q40,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_neptune.txt,0
Q41,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_venus.txt,0
Q42,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_moon.txt,0
Q42,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_earth.txt,0
Q43,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_phobos.txt,0
Q43,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_deimos.txt,0
Q44,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_io.txt,0
Q44,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_europa.txt,0
Q44,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_ganymede.txt,0
Q44,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_callisto.txt,0
Q45,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_enceladus.txt,0
Q45,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_titan.txt,0
Q46,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_triton.txt,0
Q47,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_pluto.txt,0
Q47,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_charon.txt,0
Q48,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_uranus.txt,0
Q48,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_titania.txt,0
Q48,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/moon_oberon.txt,0
Q49,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_jupiter.txt,0
Q50,,1,s3://vectors3detailsforplanets.prc.xyasdfadsr211231/planet/planet_mercury.txt,0
"""

# ========= Utilities =========
def _clamp_k(k: int) -> int:
    k2 = max(1, min(int(k), MAX_TOPK))
    if k2 != k:
        log.info("Clamping requested topK=%s to service max=%s", k, MAX_TOPK)
    return k2

def load_csv(text: str) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    reader = csv.DictReader(io.StringIO(text))
    for r in reader:
        rows.append({(k.strip() if isinstance(k, str) else k):
                     (r[k].strip() if isinstance(r[k], str) else r[k]) for k in r})
    return rows

def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", "ignore")).hexdigest()

def stable_key(s3_uri: str, idx: int) -> str:
    return sha256_hex(f"{s3_uri}#{idx}")[:32]

def to_vector_literal(vec: List[float]) -> str:
    return "[" + ",".join(str(float(x)) for x in vec) + "]"

# ========= Bedrock embedding =========
def embed_query(text: str) -> Tuple[List[float], float]:
    t0 = time.perf_counter()
    body = {"inputText": text}
    try:
        resp = bedrock_rt.invoke_model(
            modelId=EMBED_MODEL_ID,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body),
        )
        payload = json.loads(resp["body"].read())
        vec = payload.get("embedding") or payload.get("embeddings") or payload.get("vectors")
        if not isinstance(vec, list):
            raise RuntimeError(f"Unexpected embedding response: {payload}")
        ms = (time.perf_counter() - t0) * 1000.0
        return vec, ms
    except Exception as e:
        log.error(f"Embedding error with model {EMBED_MODEL_ID}: {e}")
        raise

# ========= Aurora Data API =========
def _param(name: str, val: Any) -> Dict[str, Any]:
    if isinstance(val, int):    return {"name": name, "value": {"longValue": val}}
    if isinstance(val, float):  return {"name": name, "value": {"doubleValue": val}}
    if isinstance(val, bool):   return {"name": name, "value": {"booleanValue": val}}
    if val is None:             return {"name": name, "value": {"isNull": True}}
    return {"name": name, "value": {"stringValue": str(val)}}

def exec_sql(sql: str, params: Optional[List[Dict[str, Any]]] = None, tx: Optional[str] = None):
    if not AURORA_CLUSTER_ARN or not AURORA_SECRET_ARN:
        raise RuntimeError("Missing AURORA_CLUSTER_ARN or AURORA_SECRET_ARN")
    kwargs = {
        "secretArn": AURORA_SECRET_ARN,
        "resourceArn": AURORA_CLUSTER_ARN,
        "database": AURORA_DB_NAME,
        "sql": sql,
    }
    if params: kwargs["parameters"] = params
    if tx:     kwargs["transactionId"] = tx
    return rds.execute_statement(**kwargs)

def begin_tx() -> str:
    resp = rds.begin_transaction(
        secretArn=AURORA_SECRET_ARN,
        resourceArn=AURORA_CLUSTER_ARN,
        database=AURORA_DB_NAME,
    )
    return resp["transactionId"]

def commit_tx(tx: str):
    rds.commit_transaction(
        secretArn=AURORA_SECRET_ARN,
        resourceArn=AURORA_CLUSTER_ARN,
        transactionId=tx,
    )

def rollback_tx(tx: str):
    rds.rollback_transaction(
        secretArn=AURORA_SECRET_ARN,
        resourceArn=AURORA_CLUSTER_ARN,
        transactionId=tx,
    )

# ========= Retrieval (Aurora) =========
def query_topk(vec: List[float], k: int) -> Tuple[List[Dict[str, Any]], float]:
    if not AURORA_TABLE or AURORA_TABLE.isdigit():
        raise ValueError(f"Invalid AURORA_TABLE value: {repr(AURORA_TABLE)}")
    k = _clamp_k(k)
    qvec = to_vector_literal(vec)
    t0 = time.perf_counter()

    tx = None
    try:
        if AURORA_PROBES > 0:
            tx = begin_tx()
            exec_sql("SET ivfflat.probes = :p;", [_param("p", AURORA_PROBES)], tx)

        sql = f"""
            WITH q AS (SELECT :qvec::vector(1024) AS v)
            SELECT key, metadata::text AS metadata_text, (embedding <=> q.v) AS distance
            FROM {AURORA_TABLE}, q
            ORDER BY embedding <=> q.v
            LIMIT {int(k)}
        """
        resp = exec_sql(sql, params=[_param("qvec", qvec)], tx=tx)
        if tx:
            commit_tx(tx)
    except Exception as e:
        log.error(f"Query error: {e}")
        if tx:
            try: rollback_tx(tx)
            except Exception: pass
        raise

    ms = (time.perf_counter() - t0) * 1000.0

    items: List[Dict[str, Any]] = []
    for rec in resp.get("records", []):
        key = rec[0].get("stringValue") if len(rec) > 0 else None
        metadata_text = rec[1].get("stringValue") if len(rec) > 1 else None
        distance = None
        if len(rec) > 2:
            v = rec[2]
            distance = v.get("doubleValue") or v.get("longValue") or v.get("stringValue")
            if isinstance(distance, str):
                try: distance = float(distance)
                except Exception: distance = None

        md_obj = {}
        if metadata_text:
            try: md_obj = json.loads(metadata_text)
            except Exception: md_obj = {"_raw": metadata_text}
        items.append({"key": key, "distance": distance, "metadata": md_obj})
    return items, ms

def get_existing_keys(keys: List[str]) -> Dict[str, Dict[str, Any]]:
    present: Dict[str, Dict[str, Any]] = {}
    if not keys:
        return present

    log.info("Checking %d keys for existence in table: %s", len(keys), AURORA_TABLE)
    BATCH_SIZE = 50
    for i in range(0, len(keys), BATCH_SIZE):
        batch = keys[i:i+BATCH_SIZE]
        valid = [k for k in batch if k and len(k) == 32 and all(c in '0123456789abcdef' for c in k.lower())]
        if not valid:
            continue
        lits = ",".join(f"'{k}'" for k in valid)
        try:
            sql = f"""
                SELECT key, metadata::text AS metadata_text
                FROM {AURORA_TABLE}
                WHERE TRIM(key) IN ({lits})
            """
            resp = exec_sql(sql)
            for rec in resp.get("records", []):
                key = rec[0].get("stringValue")
                md  = rec[1].get("stringValue") if len(rec) > 1 else None
                md_obj = {}
                if md:
                    try: md_obj = json.loads(md)
                    except Exception: md_obj = {"_raw": md}
                if key:
                    present[key.strip()] = {"key": key.strip(), "metadata": md_obj}
        except Exception as e:
            log.warning("Existence check batch error: %s", e)
            continue
    log.info("Found %d existing keys out of %d checked", len(present), len(keys))
    return present

def extract_key(hit: Dict[str, Any]) -> Optional[str]:
    if "key" in hit: return hit["key"]
    if "id"  in hit: return hit["id"]
    if "vectorKey" in hit: return hit["vectorKey"]
    md = hit.get("metadata") or {}
    if isinstance(md, dict) and "key" in md: return md["key"]
    return None

def extract_distance(hit: Dict[str, Any]) -> Optional[float]:
    d = hit.get("distance")
    try:
        return float(d) if d is not None else None
    except Exception:
        return None

# ========= Metrics =========
def dcg(scores: List[int]) -> float:
    return sum((2**rel - 1.0) / math.log2(i+2.0) for i, rel in enumerate(scores) if rel > 0)

def ndcg_at_k(rels: List[int], ideal_rels: List[int]) -> float:
    denom = dcg(ideal_rels)
    return (dcg(rels) / denom) if denom > 0 else 0.0

def recall_at_k(relevant_set: set, retrieved_keys: List[str]) -> float:
    if not relevant_set:
        return 0.0
    hits = sum(1 for k in retrieved_keys if k in relevant_set)
    return hits / float(len(relevant_set))

def precision_at_k(relevant_set: set, retrieved_keys: List[str], k: int) -> float:
    if k <= 0: return 0.0
    hits = sum(1 for x in retrieved_keys[:k] if x in relevant_set)
    return hits / float(k)

def hitrate_at_k(relevant_set: set, retrieved_keys: List[str], k: int) -> float:
    return 1.0 if any(x in relevant_set for x in retrieved_keys[:k]) else 0.0

def first_relevant_rank(relevant_set: set, retrieved_keys: List[str], k: int) -> Optional[int]:
    for i, x in enumerate(retrieved_keys[:k], start=1):
        if x in relevant_set:
            return i
    return None

def reciprocal_rank_at_k(relevant_set: set, retrieved_keys: List[str], k: int) -> float:
    r = first_relevant_rank(relevant_set, retrieved_keys, k)
    return 1.0 / float(r) if r is not None else 0.0

def average_precision_at_k(relevant_set: set, retrieved_keys: List[str], k: int, total_relevant: int) -> float:
    if total_relevant <= 0:
        return 0.0
    hits = 0
    ap_sum = 0.0
    for r, x in enumerate(retrieved_keys[:k], start=1):
        if x in relevant_set:
            hits += 1
            ap_sum += hits / float(r)
    return ap_sum / float(total_relevant)

# ========= Qrels =========
def build_qrels(qrels_rows: List[Dict[str, str]]) -> Tuple[Dict[str, set], Dict[str, Dict[str, int]], List[str]]:
    relevant_set: Dict[str, set] = {}
    graded_rel:   Dict[str, Dict[str, int]] = {}
    all_keys: List[str] = []
    mapped, dropped = 0, 0

    for r in qrels_rows:
        qid = r.get(COL_REL_Q, "")
        rel_raw = r.get(COL_REL_R, "1")
        try:
            rel = int(float(rel_raw))
        except Exception:
            rel = 1 if str(rel_raw).strip() not in ("", "0", "0.0") else 0

        key = (r.get(COL_REL_K) or "").strip()
        if key and key.lower().startswith("probe"):
            continue

        if not (len(key) == 32 and all(c in "0123456789abcdef" for c in key.lower())):
            s3_uri = (r.get(COL_REL_U) or "").strip()
            idx_s  = (r.get(COL_REL_I) or "").strip()
            if s3_uri and idx_s.isdigit():
                key = stable_key(s3_uri, int(idx_s))
            else:
                dropped += 1
                continue

        graded_rel.setdefault(qid, {})[key] = rel
        if rel > 0:
            relevant_set.setdefault(qid, set()).add(key)
        all_keys.append(key)
        mapped += 1

    log.info("Qrels mapped: %d  dropped(unmappable): %d", mapped, dropped)
    return relevant_set, graded_rel, all_keys

# ========= Export (CSV to S3) =========
def _parse_s3_uri(uri: str) -> Tuple[str, str]:
    assert uri.startswith("s3://"), "EXPORT_S3_URI must start with s3://"
    p = uri[5:]
    bkt, _, key = p.partition("/")
    if not bkt or not key:
        raise ValueError("EXPORT_S3_URI must include bucket and key prefix")
    return bkt, key

def export_per_query_csv_to_s3(rows: List[Dict[str, Any]], s3_uri: str) -> str:
    bucket, key = _parse_s3_uri(s3_uri)
    fieldnames = [
        "qid", "recall@K", "precision@K", "hitrate@K", "mrr@K", "map@K",
        "first_rel_rank", "top1_is_relevant", "top1_distance", "grounded@1_cutoff",
        "any_relevant_in_topK", "bestRelevantRank<=DIAG_K",
        "embed_ms", "query_ms",
        "retrieved_keys"
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fieldnames)
    w.writeheader()
    for r in rows:
        w.writerow(r)
    data = buf.getvalue().encode("utf-8")
    s3_client.put_object(Bucket=bucket, Key=key, Body=data, ContentType="text/csv; charset=utf-8")
    return f"s3://{bucket}/{key}"

# ========= Evaluation =========
def evaluate(queries: List[Dict[str, str]], qrels_rows: List[Dict[str, str]], k: int, diag_k: int):
    k = _clamp_k(k)
    diag_k = _clamp_k(diag_k)

    relevant_set_map, graded_rel, qrel_keys = build_qrels(qrels_rows)

    present_map = get_existing_keys(qrel_keys)
    present = set(present_map.keys())
    missing = [kk for kk in qrel_keys if kk not in present]
    log.info("Qrels existence: present=%d  missing=%d", len(present), len(missing))
    if missing[:5]:
        log.info("Missing sample keys: %s", missing[:5])

    per_query, recalls, ndcgs = [], [], []

    grounded_top1_binary = 0
    grounded_top1_cutoff = 0
    hallucinated_count   = 0
    total_qs             = 0

    first_rel_ranks: List[int] = []
    top1_distances: List[float] = []
    rel_hit_distances: List[float] = []
    embed_times_ms: List[float] = []
    query_times_ms: List[float] = []

    export_rows: List[Dict[str, Any]] = []

    for q in queries:
        qid, text = q[COL_QID], q[COL_QTXT]
        vec, embed_ms = embed_query(text)
        hits_k, query_ms = query_topk(vec, k)

        keys_k = [extract_key(h) for h in hits_k]
        dists_k = [extract_distance(h) for h in hits_k]
        pairs = [(k1, d1) for (k1, d1) in zip(keys_k, dists_k)
                 if k1 and not k1.lower().startswith("probe")]
        keys_k = [p[0] for p in pairs]
        dists_k = [p[1] for p in pairs]

        if diag_k > k:
            hits_d, _ = query_topk(vec, diag_k)
        else:
            hits_d = hits_k
        keys_d = [extract_key(h) for h in hits_d]
        keys_d = [kk for kk in keys_d if kk and not kk.lower().startswith("probe")]

        relevant_set = relevant_set_map.get(qid, set())
        total_rel_for_q = len(relevant_set)

        rels_at_k = [1 if key in relevant_set else 0 for key in keys_k]
        r_at_k    = recall_at_k(relevant_set, keys_k)
        p_at_k    = precision_at_k(relevant_set, keys_k, k)
        hr_at_k   = hitrate_at_k(relevant_set, keys_k, k)
        rr_at_k   = reciprocal_rank_at_k(relevant_set, keys_k, k)
        ap_at_k   = average_precision_at_k(relevant_set, keys_k, k, total_rel_for_q)
        ideal     = sorted(graded_rel.get(qid, {}).values(), reverse=True)[:k]
        ndcg      = ndcg_at_k(rels_at_k, ideal) if ideal else 0.0

        best_rank = None
        for rank, key in enumerate(keys_d, start=1):
            if key in relevant_set:
                best_rank = rank
                break

        top1_is_rel = False
        top1_dist   = None
        if keys_k:
            top1_is_rel = keys_k[0] in relevant_set
            top1_dist   = dists_k[0] if len(dists_k) > 0 else None

        any_rel = (hr_at_k > 0.0)

        grounded_top1_binary += 1 if top1_is_rel else 0
        grounded_top1_cutoff += 1 if (top1_is_rel and (top1_dist is not None) and (top1_dist <= TOP1_DIST_CUTOFF)) else 0
        hallucinated_count   += 1 if not any_rel else 0

        if top1_dist is not None:
            top1_distances.append(top1_dist)
        for kk, dd in zip(keys_k, dists_k):
            if kk in relevant_set and dd is not None:
                rel_hit_distances.append(dd)

        embed_times_ms.append(embed_ms)
        query_times_ms.append(query_ms)

        if hits_k:
            md0 = hits_k[0].get("metadata") or {}
            log.info(
                "QID=%s  R@%d=%.3f  P@%d=%.3f  HR@%d=%.3f  MRR@%d=%.3f  MAP@%d=%.3f  nDCG@%d=%.3f  bestRelRank<=%d: %s  top1_rel=%s  top1_dist=%s  any_in_topK=%s  emb=%.1fms  qry=%.1fms  top0.s3_uri=%s  top0.chunk=%s",
                qid, k, r_at_k, k, p_at_k, k, hr_at_k, k, rr_at_k, k, ap_at_k, k, ndcg, diag_k,
                best_rank if best_rank else "N/A", top1_is_rel,
                f"{top1_dist:.4f}" if top1_dist is not None else "NA",
                any_rel, embed_ms, query_ms, md0.get("s3_uri"), md0.get("chunk_index")
            )

        if best_rank is not None:
            first_rel_ranks.append(best_rank)
        total_qs += 1

        export_rows.append({
            "qid": qid,
            "recall@K": r_at_k,
            "precision@K": p_at_k,
            "hitrate@K": hr_at_k,
            "mrr@K": rr_at_k,
            "map@K": ap_at_k,
            "first_rel_rank": best_rank if best_rank is not None else "",
            "top1_is_relevant": top1_is_rel,
            "top1_distance": top1_dist if top1_dist is not None else "",
            "grounded@1_cutoff": (top1_is_rel and (top1_dist is not None) and (top1_dist <= TOP1_DIST_CUTOFF)),
            "any_relevant_in_topK": any_rel,
            "bestRelevantRank<=DIAG_K": best_rank if best_rank is not None else "",
            "embed_ms": round(embed_ms, 2),
            "query_ms": round(query_ms, 2),
            "retrieved_keys": "|".join(keys_k)
        })

        per_query.append({
            "qid": qid,
            f"recall@{k}": r_at_k,
            f"precision@{k}": p_at_k,
            f"hitrate@{k}": hr_at_k,
            f"mrr@{k}": rr_at_k,
            f"map@{k}": ap_at_k,
            f"nDCG@{k}": ndcg,
            "bestRelevantRank<=%d" % diag_k: best_rank,
            f"retrieved@{k}": keys_k,
            "top1_is_relevant": top1_is_rel,
            "top1_distance": top1_dist,
            "grounded@1_cutoff": (top1_is_rel and (top1_dist is not None) and (top1_dist <= TOP1_DIST_CUTOFF)),
            "any_relevant_in_topK": any_rel,
            "embed_ms": embed_ms,
            "query_ms": query_ms
        })
        recalls.append(r_at_k)
        ndcgs.append(ndcg)

    overall_recall = (sum(recalls)/len(recalls)) if recalls else 0.0
    overall_ndcg   = (sum(ndcgs)/len(ndcgs))     if ndcgs   else 0.0
    grounded_rate1 = (grounded_top1_binary/total_qs) if total_qs else 0.0
    grounded_cut   = (grounded_top1_cutoff/total_qs) if total_qs else 0.0
    halluc_rate    = (hallucinated_count/total_qs)   if total_qs else 0.0

    avg_first_rank = (sum(first_rel_ranks)/len(first_rel_ranks)) if first_rel_ranks else None
    top1_mean_dist = (statistics.mean(top1_distances) if top1_distances else None)
    top1_median    = (statistics.median(top1_distances) if top1_distances else None)
    rel_mean_dist  = (statistics.mean(rel_hit_distances) if rel_hit_distances else None)

    avg_embed_ms = statistics.mean(embed_times_ms) if embed_times_ms else 0.0
    avg_query_ms = statistics.mean(query_times_ms) if query_times_ms else 0.0

    overall = {
        "queries": total_qs,
        f"Recall@{k}": overall_recall,
        f"nDCG@{k}":   overall_ndcg,
        f"Precision@{k}": statistics.mean([row["precision@K"] for row in export_rows]) if export_rows else 0.0,
        f"HitRate@{k}":   statistics.mean([row["hitrate@K"] for row in export_rows]) if export_rows else 0.0,
        f"MRR@{k}":       statistics.mean([row["mrr@K"] for row in export_rows]) if export_rows else 0.0,
        f"MAP@{k}":       statistics.mean([row["map@K"] for row in export_rows]) if export_rows else 0.0,
        "AvgFirstRelevantRank": avg_first_rank,
        "Top1DistanceMean": top1_mean_dist,
        "Top1DistanceMedian": top1_median,
        "RelevantHitDistanceMean@K": rel_mean_dist,
        "Grounded@1 answer rate": grounded_rate1,
        f"Grounded@1 answer rate (dist<={TOP1_DIST_CUTOFF})": grounded_cut,
        f"Hallucination@{k} rate": halluc_rate,
        "AvgEmbedMs": avg_embed_ms,
        "AvgQueryMs": avg_query_ms,
        "qrels_present": len(present),
        "qrels_missing": len(missing),
    }

    export_uri = None
    if EXPORT_S3_URI:
        try:
            export_uri = EXPORT_S3_URI
            if export_uri.endswith("/"):
                ts = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
                export_uri = export_uri + f"aurora_eval_{ts}.csv"
            export_uri = export_per_query_csv_to_s3(export_rows, export_uri)
            overall["export_csv"] = export_uri
            log.info("Wrote per-query CSV to %s", export_uri)
        except Exception as e:
            log.warning("CSV export failed: %s", e)

    return {"overall": overall, "per_query": per_query}

# ========= Lambda handler =========
def lambda_handler(event, context):
    log.info("Starting Aurora pgvector evaluation...")
    queries = load_csv(QUERIES_CSV)
    qrels   = load_csv(QRELS_CSV)
    log.info("Loaded %d queries and %d qrels", len(queries), len(qrels))
    result  = evaluate(queries, qrels, TOP_K, DIAG_K)

    overall = result["overall"]
    log.info("=== EVALUATION COMPLETE ===")
    log.info("Queries: %s", overall['queries'])
    log.info("Recall@%d: %.3f", TOP_K, overall[f"Recall@{TOP_K}"])
    log.info("Precision@%d: %.3f", TOP_K, overall[f"Precision@{TOP_K}"])
    log.info("HitRate@%d: %.3f", TOP_K, overall[f"HitRate@{TOP_K}"])
    log.info("MRR@%d: %.3f", TOP_K, overall[f"MRR@{TOP_K}"])
    log.info("MAP@%d: %.3f", TOP_K, overall[f"MAP@{TOP_K}"])
    log.info("nDCG@%d: %.3f", TOP_K, overall[f"nDCG@{TOP_K}"])
    log.info("Grounded@1 rate: %.3f", overall["Grounded@1 answer rate"])
    log.info("Hallucination@%d rate: %.3f", TOP_K, overall[f"Hallucination@{TOP_K} rate"])
    log.info("Avg embedding latency: %.1fms", overall["AvgEmbedMs"])
    log.info("Avg query latency: %.1fms", overall["AvgQueryMs"])
    if overall.get("export_csv"):
        log.info("Results exported to: %s", overall["export_csv"])
    log.info("OVERALL: %s", json.dumps(overall))
    return {"ok": True, "report": result}
