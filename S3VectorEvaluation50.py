# lambda_function.py — Retrieval eval with richer scientific metrics, per-K curves,
# category breakdowns, bootstrapped CIs, distance/latency percentiles, and CSV export.
from __future__ import annotations
import io, csv, json, math, logging, hashlib, statistics, time, random
from typing import Dict, List, Tuple, Any, Optional

import boto3
from botocore.config import Config

# ========= Config =========
REGION         = "us-east-1"
VECTOR_BUCKET  = "prc-custom-s3-bucket.study.xrewerwxce132231xx"
INDEX_NAME     = "kb-embeddings-planets2"
EMBED_MODEL_ID = "amazon.titan-embed-text-v2:0"

# Requested K's (will be clamped to service limits)
TOP_K          = 10
DIAG_K         = 30  # service max is 30
K_LIST         = [1, 3, 5, 10]  # additional curve metrics computed off DIAG_K retrieval

# Grounded@1 distance cutoff (for cosine "distance": lower is better)
TOP1_DIST_CUTOFF = float(0.2)  # tweak as you like

# Optional CSV export of per-query rows. Example: s3://my-bucket/evals/run1.csv
EXPORT_S3_URI  = None  # e.g., "s3://my-bucket/evals/planets_eval.csv"

# Bootstrapping for 95% CIs over queries (set to 0 to disable)
N_BOOTSTRAPS   = 200
CI_ALPHA       = 0.05

# Column names for hardcoded CSVs
COL_QID   = "query_id"
COL_QTXT  = "query_text"
COL_REL_Q = "query_id"
COL_REL_K = "doc_key"
COL_REL_R = "relevance"
COL_REL_U = "s3_uri"        # optional
COL_REL_I = "chunk_index"   # optional

# ========= Logging =========
log = logging.getLogger()
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log.setLevel(logging.INFO)

# ========= AWS clients =========
cfg        = Config(retries={"max_attempts": 3, "mode": "standard"})
session    = boto3.session.Session(region_name=REGION)
bedrock_rt = session.client("bedrock-runtime", region_name=REGION, config=cfg)
s3vectors  = session.client("s3vectors", region_name=REGION, config=cfg)
s3_client  = session.client("s3", region_name=REGION, config=cfg)

# ========= Test Data (aligned with S3 Vector version — 50 queries) =========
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

# ========= Limits & utils =========
MAX_TOPK = 30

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
    # Matches ingest KEY_MODE="stable": sha256(f"{s3_uri}#{idx}")[:32]
    return sha256_hex(f"{s3_uri}#{idx}")[:32]

# Category helpers (for per-segment analysis)
CAT_FRESH = "freshness"
CAT_MOON  = "moon"
CAT_PLAN  = "planet"
CAT_OTHER = "other"

def _cat_from_s3(s3_uri: str) -> str:
    s = (s3_uri or "").lower()
    if "lab_freshness" in s:
        return CAT_FRESH
    if "/moon_" in s:
        return CAT_MOON
    if "/planet_" in s:
        return CAT_PLAN
    return CAT_OTHER

# ========= Embedding & Vector ops =========
def embed_query(text: str) -> Tuple[List[float], float]:
    t0 = time.perf_counter()
    body = {"inputText": text}
    resp = bedrock_rt.invoke_model(
        modelId=EMBED_MODEL_ID,
        contentType="application/json",
        accept="application/json",
        body=json.dumps(body),
    )
    payload = json.loads(resp["body"].read())
    vec = payload.get("embedding")
    if not isinstance(vec, list):
        raise RuntimeError(f"Unexpected embedding response: {payload}")
    ms = (time.perf_counter() - t0) * 1000.0
    return vec, ms

def query_topk(vec: List[float], k: int) -> Tuple[List[Dict[str, Any]], float]:
    t0 = time.perf_counter()
    k = _clamp_k(k)
    resp = s3vectors.query_vectors(
        vectorBucketName=VECTOR_BUCKET,
        indexName=INDEX_NAME,
        topK=k,
        queryVector={"float32": vec},
        returnMetadata=True,
        returnDistance=True,
    )
    ms = (time.perf_counter() - t0) * 1000.0
    return resp.get("vectors", []), ms

def get_vectors_by_keys(keys: List[str]) -> Dict[str, Dict[str, Any]]:
    """Return map of key -> vector record for keys that exist (ignores missing)."""
    out: Dict[str, Dict[str, Any]] = {}
    step = 128
    for i in range(0, len(keys), step):
        batch = keys[i:i+step]
        resp = s3vectors.get_vectors(
            vectorBucketName=VECTOR_BUCKET,
            indexName=INDEX_NAME,
            keys=batch,
            returnMetadata=True,
        )
        items = resp.get("vectors") or []
        for it in items:
            k = it.get("key") or (it.get("metadata") or {}).get("key")
            if k:
                out[k] = it
    return out

def extract_key(hit: Dict[str, Any]) -> Optional[str]:
    if "key" in hit: return hit["key"]
    if "id"  in hit: return hit["id"]
    if "vectorKey" in hit: return hit["vectorKey"]
    md = hit.get("metadata") or {}
    if isinstance(md, dict) and "key" in md: return md["key"]
    return None

def extract_distance(hit: Dict[str, Any]) -> Optional[float]:
    # S3 Vectors returns "distance" for cosine metric (lower is better)
    d = hit.get("distance")
    try:
        return float(d) if d is not None else None
    except Exception:
        return None

# ========= Metrics =========
def dcg(scores: List[float]) -> float:
    return sum((2**rel - 1.0) / math.log2(i+2.0) for i, rel in enumerate(scores) if rel > 0)

def ndcg_at_k(rels: List[float], ideal_rels: List[float]) -> float:
    denom = dcg(ideal_rels)
    return (dcg(rels) / denom) if denom > 0 else 0.0

def recall_at_k(relevant_set: set, retrieved_keys: List[str]) -> float:
    if not relevant_set:
        return 0.0
    hit = sum(1 for k in retrieved_keys if k in relevant_set)
    return hit / float(len(relevant_set))

def precision_at_k(relevant_set: set, retrieved_keys: List[str], k: int) -> float:
    if k <= 0: return 0.0
    hit = sum(1 for kx in retrieved_keys[:k] if kx in relevant_set)
    return hit / float(k)

def hitrate_at_k(relevant_set: set, retrieved_keys: List[str], k: int) -> float:
    return 1.0 if any(kx in relevant_set for kx in retrieved_keys[:k]) else 0.0

def first_relevant_rank(relevant_set: set, retrieved_keys: List[str], k: int) -> Optional[int]:
    for i, kx in enumerate(retrieved_keys[:k], start=1):
        if kx in relevant_set:
            return i
    return None

def reciprocal_rank_at_k(relevant_set: set, retrieved_keys: List[str], k: int) -> float:
    r = first_relevant_rank(relevant_set, retrieved_keys, k)
    return 1.0 / float(r) if r is not None else 0.0

def average_precision_at_k(relevant_set: set, retrieved_keys: List[str], k: int, total_relevant: int) -> float:
    """AP@K sums precision@r at each relevant hit r<=K, divided by total relevant.
       If no relevant exist for the query, AP=0 by convention."""
    if total_relevant <= 0:
        return 0.0
    hits = 0
    ap_sum = 0.0
    for r, kx in enumerate(retrieved_keys[:k], start=1):
        if kx in relevant_set:
            hits += 1
            ap_sum += hits / float(r)
    return ap_sum / float(total_relevant)

# R-Precision: precision at R = number of relevant for the query
def r_precision(relevant_set: set, retrieved_keys: List[str]) -> float:
    R = len(relevant_set)
    if R <= 0:
        return 0.0
    hit = sum(1 for kx in retrieved_keys[:R] if kx in relevant_set)
    return hit / float(R)

# ========= Qrels mapping & diagnostics =========
def build_qrels(qrels_rows: List[Dict[str, str]]):
    relevant_set: Dict[str, set] = {}
    graded_rel:   Dict[str, Dict[str, float]] = {}
    all_keys: List[str] = []
    qid_to_cat: Dict[str, str] = {}
    mapped, dropped = 0, 0

    for r in qrels_rows:
        qid = r.get(COL_REL_Q, "")
        rel_raw = r.get(COL_REL_R, "1")
        try:
            rel = float(rel_raw)
        except Exception:
            rel = 1.0 if str(rel_raw).strip() not in ("", "0", "0.0") else 0.0

        key = (r.get(COL_REL_K) or "").strip()
        if key and key.lower().startswith("probe"):
            continue

        if not (len(key) == 32 and all(c in "0123456789abcdef" for c in key.lower())):
            s3_uri = (r.get(COL_REL_U) or "").strip()
            idx_s  = (r.get(COL_REL_I) or "").strip()
            if s3_uri and idx_s.isdigit():
                key = stable_key(s3_uri, int(idx_s))
                # derive category for this qid from s3_uri (first matching wins with priority freshness>moon>planet)
                cat_now = _cat_from_s3(s3_uri)
                prev = qid_to_cat.get(qid)
                if prev is None or (prev != CAT_FRESH and cat_now == CAT_FRESH) or (prev == CAT_PLAN and cat_now == CAT_MOON):
                    qid_to_cat[qid] = cat_now
            else:
                dropped += 1
                continue

        graded_rel.setdefault(qid, {})[key] = rel
        if rel > 0:
            relevant_set.setdefault(qid, set()).add(key)
        all_keys.append(key)
        mapped += 1

    log.info("Qrels mapped: %d  dropped(unmappable): %d", mapped, dropped)
    return relevant_set, graded_rel, all_keys, qid_to_cat

# ========= Export =========
def _parse_s3_uri(uri: str) -> Tuple[str, str]:
    assert uri.startswith("s3://"), "EXPORT_S3_URI must start with s3://"
    p = uri[5:]
    bkt, _, key = p.partition("/")
    if not bkt or not key:
        raise ValueError("EXPORT_S3_URI must include bucket and key prefix")
    return bkt, key

def export_per_query_csv_to_s3(rows: List[Dict[str, Any]], s3_uri: str) -> str:
    bucket, key = _parse_s3_uri(s3_uri)
    # Ensure stable column order
    fieldnames = [
        "qid", "category", "recall@K", "precision@K", "hitrate@K", "mrr@K", "map@K",
        "first_rel_rank", "top1_is_relevant", "top1_distance", "grounded@1_cutoff",
        "any_relevant_in_topK", "bestRelevantRank<=DIAG_K",
        "embed_ms", "query_ms", "top0_s3_uri", "top0_chunk",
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

# ========= Bootstrap utils =========
def _percentile(xs: List[float], q: float) -> float:
    if not xs: return float('nan')
    xs2 = sorted(xs)
    k = (len(xs2)-1) * q
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return xs2[int(k)]
    d0 = xs2[f] * (c - k)
    d1 = xs2[c] * (k - f)
    return d0 + d1

def bootstrap_ci(values: List[float], n_boot: int = N_BOOTSTRAPS, alpha: float = CI_ALPHA) -> Tuple[float, float, float]:
    if n_boot <= 0 or not values:
        mu = statistics.mean(values) if values else 0.0
        return (mu, None, None)
    n = len(values)
    rng = random.Random(1337)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for __ in range(n)]
        means.append(statistics.mean(sample))
    means.sort()
    lo = means[int((alpha/2) * n_boot)]
    hi = means[int((1 - alpha/2) * n_boot) - 1]
    return (statistics.mean(values), lo, hi)

# ========= Evaluation =========
def evaluate(queries: List[Dict[str, str]], qrels_rows: List[Dict[str, str]], k: int, diag_k: int):
    k = _clamp_k(k)
    diag_k = _clamp_k(diag_k)

    relevant_set_map, graded_rel, qrel_keys, qid_to_cat = build_qrels(qrels_rows)

    # Existence preflight
    present_map = get_vectors_by_keys(qrel_keys)
    present = set(present_map.keys())
    missing = [kk for kk in qrel_keys if kk not in present]
    log.info("Qrels existence: present=%d  missing=%d", len(present), len(missing))
    if missing[:5]:
        log.info("Missing sample keys: %s", missing[:5])

    per_query = []

    # Simulation tallies
    grounded_top1_binary = 0         # top-1 relevant (binary)
    grounded_top1_cutoff = 0         # top-1 relevant AND distance <= τ
    hallucinated_count   = 0         # no relevant in top-K
    coverage_diag        = 0         # any relevant in top DIAG_K
    total_qs             = 0

    # Aggregates
    first_rel_ranks: List[int] = []
    top1_distances: List[float] = []
    rel_hit_distances: List[float] = []
    embed_times_ms: List[float] = []
    query_times_ms: List[float] = []

    # Per-K aggregations (computed from DIAG_K list to avoid repeated service calls)
    perK_recalls:   Dict[int, List[float]] = {kk: [] for kk in K_LIST}
    perK_precisions:Dict[int, List[float]] = {kk: [] for kk in K_LIST}
    perK_hitrates:  Dict[int, List[float]] = {kk: [] for kk in K_LIST}
    perK_rrs:       Dict[int, List[float]] = {kk: [] for kk in K_LIST}
    perK_maps:      Dict[int, List[float]] = {kk: [] for kk in K_LIST}
    perK_ndcgs:     Dict[int, List[float]] = {kk: [] for kk in K_LIST}
    rprecisions:    List[float] = []

    # Per-category aggregations (for TOP_K)
    cat_metrics = {
        CAT_PLAN: {"recall": [], "ndcg": [], "precision": [], "hitrate": [], "mrr": [], "map": []},
        CAT_MOON: {"recall": [], "ndcg": [], "precision": [], "hitrate": [], "mrr": [], "map": []},
        CAT_FRESH:{"recall": [], "ndcg": [], "precision": [], "hitrate": [], "mrr": [], "map": []},
        CAT_OTHER:{"recall": [], "ndcg": [], "precision": [], "hitrate": [], "mrr": [], "map": []},
    }

    # For CSV export
    export_rows: List[Dict[str, Any]] = []

    for q in queries:
        qid, text = q[COL_QID], q[COL_QTXT]
        vec, embed_ms = embed_query(text)

        # Retrieve once at DIAG_K for all per-K metrics
        hits_d, query_ms = query_topk(vec, diag_k)

        # Extract keys & distances; drop probes
        keys_d = [extract_key(h) for h in hits_d]
        dists_d = [extract_distance(h) for h in hits_d]
        pairs_d = [(k1, d1) for (k1, d1) in zip(keys_d, dists_d) if k1 and not k1.lower().startswith("probe")]
        keys_d = [p[0] for p in pairs_d]
        dists_d = [p[1] for p in pairs_d]

        # Main-k view is simply the first k entries of DIAG list
        keys_k = keys_d[:k]
        dists_k = dists_d[:k]

        # Helpful top0 metadata for export
        md0 = (hits_d[0].get("metadata") if hits_d else {}) or {}
        top0_uri = md0.get("s3_uri")
        top0_chunk = md0.get("chunk_index")

        relevant_set = relevant_set_map.get(qid, set())
        total_rel_for_q = len(relevant_set)
        graded_map = graded_rel.get(qid, {})

        # --- metrics @K (graded nDCG)
        rels_at_k = [graded_map.get(key, 0.0) for key in keys_k]  # graded now
        ideal     = sorted(graded_map.values(), reverse=True)[:k]
        r_at_k    = recall_at_k(relevant_set, keys_k)
        p_at_k    = precision_at_k(relevant_set, keys_k, k)
        hr_at_k   = hitrate_at_k(relevant_set, keys_k, k)
        rr_at_k   = reciprocal_rank_at_k(relevant_set, keys_k, k)
        ap_at_k   = average_precision_at_k(relevant_set, keys_k, k, total_rel_for_q)
        ndcg      = ndcg_at_k(rels_at_k, ideal) if ideal else 0.0

        # best rank diag, coverage at DIAG_K
        best_rank = None
        any_rel_diag = False
        for rank, key in enumerate(keys_d, start=1):
            if key in relevant_set:
                any_rel_diag = True
                if best_rank is None:
                    best_rank = rank
        coverage_diag += 1 if any_rel_diag else 0

        # top-1 assessments
        top1_is_rel = False
        top1_dist   = None
        if keys_k:
            top1_is_rel = keys_k[0] in relevant_set
            top1_dist   = dists_k[0] if len(dists_k) > 0 else None

        any_rel = (hr_at_k > 0.0)

        # grounded/hallucination tallies
        grounded_top1_binary += 1 if top1_is_rel else 0
        grounded_top1_cutoff += 1 if (top1_is_rel and (top1_dist is not None) and (top1_dist <= TOP1_DIST_CUTOFF)) else 0
        hallucinated_count   += 1 if not any_rel else 0

        # distance aggregates
        if top1_dist is not None:
            top1_distances.append(top1_dist)
        for kk1, dd in zip(keys_k, dists_k):
            if kk1 in relevant_set and dd is not None:
                rel_hit_distances.append(dd)

        # latency aggregates
        embed_times_ms.append(embed_ms)
        query_times_ms.append(query_ms)

        # R-precision @ DIAG_K window
        rprecisions.append(r_precision(relevant_set, keys_d))

        # Per-K curve values sliced from DIAG_K list
        for kk in K_LIST:
            kk2 = min(kk, diag_k)
            keys_kx = keys_d[:kk2]
            rels_kx = [graded_map.get(key, 0.0) for key in keys_kx]
            ideal_k = sorted(graded_map.values(), reverse=True)[:kk2]
            perK_recalls[kk].append(recall_at_k(relevant_set, keys_kx))
            perK_precisions[kk].append(precision_at_k(relevant_set, keys_kx, kk2))
            perK_hitrates[kk].append(hitrate_at_k(relevant_set, keys_kx, kk2))
            perK_rrs[kk].append(reciprocal_rank_at_k(relevant_set, keys_kx, kk2))
            perK_maps[kk].append(average_precision_at_k(relevant_set, keys_kx, kk2, total_rel_for_q))
            perK_ndcgs[kk].append(ndcg_at_k(rels_kx, ideal_k) if ideal_k else 0.0)

        # Category aggregation (TOP_K only)
        cat = qid_to_cat.get(qid, CAT_OTHER)
        cat_metrics[cat]["recall"].append(r_at_k)
        cat_metrics[cat]["ndcg"].append(ndcg)
        cat_metrics[cat]["precision"].append(p_at_k)
        cat_metrics[cat]["hitrate"].append(hr_at_k)
        cat_metrics[cat]["mrr"].append(rr_at_k)
        cat_metrics[cat]["map"].append(ap_at_k)

        # helpful log
        if keys_k:
            log.info(
                "QID=%s R@%d=%.3f P@%d=%.3f HR@%d=%.3f MRR@%d=%.3f MAP@%d=%.3f nDCG@%d=%.3f bestRelRank<=%d:%s top1_rel=%s top1_dist=%s any_in_topK=%s emb=%.1fms qry=%.1fms top0.s3_uri=%s top0.chunk=%s",
                qid, k, r_at_k, k, p_at_k, k, hr_at_k, k, rr_at_k, k, ap_at_k, k, ndcg, diag_k,
                best_rank if best_rank else "N/A", top1_is_rel, f"{top1_dist:.4f}" if top1_dist is not None else "NA",
                any_rel, embed_ms, query_ms, top0_uri, top0_chunk
            )
        else:
            log.info("QID=%s (no hits) emb=%.1fms qry=%.1fms", qid, embed_ms, query_ms)

        if best_rank is not None:
            first_rel_ranks.append(best_rank)
        total_qs += 1

        # collect per-query row for export
        export_rows.append({
            "qid": qid,
            "category": cat,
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
            "top0_s3_uri": top0_uri or "",
            "top0_chunk": top0_chunk if top0_chunk is not None else "",
            "retrieved_keys": "|".join(keys_k),
        })

        # store per-query for final report too (TOP_K view)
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
            "query_ms": query_ms,
            "category": cat,
        })

    # Headline metrics (macro over queries) for TOP_K
    recalls = [row[f"recall@{k}"] for row in per_query]
    ndcgs   = [row[f"nDCG@{k}"]   for row in per_query]
    precs   = [row[f"precision@{k}"] for row in per_query]
    hrs     = [row[f"hitrate@{k}"]   for row in per_query]
    rrs     = [row[f"mrr@{k}"]       for row in per_query]
    maps    = [row[f"map@{k}"]       for row in per_query]

    # Averages + simulation rates
    grounded_rate1 = (grounded_top1_binary/total_qs) if total_qs else 0.0
    grounded_cut   = (grounded_top1_cutoff/total_qs) if total_qs else 0.0
    halluc_rate    = (hallucinated_count/total_qs)   if total_qs else 0.0
    coverage_rate  = (coverage_diag/total_qs)        if total_qs else 0.0

    avg_first_rank = (sum(first_rel_ranks)/len(first_rel_ranks)) if first_rel_ranks else None
    top1_mean_dist = (statistics.mean(top1_distances) if top1_distances else None)
    top1_median    = (statistics.median(top1_distances) if top1_distances else None)
    rel_mean_dist  = (statistics.mean(rel_hit_distances) if rel_hit_distances else None)

    avg_embed_ms = statistics.mean(embed_times_ms) if embed_times_ms else 0.0
    avg_query_ms = statistics.mean(query_times_ms) if query_times_ms else 0.0
    p50_embed = statistics.median(embed_times_ms) if embed_times_ms else 0.0
    p95_embed = _percentile(embed_times_ms, 0.95) if embed_times_ms else 0.0
    p50_query = statistics.median(query_times_ms) if query_times_ms else 0.0
    p95_query = _percentile(query_times_ms, 0.95) if query_times_ms else 0.0

    # Per-K curves
    recall_curve = {f"Recall@{kk}": statistics.mean(perK_recalls[kk]) if perK_recalls[kk] else 0.0 for kk in K_LIST}
    ndcg_curve   = {f"nDCG@{kk}":   statistics.mean(perK_ndcgs[kk])  if perK_ndcgs[kk]  else 0.0 for kk in K_LIST}

    # Bootstrapped CIs for key metrics @TOP_K
    rec_mu, rec_lo, rec_hi = bootstrap_ci(recalls)
    ndc_mu, ndc_lo, ndc_hi = bootstrap_ci(ndcgs)
    pre_mu, pre_lo, pre_hi = bootstrap_ci(precs)
    hr_mu,  hr_lo,  hr_hi  = bootstrap_ci(hrs)
    rr_mu,  rr_lo,  rr_hi  = bootstrap_ci(rrs)
    map_mu, map_lo, map_hi = bootstrap_ci(maps)

    overall = {
        "queries": total_qs,
        f"Recall@{k}": rec_mu,
        f"nDCG@{k}":   ndc_mu,
        # Headline metrics:
        f"Precision@{k}": pre_mu,
        f"HitRate@{k}":   hr_mu,
        f"MRR@{k}":       rr_mu,
        f"MAP@{k}":       map_mu,
        # Confidence intervals
        f"Recall@{k}_CI95": [rec_lo, rec_hi],
        f"nDCG@{k}_CI95":   [ndc_lo, ndc_hi],
        f"Precision@{k}_CI95": [pre_lo, pre_hi],
        f"HitRate@{k}_CI95":   [hr_lo, hr_hi],
        f"MRR@{k}_CI95":       [rr_lo, rr_hi],
        f"MAP@{k}_CI95":       [map_lo, map_hi],
        # Distance stats:
        "AvgFirstRelevantRank": avg_first_rank,
        "Top1DistanceMean": top1_mean_dist,
        "Top1DistanceMedian": top1_median,
        "RelevantHitDistanceMean@K": rel_mean_dist,
        # Grounding/hallucination/coverage:
        "Grounded@1 answer rate": grounded_rate1,
        f"Grounded@1 answer rate (dist<={TOP1_DIST_CUTOFF:g})": grounded_cut,
        f"Hallucination@{k} rate": halluc_rate,
        f"Coverage@{diag_k}": coverage_rate,
        # Latency:
        "AvgEmbedMs": avg_embed_ms,
        "AvgQueryMs": avg_query_ms,
        "P50EmbedMs": p50_embed,
        "P95EmbedMs": p95_embed,
        "P50QueryMs": p50_query,
        "P95QueryMs": p95_query,
        # Curves:
        "RecallCurve": recall_curve,
        "nDCGCurve": ndcg_curve,
        # R-precision summary:
        "R-Precision": statistics.mean(rprecisions) if rprecisions else 0.0,
        # Existence diagnostics:
        "qrels_present": len(present),
        "qrels_missing": len(missing),
    }

    # Category breakdown @TOP_K
    overall["by_category"] = {}
    for cat, m in cat_metrics.items():
        if not m["recall"]:
            continue
        overall["by_category"][cat] = {
            f"Recall@{k}": statistics.mean(m["recall"]),
            f"nDCG@{k}":   statistics.mean(m["ndcg"]),
            f"Precision@{k}": statistics.mean(m["precision"]),
            f"HitRate@{k}":   statistics.mean(m["hitrate"]),
            f"MRR@{k}":       statistics.mean(m["mrr"]),
            f"MAP@{k}":       statistics.mean(m["map"]),
        }

    # Optional export to S3
    export_uri = None
    if EXPORT_S3_URI:
        try:
            export_uri = export_per_query_csv_to_s3(export_rows, EXPORT_S3_URI)
            overall["export_csv"] = export_uri
            log.info("Wrote per-query CSV to %s", export_uri)
        except Exception as e:
            log.warning("CSV export failed: %s", e)

    return {"overall": overall, "per_query": per_query}

# ========= Lambda handler =========
def lambda_handler(event, context):
    queries = load_csv(QUERIES_CSV)
    qrels   = load_csv(QRELS_CSV)
    result  = evaluate(queries, qrels, TOP_K, DIAG_K)
    log.info("OVERALL: %s", json.dumps(result["overall"]))
    return {"ok": True, "report": result}
