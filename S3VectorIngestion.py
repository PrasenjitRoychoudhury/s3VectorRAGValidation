# lambda_function.py
from __future__ import annotations
import os, json, time, hashlib, logging, re
from typing import List, Dict, Any, Tuple, Optional

import boto3
from botocore.config import Config

# ========= Config via env vars =========
VECTOR_BUCKET_NAME  = os.getenv("VECTOR_BUCKET_NAME")                      # e.g., "my-s3vector-bucket"
INDEX_NAME          = os.getenv("INDEX_NAME")                              # e.g., "kb-embeddings-planets2"
EMBED_MODEL_ID      = os.getenv("EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v2:0")
AWS_REGION          = os.getenv("AWS_REGION_USE", "us-east-1")

# Discover input
S3_DOC_URIS         = os.getenv("S3_DOC_URIS", "")                         # comma-separated .txt URIs
S3_DISCOVERY_PREFIX = os.getenv("S3_DISCOVERY_PREFIX", "")                 # s3://bucket/prefix/

# Optional filter for “planets only” ingestion (regex applied to object key)
FILE_REGEX          = os.getenv("FILE_REGEX", r"(?i)(mercury|venus|earth|mars|jupiter|saturn|uranus|neptune).*\.txt$")

# Chunking (character-based)
CHUNK_CHARS         = int(os.getenv("CHUNK_CHARS", "1800"))
CHUNK_OVERLAP       = int(os.getenv("CHUNK_OVERLAP", "200"))

# Batch & retries
BATCH_SIZE          = int(os.getenv("BATCH_SIZE", "64"))
MAX_TRIES           = int(os.getenv("MAX_TRIES", "3"))

# Metadata tags
SPACE_TAG           = os.getenv("KB_SPACE", "SolarKB")
SOURCE_TAG          = os.getenv("KB_SOURCE", "S3TXT")
SNAPSHOT_ID         = os.getenv("SNAPSHOT_ID", time.strftime("SNAP-%Y%m%d-%H%M%S", time.gmtime()))

# Keying mode
# - "stable": key = hash(s3_uri + chunk_index)      → overwrite same key on updates (best for freshness tests)
# - "content": key = hash(s3_uri + chunk_index + text_snippet)
KEY_MODE            = os.getenv("KEY_MODE", "stable").lower()  # "stable" | "content"

# Safety & diagnostics
DRY_RUN             = os.getenv("DRY_RUN", "false").lower() == "true"      # if true → skip put_vectors()
MAX_DOCS            = int(os.getenv("MAX_DOCS", "0"))                      # 0 = no limit

# Hints / checks for index settings (defaults enforce 1024-dim + cosine)
INDEX_DIM_HINT      = int(os.getenv("INDEX_DIM_HINT", "1024"))             # expected embedding dimension
INDEX_DISTANCE_HINT = os.getenv("INDEX_DISTANCE_HINT", "cosine").lower()   # expected distance metric (cosine|l2|dot)

# ========= Logging =========
log = logging.getLogger()
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log.setLevel(logging.INFO)

# ========= AWS clients =========
cfg = Config(retries={"max_attempts": 3, "mode": "standard"})
session     = boto3.session.Session(region_name=AWS_REGION)
s3          = session.client("s3", config=cfg)
bedrock_rt  = session.client("bedrock-runtime", region_name=AWS_REGION, config=cfg)
try:
    s3vectors = session.client("s3vectors", region_name=AWS_REGION, config=cfg)
except Exception as e:
    s3vectors = None
    log.warning("s3vectors client not available in this runtime: %s", e)

# ========= Helpers =========
S3_URI_RE = re.compile(r"^s3://([^/]+)/(.+)$")

def parse_s3_uri(s3_uri: str) -> Tuple[str, str]:
    m = S3_URI_RE.match(s3_uri or "")
    if not m:
        raise ValueError(f"Invalid S3 URI: {s3_uri}")
    return m.group(1), m.group(2)

def list_txt_under_prefix(s3_prefix: str, file_regex: Optional[str]) -> List[str]:
    bucket, prefix = parse_s3_uri(s3_prefix)
    if not prefix.endswith("/"):
        prefix += "/"
    uris: List[str] = []
    token = None
    pat = re.compile(file_regex) if file_regex else None
    while True:
        params = {"Bucket": bucket, "Prefix": prefix, "MaxKeys": 1000}
        if token:
            params["ContinuationToken"] = token
        resp = s3.list_objects_v2(**params)
        for obj in resp.get("Contents", []):
            key = obj["Key"]
            if key.lower().endswith(".txt"):
                if pat is None or pat.search(key):
                    uris.append(f"s3://{bucket}/{key}")
        if resp.get("IsTruncated"):
            token = resp.get("NextContinuationToken")
        else:
            break
    return uris

def read_text_from_s3(s3_uri: str) -> str:
    bkt, key = parse_s3_uri(s3_uri)
    if not key.lower().endswith(".txt"):
        raise ValueError(f"Refusing non-.txt object: {s3_uri}")
    obj = s3.get_object(Bucket=bkt, Key=key)
    data = obj["Body"].read()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")

def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def chunk_text(text: str, chunk_chars: int, overlap: int) -> List[str]:
    text = text.strip()
    n = len(text)
    chunks: List[str] = []
    start = 0
    while start < n:
        end = min(n, start + chunk_chars)
        chunk = normalize_ws(text[start:end])
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = max(end - overlap, 0)
    return chunks

def embed_chunk(text: str, model_id: str) -> List[float]:
    # Titan v2 text embeddings default to 1024-d; we will validate after a probe.
    body = {"inputText": text}
    resp = bedrock_rt.invoke_model(
        modelId=model_id,
        contentType="application/json",
        accept="application/json",
        body=json.dumps(body),
    )
    payload = json.loads(resp["body"].read())
    vec = payload.get("embedding")
    if not isinstance(vec, list):
        raise RuntimeError(f"Unexpected embedding response: {payload}")
    return vec

def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", "ignore")).hexdigest()

def make_vector_id(s3_uri: str, idx: int, text: str) -> str:
    if KEY_MODE == "content":
        h = sha256_hex(f"{s3_uri}#{idx}#{text[:256]}")
    else:
        h = sha256_hex(f"{s3_uri}#{idx}")
    return h[:32]

def payload_hash(text: str) -> str:
    return sha256_hex(text)[:16]

def put_vectors_to_s3vector(vectors: List[Dict[str, Any]]) -> Dict[str, Any]:
    if s3vectors is None:
        raise RuntimeError(
            "boto3 s3vectors client not available in this Lambda runtime. "
            "Update your Lambda layer/SDK to include S3 Vector."
        )
    tries = 0
    while True:
        try:
            return s3vectors.put_vectors(
                vectorBucketName=VECTOR_BUCKET_NAME,
                indexName=INDEX_NAME,
                vectors=vectors,
            )
        except Exception as e:
            tries += 1
            if tries >= MAX_TRIES:
                raise
            time.sleep(0.5 * tries)

def maybe_describe_index() -> Optional[Dict[str, Any]]:
    """Best-effort: verify index dimension=1024 and distance=cosine if API is available."""
    if s3vectors is None:
        return None
    for fn in ("describe_index", "get_index", "describeIndex", "getIndex"):
        if hasattr(s3vectors, fn):
            try:
                desc = getattr(s3vectors, fn)(vectorBucketName=VECTOR_BUCKET_NAME, indexName=INDEX_NAME)
                return desc
            except Exception as e:
                log.warning("Index describe call '%s' failed (continuing): %s", fn, e)
                return None
    log.info("No describe_index/get_index method on s3vectors client; skipping index validation.")
    return None

def validate_index_settings():
    desc = maybe_describe_index()
    if not desc:
        log.info("Skipping index setting validation (no describe available).")
        return
    # Heuristic extraction (different SDKs may nest fields differently)
    try:
        cfg = desc.get("index", desc).get("config", desc.get("config", {}))
        dim = int(cfg.get("dimension") or cfg.get("vectorDimension") or 0)
        metric = str(cfg.get("distanceMetric") or cfg.get("metric") or "").lower()
        if INDEX_DIM_HINT and dim and dim != INDEX_DIM_HINT:
            raise RuntimeError(f"S3 Vector index '{INDEX_NAME}' dimension={dim}, expected {INDEX_DIM_HINT}.")
        if INDEX_DISTANCE_HINT and metric and metric != INDEX_DISTANCE_HINT:
            raise RuntimeError(f"S3 Vector index '{INDEX_NAME}' distanceMetric={metric}, expected {INDEX_DISTANCE_HINT}.")
        log.info("INDEX OK: name=%s dim=%s distance=%s", INDEX_NAME, dim or "?", metric or "?")
    except Exception as e:
        # If fields aren't present or parsing failed, log and continue
        log.warning("Could not fully validate index settings (continuing): %s", e)

def validate_config() -> None:
    log.info("CONFIG: bucket=%s index=%s region=%s model=%s chunk=%s overlap=%s batch=%s key_mode=%s snapshot=%s dry_run=%s max_docs=%s file_regex=%s idx_dim_hint=%s idx_metric_hint=%s",
             VECTOR_BUCKET_NAME, INDEX_NAME, AWS_REGION, EMBED_MODEL_ID, CHUNK_CHARS, CHUNK_OVERLAP, BATCH_SIZE,
             KEY_MODE, SNAPSHOT_ID, DRY_RUN, MAX_DOCS, FILE_REGEX, INDEX_DIM_HINT or "unset", INDEX_DISTANCE_HINT or "unset")
    missing = [n for n,v in [
        ("VECTOR_BUCKET_NAME", VECTOR_BUCKET_NAME),
        ("INDEX_NAME", INDEX_NAME),
        ("AWS_REGION", AWS_REGION),
        ("EMBEDDING_MODEL_ID", EMBED_MODEL_ID),
    ] if not v]
    if missing:
        raise ValueError(f"Missing required env vars: {missing}")
    # quick sanity: get one embedding to inspect dimension
    probe_vec = embed_chunk("dimension probe", EMBED_MODEL_ID)
    dim = len(probe_vec)
    if INDEX_DIM_HINT and INDEX_DIM_HINT != dim:
        raise RuntimeError(f"INDEX_DIM_HINT={INDEX_DIM_HINT} but embed_dim={dim}. Ensure your model returns 1024-d.")
    log.info("EMBEDDING DIM = %d (INDEX_DIM_HINT=%s)", dim, INDEX_DIM_HINT or "unset")
    # optional: validate index settings
    validate_index_settings()

def process_txt_object(s3_uri: str) -> Dict[str, Any]:
    log.info("processing %s", s3_uri)
    text = read_text_from_s3(s3_uri)
    if not text.strip():
        raise RuntimeError(f"No text in {s3_uri}")

    # 1) Chunk
    chunks = chunk_text(text, CHUNK_CHARS, CHUNK_OVERLAP)
    log.info("chunked %s into %d chunk(s)", s3_uri, len(chunks))

    # Optional document-level marker (helps eval/gold matching)
    doc_marker = None
    m = re.search(r"MARKER:\s*([A-Z0-9_\-]+)", text)
    if m:
        doc_marker = m.group(1)

    # 2) Embed + build S3 Vector records
    out_vectors: List[Dict[str, Any]] = []
    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for i, chunk in enumerate(chunks):
        vec = embed_chunk(chunk, EMBED_MODEL_ID)
        # Defensive: ensure vectors are 1024 long when hint is set
        if INDEX_DIM_HINT and len(vec) != INDEX_DIM_HINT:
            raise RuntimeError(f"Embedding length {len(vec)} != expected {INDEX_DIM_HINT} for {s3_uri} chunk {i}")
        vid = make_vector_id(s3_uri, i, chunk)
        meta = {
            "space": SPACE_TAG,
            "source": SOURCE_TAG,
            "snapshot": SNAPSHOT_ID,
            "s3_uri": s3_uri,
            "chunk_index": i,
            "model": EMBED_MODEL_ID,
            "payload_hash": payload_hash(chunk),
            "marker": doc_marker or "",
            "updated_at": now_iso,
        }
        out_vectors.append({
            "key": vid,
            "data": {"float32": vec},  # S3 Vector expects float32 list
            "metadata": meta,
        })

    # 3) Put into S3 Vector in batches (unless dry-run)
    inserted = 0
    if DRY_RUN:
        log.info("DRY_RUN=true → skipping put_vectors. Would insert: %d", len(out_vectors))
    else:
        for j in range(0, len(out_vectors), BATCH_SIZE):
            batch = out_vectors[j:j+BATCH_SIZE]
            put_vectors_to_s3vector(batch)
            inserted += len(batch)
            log.info("put_vectors batch=%d running_total=%d", len(batch), inserted)

    return {"document": s3_uri, "chunks": len(chunks), "inserted": inserted, "snapshot": SNAPSHOT_ID}

def extract_inputs(event: Dict[str, Any]) -> Dict[str, Any]:
    s3_uris: List[str] = []
    s3_prefix: Optional[str] = None
    # Allow direct or agent-style payloads
    for c in [event.get("inputText"), event.get("payload")]:
        if isinstance(c, str):
            try:
                obj = json.loads(c)
                if isinstance(obj, dict):
                    s3_uris = obj.get("s3_uris") or s3_uris
                    s3_prefix = obj.get("s3_prefix") or s3_prefix
            except json.JSONDecodeError:
                pass
        elif isinstance(c, dict):
            s3_uris = c.get("s3_uris") or s3_uris
            s3_prefix = c.get("s3_prefix") or s3_prefix

    if "s3_uris" in event:   s3_uris = event["s3_uris"]
    if "s3_prefix" in event: s3_prefix = event["s3_prefix"]

    if not s3_uris and S3_DOC_URIS:
        s3_uris = [u.strip() for u in S3_DOC_URIS.split(",") if u.strip()]
    if not s3_prefix and S3_DISCOVERY_PREFIX:
        s3_prefix = S3_DISCOVERY_PREFIX

    if s3_prefix:
        discovered = list_txt_under_prefix(s3_prefix, FILE_REGEX)
        if not discovered:
            raise ValueError(f"No .txt files found under prefix (after regex filter): {s3_prefix}")
        s3_uris = (s3_uris or []) + discovered

    # Strict .txt only
    s3_uris = [u for u in s3_uris if u.lower().endswith(".txt")]
    if MAX_DOCS and len(s3_uris) > MAX_DOCS:
        s3_uris = s3_uris[:MAX_DOCS]

    if not s3_uris:
        raise ValueError("No .txt S3 URIs provided/found. Use 's3_prefix' or 'S3_DISCOVERY_PREFIX' pointing to your planets folder.")
    return {"s3_uris": s3_uris}

def agent_ok(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "messageVersion": "1.0",
        "response": {
            "actionGroup": os.getenv("ACTION_GROUP", "kb-ingest"),
            "apiPath": "/embed/s3-txt",
            "httpMethod": "POST",
            "httpStatusCode": 200,
            "responseBody": {"application/json": {"body": json.dumps({"results": results})}}
        }
    }

def agent_err(msg: str, code: int = 500) -> Dict[str, Any]:
    return {
        "messageVersion": "1.0",
        "response": {
            "actionGroup": os.getenv("ACTION_GROUP", "kb-ingest"),
            "apiPath": "/embed/s3-txt",
            "httpMethod": "POST",
            "httpStatusCode": code,
            "responseBody": {"application/json": {"body": json.dumps({"error": msg})}}
        }
    }

def lambda_handler(event, context):
    log.info("event.head %s", json.dumps(event)[:2000])
    try:
        validate_config()
        inputs = extract_inputs(event)
        results = [process_txt_object(u) for u in inputs["s3_uris"]]
        if any(k in event for k in ["agentId", "messageVersion", "sessionId"]):
            return agent_ok(results)
        return {"ok": True, "results": results}
    except Exception as e:
        log.exception("ingest.failed %s", e)
        if any(k in event for k in ["agentId", "messageVersion", "sessionId"]):
            return agent_err(str(e))
        return {"ok": False, "error": str(e)}
