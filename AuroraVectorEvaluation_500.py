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
Q1,List canyons in the corpus.
Q2,List deserts in the corpus.
Q3,List forests in the corpus.
Q4,List glaciers in the corpus.
Q5,List islands in the corpus.
Q6,List lakes in the corpus.
Q7,List mountains in the corpus.
Q8,List plateaus in the corpus.
Q9,List rivers in the corpus.
Q10,List volcanos in the corpus.
Q11,Provide the metrics and location for Terra-Mountain-001.
Q12,Provide the metrics and location for Terra-Canyon-035.
Q13,Provide the metrics and location for Terra-Mountain-034.
Q14,Provide the metrics and location for Terra-Glacier-015.
Q15,Provide the metrics and location for Terra-Plateau-029.
Q16,Provide the metrics and location for Terra-Mountain-008.
Q17,Provide the metrics and location for Terra-Forest-036.
Q18,Provide the metrics and location for Terra-Canyon-019.
Q19,Provide the metrics and location for Terra-River-027.
Q20,Provide the metrics and location for Terra-Volcano-022.
Q21,Provide the metrics and location for Terra-Lake-035.
Q22,Provide the metrics and location for Terra-Forest-016.
Q23,Provide the metrics and location for Terra-Plateau-026.
Q24,Provide the metrics and location for Terra-Desert-048.
Q25,Provide the metrics and location for Terra-Desert-021.
Q26,Provide the metrics and location for Terra-Island-010.
Q27,Provide the metrics and location for Terra-Island-017.
Q28,Provide the metrics and location for Terra-River-009.
Q29,Provide the metrics and location for Terra-Mountain-030.
Q30,Provide the metrics and location for Terra-Lake-037.
Q31,Provide the metrics and location for Terra-Volcano-008.
Q32,Provide the metrics and location for Terra-Forest-029.
Q33,Provide the metrics and location for Terra-Volcano-027.
Q34,Provide the metrics and location for Terra-Forest-022.
Q35,Provide the metrics and location for Terra-Desert-003.
Q36,Provide the metrics and location for Terra-Plateau-028.
Q37,Provide the metrics and location for Terra-Plateau-025.
Q38,Provide the metrics and location for Terra-Desert-020.
Q39,Provide the metrics and location for Terra-Forest-004.
Q40,Provide the metrics and location for Terra-Desert-044.
Q41,Find mountains with elevation over 4000 meters.
Q42,Find rivers longer than 3000 km.
Q43,"Find lakes larger than 10,000 square kilometers."
Q44,"Find deserts with area exceeding 200,000 km²."
Q45,Find volcanoes with elevation over 2000 meters.
Q46,Find glaciers longer than 30 km.
Q47,Find canyons deeper than 800 meters.
Q48,"Find islands larger than 5,000 km²."
Q49,Find plateaus with average elevation above 2000 meters.
Q50,"Find forests larger than 100,000 km²."
Q51,List terrestrial objects located in the Northern Hemisphere (latitude > 0).
Q52,List terrestrial objects located in the Southern Hemisphere (latitude < 0).
Q53,List terrestrial objects located east of the Prime Meridian (longitude > 0).
Q54,List terrestrial objects located west of the Prime Meridian (longitude < 0).
Q55,List high-altitude mountains (elevation > 6000 m).
Q56,"Find major rivers with average discharge > 20,000 m³/s."
Q57,Find deep lakes with max depth > 800 m.
Q58,Find deserts with aridity index > 0.1.
Q59,Find thick glaciers (thickness > 300 m).
Q60,Find long canyons (length > 200 km).
Q61,Find islands with coastline length > 500 km.
Q62,"Find large plateaus (area > 100,000 km²)."
Q63,Find forests with dominant biome tropical.
Q64,Find volcanoes with last known activity after 1900.
Q65,Return the document describing Terra-Desert-034 with its metrics.
Q66,Return the document describing Terra-Volcano-024 with its metrics.
Q67,Return the document describing Terra-Forest-041 with its metrics.
Q68,Return the document describing Terra-Island-042 with its metrics.
Q69,Return the document describing Terra-River-001 with its metrics.
Q70,Return the document describing Terra-Canyon-037 with its metrics.
Q71,Return the document describing Terra-Forest-007 with its metrics.
Q72,Return the document describing Terra-River-050 with its metrics.
Q73,Return the document describing Terra-Mountain-049 with its metrics.
Q74,Return the document describing Terra-Mountain-037 with its metrics.
Q75,Return the document describing Terra-Island-008 with its metrics.
Q76,Return the document describing Terra-Lake-007 with its metrics.
Q77,Return the document describing Terra-Forest-009 with its metrics.
Q78,Return the document describing Terra-Mountain-010 with its metrics.
Q79,Return the document describing Terra-Glacier-001 with its metrics.
Q80,Return the document describing Terra-River-003 with its metrics.
Q81,Return the document describing Terra-Desert-042 with its metrics.
Q82,Return the document describing Terra-Plateau-022 with its metrics.
Q83,Return the document describing Terra-Desert-041 with its metrics.
Q84,Return the document describing Terra-Lake-033 with its metrics.
Q85,Return the document describing Terra-Island-012 with its metrics.
Q86,Return the document describing Terra-Glacier-013 with its metrics.
Q87,Return the document describing Terra-River-041 with its metrics.
Q88,Return the document describing Terra-Lake-020 with its metrics.
Q89,Return the document describing Terra-Canyon-012 with its metrics.
Q90,Return the document describing Terra-Desert-029 with its metrics.
Q91,Return the document describing Terra-Volcano-047 with its metrics.
Q92,Return the document describing Terra-Glacier-031 with its metrics.
Q93,Return the document describing Terra-Desert-016 with its metrics.
Q94,Return the document describing Terra-Forest-008 with its metrics.
Q95,Objects between latitudes 0° and 30° N.
Q96,Objects between latitudes 30° and 60° N.
Q97,Objects between latitudes 0° and 30° S.
Q98,Objects between latitudes 30° and 60° S.
Q99,Objects near the Prime Meridian (|lon| < 10°).
Q100,Objects near the Equator (|lat| < 5°).
"""

# Updated to match S3 Vector qrels (31 docs; stable-key mapping)
QRELS_CSV = """query_id,doc_key,relevance,s3_uri,chunk_index
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-001.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-002.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-003.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-004.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-005.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-006.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-007.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-008.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-009.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-010.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-011.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-012.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-013.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-014.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-015.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-016.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-017.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-018.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-019.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-020.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-021.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-022.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-023.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-024.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-025.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-026.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-027.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-028.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-029.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-030.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-031.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-032.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-033.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-034.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-035.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-036.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-037.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-038.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-039.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-040.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-041.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-042.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-043.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-044.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-045.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-046.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-047.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-048.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-049.txt,0
Q1,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-050.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-001.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-002.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-003.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-004.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-005.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-006.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-007.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-008.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-009.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-010.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-011.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-012.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-013.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-014.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-015.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-016.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-017.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-018.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-019.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-020.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-021.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-022.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-023.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-024.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-025.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-026.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-027.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-028.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-029.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-030.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-031.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-032.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-033.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-034.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-035.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-036.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-037.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-038.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-039.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-040.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-041.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-042.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-043.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-044.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-045.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-046.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-047.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-048.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-049.txt,0
Q2,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-050.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-001.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-002.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-003.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-004.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-005.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-006.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-007.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-008.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-009.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-010.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-011.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-012.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-013.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-014.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-015.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-016.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-017.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-018.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-019.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-020.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-021.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-022.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-023.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-024.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-025.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-026.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-027.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-028.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-029.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-030.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-031.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-032.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-033.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-034.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-035.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-036.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-037.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-038.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-039.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-040.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-041.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-042.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-043.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-044.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-045.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-046.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-047.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-048.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-049.txt,0
Q3,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-050.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-001.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-002.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-003.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-004.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-005.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-006.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-007.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-008.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-009.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-010.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-011.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-012.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-013.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-014.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-015.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-016.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-017.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-018.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-019.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-020.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-021.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-022.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-023.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-024.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-025.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-026.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-027.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-028.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-029.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-030.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-031.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-032.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-033.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-034.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-035.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-036.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-037.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-038.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-039.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-040.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-041.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-042.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-043.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-044.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-045.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-046.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-047.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-048.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-049.txt,0
Q4,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-050.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-001.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-002.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-003.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-004.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-005.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-006.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-007.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-008.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-009.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-010.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-011.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-012.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-013.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-014.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-015.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-016.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-017.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-018.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-019.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-020.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-021.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-022.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-023.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-024.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-025.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-026.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-027.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-028.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-029.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-030.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-031.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-032.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-033.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-034.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-035.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-036.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-037.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-038.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-039.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-040.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-041.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-042.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-043.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-044.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-045.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-046.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-047.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-048.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-049.txt,0
Q5,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-050.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-001.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-002.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-003.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-004.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-005.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-006.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-007.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-008.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-009.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-010.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-011.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-012.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-013.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-014.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-015.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-016.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-017.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-018.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-019.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-020.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-021.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-022.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-023.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-024.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-025.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-026.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-027.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-028.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-029.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-030.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-031.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-032.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-033.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-034.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-035.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-036.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-037.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-038.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-039.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-040.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-041.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-042.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-043.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-044.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-045.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-046.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-047.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-048.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-049.txt,0
Q6,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-050.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-001.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-002.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-003.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-004.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-005.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-006.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-007.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-008.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-009.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-010.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-011.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-012.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-013.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-014.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-015.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-016.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-017.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-018.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-019.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-020.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-021.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-022.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-023.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-024.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-025.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-026.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-027.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-028.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-029.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-030.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-031.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-032.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-033.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-034.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-035.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-036.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-037.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-038.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-039.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-040.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-041.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-042.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-043.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-044.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-045.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-046.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-047.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-048.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-049.txt,0
Q7,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-050.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-001.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-002.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-003.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-004.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-005.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-006.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-007.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-008.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-009.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-010.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-011.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-012.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-013.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-014.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-015.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-016.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-017.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-018.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-019.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-020.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-021.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-022.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-023.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-024.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-025.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-026.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-027.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-028.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-029.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-030.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-031.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-032.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-033.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-034.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-035.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-036.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-037.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-038.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-039.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-040.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-041.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-042.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-043.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-044.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-045.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-046.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-047.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-048.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-049.txt,0
Q8,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-050.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-001.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-002.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-003.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-004.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-005.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-006.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-007.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-008.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-009.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-010.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-011.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-012.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-013.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-014.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-015.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-016.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-017.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-018.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-019.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-020.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-021.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-022.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-023.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-024.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-025.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-026.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-027.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-028.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-029.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-030.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-031.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-032.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-033.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-034.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-035.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-036.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-037.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-038.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-039.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-040.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-041.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-042.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-043.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-044.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-045.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-046.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-047.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-048.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-049.txt,0
Q9,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-050.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-001.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-002.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-003.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-004.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-005.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-006.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-007.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-008.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-009.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-010.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-011.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-012.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-013.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-014.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-015.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-016.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-017.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-018.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-019.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-020.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-021.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-022.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-023.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-024.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-025.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-026.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-027.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-028.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-029.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-030.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-031.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-032.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-033.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-034.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-035.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-036.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-037.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-038.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-039.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-040.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-041.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-042.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-043.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-044.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-045.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-046.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-047.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-048.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-049.txt,0
Q10,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-050.txt,0
Q11,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-001.txt,0
Q12,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-035.txt,0
Q13,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-034.txt,0
Q14,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-015.txt,0
Q15,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-029.txt,0
Q16,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-008.txt,0
Q17,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-036.txt,0
Q18,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-019.txt,0
Q19,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-027.txt,0
Q20,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-022.txt,0
Q21,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-035.txt,0
Q22,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-016.txt,0
Q23,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-026.txt,0
Q24,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-048.txt,0
Q25,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-021.txt,0
Q26,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-010.txt,0
Q27,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-017.txt,0
Q28,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-009.txt,0
Q29,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-030.txt,0
Q30,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-037.txt,0
Q31,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-008.txt,0
Q32,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-029.txt,0
Q33,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-027.txt,0
Q34,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-022.txt,0
Q35,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-003.txt,0
Q36,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-028.txt,0
Q37,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-025.txt,0
Q38,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-020.txt,0
Q39,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-004.txt,0
Q40,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-044.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-006.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-007.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-008.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-010.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-013.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-015.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-019.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-021.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-022.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-024.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-027.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-028.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-029.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-030.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-032.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-033.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-038.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-040.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-042.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-043.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-045.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-046.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-048.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-049.txt,0
Q41,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-050.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-003.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-004.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-005.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-006.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-008.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-009.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-011.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-012.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-013.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-022.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-023.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-025.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-027.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-032.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-033.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-034.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-038.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-039.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-040.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-044.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-048.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-049.txt,0
Q42,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-050.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-001.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-002.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-003.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-004.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-005.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-006.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-007.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-009.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-010.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-011.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-012.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-013.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-014.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-016.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-017.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-018.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-019.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-020.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-021.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-022.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-023.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-024.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-026.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-027.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-028.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-029.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-030.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-033.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-034.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-035.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-036.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-037.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-038.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-039.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-040.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-041.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-042.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-043.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-044.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-045.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-046.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-047.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-048.txt,0
Q43,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-050.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-001.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-002.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-003.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-004.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-005.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-006.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-007.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-008.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-009.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-010.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-011.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-015.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-016.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-018.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-019.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-020.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-021.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-022.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-023.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-024.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-026.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-027.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-028.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-029.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-031.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-032.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-033.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-034.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-035.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-036.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-037.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-038.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-039.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-040.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-041.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-042.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-043.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-044.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-045.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-046.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-047.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-048.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-049.txt,0
Q44,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-050.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-001.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-002.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-003.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-009.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-010.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-012.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-013.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-014.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-015.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-016.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-017.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-018.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-019.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-020.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-021.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-022.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-024.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-025.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-027.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-029.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-030.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-031.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-033.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-034.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-035.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-036.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-037.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-038.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-039.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-040.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-041.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-044.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-045.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-046.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-047.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-048.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-049.txt,0
Q45,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-050.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-001.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-002.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-004.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-005.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-008.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-009.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-010.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-011.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-012.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-014.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-018.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-019.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-020.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-022.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-024.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-026.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-027.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-028.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-030.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-032.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-033.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-034.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-035.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-036.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-038.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-042.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-043.txt,0
Q46,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-047.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-002.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-008.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-009.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-010.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-011.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-012.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-014.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-016.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-017.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-018.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-019.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-021.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-022.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-024.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-025.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-026.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-027.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-031.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-034.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-035.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-036.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-038.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-039.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-043.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-046.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-047.txt,0
Q47,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-049.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-002.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-003.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-004.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-006.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-007.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-008.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-009.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-011.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-013.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-015.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-016.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-018.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-019.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-020.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-021.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-023.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-024.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-026.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-028.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-029.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-030.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-031.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-032.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-034.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-035.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-036.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-037.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-038.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-039.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-040.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-041.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-042.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-043.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-044.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-045.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-046.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-047.txt,0
Q48,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-048.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-002.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-004.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-006.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-007.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-010.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-011.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-012.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-015.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-017.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-018.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-020.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-022.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-024.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-025.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-026.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-027.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-028.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-029.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-031.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-032.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-033.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-034.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-036.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-037.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-038.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-040.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-041.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-043.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-044.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-045.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-048.txt,0
Q49,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-049.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-002.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-003.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-005.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-006.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-010.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-012.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-013.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-015.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-017.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-018.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-019.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-020.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-021.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-022.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-023.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-025.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-026.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-027.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-029.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-030.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-031.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-032.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-033.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-035.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-036.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-037.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-039.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-040.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-042.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-044.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-045.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-047.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-048.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-049.txt,0
Q50,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-050.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-001.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-003.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-004.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-006.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-007.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-009.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-013.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-015.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-016.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-017.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-018.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-019.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-020.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-022.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-023.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-025.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-026.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-027.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-029.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-032.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-033.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-035.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-036.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-037.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-039.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-040.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-041.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-045.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-048.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-049.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-001.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-003.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-005.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-006.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-009.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-011.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-012.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-019.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-020.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-021.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-024.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-025.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-027.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-028.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-029.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-030.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-032.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-037.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-038.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-040.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-042.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-043.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-044.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-045.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-046.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-048.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-050.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-002.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-004.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-005.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-007.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-008.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-012.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-013.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-014.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-015.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-016.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-017.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-019.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-024.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-025.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-027.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-030.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-031.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-032.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-034.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-035.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-039.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-040.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-043.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-049.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-050.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-001.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-002.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-005.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-006.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-007.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-009.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-011.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-013.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-016.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-017.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-018.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-019.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-021.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-023.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-026.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-027.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-030.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-033.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-034.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-037.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-041.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-042.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-043.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-002.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-003.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-004.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-010.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-011.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-014.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-015.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-017.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-018.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-019.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-020.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-022.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-026.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-027.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-029.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-033.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-034.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-038.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-041.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-044.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-045.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-047.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-048.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-049.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-050.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-003.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-005.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-007.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-009.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-012.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-014.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-015.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-018.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-021.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-022.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-023.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-024.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-026.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-028.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-029.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-030.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-032.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-034.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-037.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-038.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-041.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-043.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-044.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-045.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-049.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-001.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-002.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-004.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-005.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-006.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-007.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-008.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-009.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-010.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-011.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-013.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-017.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-019.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-020.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-021.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-025.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-026.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-028.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-030.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-031.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-033.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-038.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-044.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-045.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-046.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-047.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-049.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-050.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-002.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-003.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-004.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-005.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-007.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-009.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-010.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-012.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-019.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-020.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-022.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-028.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-029.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-032.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-034.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-035.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-036.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-037.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-038.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-041.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-043.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-044.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-046.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-047.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-048.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-001.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-002.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-010.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-011.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-012.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-014.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-015.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-016.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-018.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-019.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-021.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-024.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-026.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-027.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-028.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-029.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-030.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-031.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-033.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-036.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-040.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-041.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-044.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-045.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-046.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-048.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-049.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-001.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-002.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-009.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-010.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-011.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-012.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-013.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-014.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-017.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-018.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-021.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-022.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-027.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-028.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-031.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-032.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-035.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-036.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-037.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-042.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-043.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-045.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-046.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-048.txt,0
Q51,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-050.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-002.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-005.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-008.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-010.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-011.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-012.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-014.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-021.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-024.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-028.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-030.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-031.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-034.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-038.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-042.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-043.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-044.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-046.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-047.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-050.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-002.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-004.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-007.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-008.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-010.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-013.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-014.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-015.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-016.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-017.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-018.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-022.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-023.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-026.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-031.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-033.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-034.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-035.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-036.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-039.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-041.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-047.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-049.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-001.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-003.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-006.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-009.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-010.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-011.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-018.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-020.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-021.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-022.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-023.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-026.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-028.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-029.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-033.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-036.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-037.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-038.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-041.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-042.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-044.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-045.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-046.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-047.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-048.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-003.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-004.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-008.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-010.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-012.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-014.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-015.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-020.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-022.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-024.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-025.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-028.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-029.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-031.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-032.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-035.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-036.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-038.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-039.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-040.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-044.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-045.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-046.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-047.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-048.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-049.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-050.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-001.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-005.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-006.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-007.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-008.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-009.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-012.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-013.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-016.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-021.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-023.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-024.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-025.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-028.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-030.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-031.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-032.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-035.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-036.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-037.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-039.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-040.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-042.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-043.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-046.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-001.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-002.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-004.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-006.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-008.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-010.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-011.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-013.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-016.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-017.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-019.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-020.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-025.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-027.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-031.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-033.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-035.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-036.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-039.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-040.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-042.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-046.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-047.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-048.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-050.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-003.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-012.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-014.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-015.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-016.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-018.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-022.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-023.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-024.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-027.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-029.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-032.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-034.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-035.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-036.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-037.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-039.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-040.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-041.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-042.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-043.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-048.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-001.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-006.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-008.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-011.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-013.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-014.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-015.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-016.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-017.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-018.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-021.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-023.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-024.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-025.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-026.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-027.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-030.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-031.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-033.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-039.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-040.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-042.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-045.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-049.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-050.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-003.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-004.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-005.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-006.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-007.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-008.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-009.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-013.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-017.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-020.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-022.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-023.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-025.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-032.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-034.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-035.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-037.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-038.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-039.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-042.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-043.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-047.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-050.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-003.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-004.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-005.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-006.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-007.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-008.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-015.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-016.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-019.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-020.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-023.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-024.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-025.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-026.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-029.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-030.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-033.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-034.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-038.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-039.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-040.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-041.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-044.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-047.txt,0
Q52,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-049.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-003.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-005.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-006.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-008.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-009.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-013.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-014.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-015.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-018.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-021.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-022.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-023.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-026.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-027.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-030.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-032.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-033.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-034.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-038.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-039.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-041.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-043.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-044.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-046.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-048.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-049.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-050.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-004.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-005.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-007.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-010.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-012.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-014.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-015.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-016.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-017.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-019.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-020.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-021.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-024.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-025.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-028.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-030.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-031.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-035.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-036.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-037.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-038.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-039.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-040.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-041.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-046.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-048.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-049.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-050.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-003.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-004.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-005.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-006.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-007.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-009.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-010.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-012.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-015.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-017.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-019.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-020.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-021.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-024.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-029.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-030.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-032.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-033.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-039.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-040.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-044.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-045.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-049.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-001.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-002.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-004.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-005.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-006.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-010.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-011.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-012.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-015.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-016.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-017.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-018.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-020.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-024.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-028.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-032.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-033.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-035.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-038.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-042.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-043.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-046.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-002.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-006.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-007.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-011.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-015.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-016.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-017.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-020.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-021.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-024.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-026.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-027.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-028.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-029.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-031.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-032.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-033.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-035.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-037.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-038.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-039.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-040.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-041.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-042.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-043.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-044.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-047.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-001.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-003.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-004.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-007.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-009.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-011.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-013.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-014.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-016.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-017.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-020.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-022.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-025.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-027.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-030.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-034.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-037.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-038.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-042.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-043.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-044.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-047.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-049.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-001.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-002.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-003.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-007.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-008.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-010.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-012.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-014.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-015.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-016.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-017.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-019.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-020.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-024.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-025.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-026.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-029.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-030.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-033.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-034.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-035.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-042.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-043.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-044.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-046.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-047.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-049.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-002.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-005.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-007.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-008.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-009.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-010.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-014.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-015.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-016.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-018.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-020.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-021.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-022.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-024.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-025.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-026.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-027.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-028.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-029.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-030.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-034.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-035.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-038.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-040.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-041.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-045.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-004.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-005.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-007.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-008.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-012.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-013.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-016.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-017.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-018.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-019.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-022.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-023.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-025.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-026.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-028.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-033.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-034.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-035.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-036.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-037.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-039.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-040.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-041.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-042.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-046.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-048.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-049.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-001.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-003.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-004.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-005.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-008.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-010.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-013.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-014.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-015.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-016.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-017.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-018.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-019.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-022.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-023.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-024.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-026.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-028.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-032.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-035.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-037.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-041.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-042.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-044.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-048.txt,0
Q53,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-050.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-001.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-002.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-004.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-007.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-010.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-011.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-012.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-016.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-017.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-019.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-020.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-024.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-025.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-028.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-029.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-031.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-035.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-036.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-037.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-040.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-042.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-045.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-047.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-001.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-002.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-003.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-006.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-008.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-009.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-011.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-013.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-018.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-022.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-023.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-026.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-027.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-029.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-032.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-033.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-034.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-042.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-043.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-044.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-045.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-047.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-001.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-002.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-008.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-011.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-013.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-014.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-016.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-018.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-022.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-023.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-025.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-026.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-027.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-028.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-031.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-034.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-035.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-036.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-037.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-038.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-041.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-042.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-043.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-046.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-047.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-048.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-050.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-003.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-007.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-008.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-009.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-013.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-014.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-019.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-021.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-022.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-023.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-025.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-026.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-027.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-029.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-030.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-031.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-034.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-036.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-037.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-039.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-040.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-041.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-044.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-045.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-047.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-048.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-049.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-050.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-001.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-003.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-004.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-005.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-008.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-009.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-010.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-012.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-013.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-014.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-018.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-019.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-022.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-023.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-025.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-030.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-034.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-036.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-045.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-046.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-048.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-049.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-050.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-002.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-005.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-006.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-008.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-010.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-012.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-015.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-018.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-019.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-021.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-023.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-024.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-026.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-028.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-029.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-031.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-032.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-033.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-035.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-036.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-039.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-040.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-041.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-045.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-046.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-048.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-050.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-004.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-005.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-006.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-009.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-011.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-013.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-018.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-021.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-022.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-023.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-027.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-028.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-031.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-032.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-036.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-037.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-038.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-039.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-040.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-041.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-045.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-048.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-050.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-001.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-003.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-004.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-006.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-011.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-012.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-013.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-017.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-019.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-023.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-031.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-032.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-033.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-036.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-037.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-039.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-042.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-043.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-044.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-046.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-047.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-048.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-049.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-050.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-001.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-002.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-003.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-006.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-009.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-010.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-011.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-014.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-015.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-020.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-021.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-024.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-027.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-029.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-030.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-031.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-032.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-038.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-043.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-044.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-045.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-047.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-050.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-002.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-006.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-007.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-009.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-011.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-012.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-020.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-021.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-025.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-027.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-029.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-030.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-031.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-033.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-034.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-036.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-038.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-039.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-040.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-043.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-045.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-046.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-047.txt,0
Q54,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-049.txt,0
Q55,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-006.txt,0
Q55,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-008.txt,0
Q55,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-010.txt,0
Q55,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-021.txt,0
Q55,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-024.txt,0
Q55,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-029.txt,0
Q55,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-030.txt,0
Q55,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-032.txt,0
Q55,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-043.txt,0
Q55,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-050.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-002.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-003.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-004.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-005.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-006.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-007.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-008.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-011.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-012.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-013.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-014.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-016.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-017.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-018.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-021.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-023.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-024.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-025.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-027.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-030.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-032.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-033.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-034.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-037.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-038.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-039.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-040.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-043.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-044.txt,0
Q56,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-047.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-002.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-003.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-006.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-008.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-016.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-017.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-020.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-021.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-022.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-023.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-024.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-026.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-027.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-028.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-032.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-033.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-035.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-036.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-037.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-038.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-039.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-040.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-041.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-042.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-046.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-047.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-048.txt,0
Q57,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-049.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-002.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-004.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-005.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-009.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-012.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-013.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-014.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-017.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-019.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-020.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-021.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-023.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-024.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-025.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-026.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-027.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-028.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-030.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-031.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-032.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-035.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-037.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-040.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-041.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-042.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-045.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-049.txt,0
Q58,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-050.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-001.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-002.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-004.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-005.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-006.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-008.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-009.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-011.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-012.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-013.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-015.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-016.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-017.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-020.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-022.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-024.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-026.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-028.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-029.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-030.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-031.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-032.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-033.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-034.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-035.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-036.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-037.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-039.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-041.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-043.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-044.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-045.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-047.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-049.txt,0
Q59,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-050.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-001.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-003.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-004.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-006.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-008.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-010.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-012.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-013.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-014.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-015.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-017.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-018.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-021.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-023.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-024.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-028.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-030.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-032.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-035.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-036.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-037.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-040.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-043.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-044.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-045.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-046.txt,0
Q60,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-049.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-001.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-002.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-004.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-007.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-008.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-009.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-010.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-011.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-012.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-013.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-014.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-019.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-021.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-022.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-023.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-025.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-026.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-027.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-029.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-030.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-031.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-033.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-038.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-040.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-041.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-043.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-045.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-047.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-048.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-049.txt,0
Q61,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-050.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-001.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-002.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-004.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-005.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-006.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-007.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-009.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-011.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-012.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-013.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-014.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-018.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-019.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-020.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-021.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-022.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-023.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-024.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-025.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-026.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-027.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-030.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-031.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-033.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-035.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-037.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-038.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-040.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-041.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-043.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-044.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-045.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-047.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-048.txt,0
Q62,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-049.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-003.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-005.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-008.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-012.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-014.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-015.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-019.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-021.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-025.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-026.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-040.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-042.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-046.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-048.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-049.txt,0
Q63,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-050.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-001.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-004.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-008.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-009.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-019.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-023.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-025.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-030.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-032.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-033.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-034.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-035.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-039.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-040.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-044.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-045.txt,0
Q64,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-049.txt,0
Q65,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-034.txt,0
Q66,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-024.txt,0
Q67,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-041.txt,0
Q68,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-042.txt,0
Q69,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-001.txt,0
Q70,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-037.txt,0
Q71,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-007.txt,0
Q72,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-050.txt,0
Q73,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-049.txt,0
Q74,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-037.txt,0
Q75,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-008.txt,0
Q76,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-007.txt,0
Q77,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-009.txt,0
Q78,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-010.txt,0
Q79,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-001.txt,0
Q80,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-003.txt,0
Q81,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-042.txt,0
Q82,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-022.txt,0
Q83,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-041.txt,0
Q84,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-033.txt,0
Q85,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-012.txt,0
Q86,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-013.txt,0
Q87,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-041.txt,0
Q88,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-020.txt,0
Q89,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-012.txt,0
Q90,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-029.txt,0
Q91,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-047.txt,0
Q92,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-031.txt,0
Q93,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-016.txt,0
Q94,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-008.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-001.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-003.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-004.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-006.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-007.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-015.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-020.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-023.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-025.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-033.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-035.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-039.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-040.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-045.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-048.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-009.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-011.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-012.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-020.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-025.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-028.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-030.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-032.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-037.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-040.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-045.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-046.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-050.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-013.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-015.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-016.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-017.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-019.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-025.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-027.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-034.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-035.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-039.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-050.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-007.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-011.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-016.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-021.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-023.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-030.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-033.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-037.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-041.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-002.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-004.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-011.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-014.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-022.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-027.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-029.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-033.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-048.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-003.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-015.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-021.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-026.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-028.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-034.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-038.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-043.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-001.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-006.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-007.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-009.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-017.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-019.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-021.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-025.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-026.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-031.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-038.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-047.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-004.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-009.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-012.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-019.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-028.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-029.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-035.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-036.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-044.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-002.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-010.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-011.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-012.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-019.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-030.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-031.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-040.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-046.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-049.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-009.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-010.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-011.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-014.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-017.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-021.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-022.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-036.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-037.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-042.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-043.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-046.txt,0
Q95,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-048.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-009.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-013.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-016.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-017.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-018.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-019.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-026.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-027.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-029.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-032.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-036.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-037.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-041.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-001.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-003.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-006.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-019.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-027.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-038.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-043.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-044.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-048.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-002.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-004.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-007.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-008.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-012.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-030.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-031.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-040.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-043.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-001.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-002.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-005.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-009.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-017.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-019.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-027.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-034.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-042.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-010.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-015.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-018.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-020.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-026.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-034.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-038.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-041.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-044.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-049.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-050.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-014.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-018.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-023.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-024.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-030.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-041.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-044.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-045.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-049.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-002.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-004.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-005.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-010.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-011.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-013.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-030.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-044.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-045.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-049.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-002.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-003.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-005.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-007.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-010.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-022.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-034.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-037.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-041.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-043.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-001.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-015.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-016.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-018.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-021.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-024.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-026.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-029.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-033.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-036.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-041.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-045.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-001.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-002.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-013.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-018.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-028.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-031.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-032.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-045.txt,0
Q96,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-050.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-011.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-012.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-021.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-030.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-031.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-034.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-038.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-007.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-015.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-022.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-033.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-035.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-036.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-047.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-001.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-010.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-020.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-021.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-022.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-033.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-036.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-041.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-044.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-045.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-048.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-003.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-004.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-010.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-022.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-025.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-031.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-032.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-035.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-038.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-039.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-007.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-013.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-021.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-023.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-024.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-025.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-030.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-036.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-037.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-040.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-002.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-008.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-025.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-027.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-031.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-039.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-048.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-050.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-003.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-012.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-018.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-024.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-036.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-043.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-001.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-008.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-013.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-015.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-016.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-017.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-018.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-021.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-025.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-026.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-040.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-042.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-049.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-003.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-005.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-022.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-039.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-042.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-003.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-005.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-006.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-008.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-015.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-024.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-025.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-034.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-040.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-044.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-047.txt,0
Q97,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-049.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-002.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-005.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-008.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-010.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-014.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-024.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-028.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-042.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-044.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-046.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-047.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-004.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-008.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-010.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-013.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-017.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-018.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-023.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-026.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-031.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-034.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-039.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-049.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-003.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-006.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-009.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-018.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-023.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-026.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-028.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-038.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-042.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-046.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-047.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-008.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-014.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-015.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-020.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-024.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-028.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-029.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-040.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-044.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-046.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-048.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-005.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-006.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-008.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-009.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-012.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-031.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-032.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-039.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-042.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-006.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-010.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-011.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-016.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-020.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-033.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-042.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-046.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-014.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-022.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-023.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-029.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-032.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-034.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-035.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-037.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-041.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-048.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-006.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-024.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-027.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-033.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-039.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-045.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-050.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-004.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-006.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-009.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-025.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-032.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-034.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-037.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-047.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-050.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-004.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-007.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-016.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-020.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-023.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-026.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-029.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-030.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-033.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-038.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-039.txt,0
Q98,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-041.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-005.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-044.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-002.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-007.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-013.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-037.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-017.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-028.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-029.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-034.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-043.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-050.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-014.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-031.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-033.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-034.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-049.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-014.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-024.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-028.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-035.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-049.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-038.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-017.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-020.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-032.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-008.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-027.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-028.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-001.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-008.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-028.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-035.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-047.txt,0
Q99,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-048.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-030.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-035.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-039.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Mountain-045.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-011.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-022.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-028.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-River-045.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Lake-019.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-003.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Desert-035.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-014.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-033.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-036.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Volcano-040.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Glacier-021.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-001.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Canyon-031.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-004.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Island-019.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Plateau-011.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-010.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-011.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-034.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-042.txt,0
Q100,,1,s3://your-bucket/terrestrial_kb_v1/Terra-Forest-046.txt,0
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
    queries = queries[:100]  # evaluate first 100 questions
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
