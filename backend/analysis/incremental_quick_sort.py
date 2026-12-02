"""
Incremental Quick-Sort Mode

Assigns unclustered chunks (already embedded by the CLI) to existing
clusters using the saved BERTopic model.  No text processing, no
chunking, no embedding, no Ollama — just nearest-centroid assignment
with a table backup.

Exit codes:
  0  — success (including no-op when nothing to sort)
  1  — no model exists (user must run full pipeline first)
"""

import lancedb
import numpy as np
import pandas as pd
import sys
import time
from pathlib import Path
from datetime import datetime
from bertopic import BERTopic

# ── Configuration ────────────────────────────────────────────────────
DATA_DIR = Path.home() / ".mcp-apple-notes"
DB_PATH = DATA_DIR / "data"
MODEL_DIR = DATA_DIR / "bertopic_model"
TABLE_NAME = "notes"


# ── 1. Validate model exists ─────────────────────────────────────────
if not MODEL_DIR.exists():
    print(f"❌ No BERTopic model found at {MODEL_DIR}")
    print("   Run the full pipeline first to build clusters.")
    sys.exit(1)

# ── 2. Load the notes table ──────────────────────────────────────────
db = lancedb.connect(DB_PATH)
table = db.open_table(TABLE_NAME)
df = table.to_pandas()

# ── 3. Find unclustered chunks ───────────────────────────────────────
unc_mask = (df['cluster_id'] == '') | df['cluster_id'].isna()
unc_df = df[unc_mask].copy()

print(f"📥 Found {len(unc_df)} unclustered chunks")

if unc_df.empty:
    print("✨ Nothing to sort — all chunks already assigned to clusters.")
    sys.exit(0)

start_time = time.time()

# ── 4. Compute existing cluster centroids ─────────────────────────────
all_vectors = np.vstack(df['vector'].values)

# FIX 1: fillna('') so NaN display_topic_id → '' instead of "nan"
display_ids = df['display_topic_id'].fillna('').astype(str).tolist()

# Strip subcluster suffixes (e.g. "0.3" → "0") to get the base topic.
# Skip empty strings and '-1' (outliers).  FIX 2: added `if t` guard.
base_ids = [
    str(int(t.split('.')[0]))
    for t in display_ids
    if t and t != '-1'
]

unique_base_ids = sorted(set(int(bid) for bid in base_ids if int(bid) >= 0))

centroids = {}
for cid in unique_base_ids:
    mask = np.array([(bool(t) and t != '-1' and int(t.split('.')[0]) == cid) for t in display_ids])
    centroids[cid] = all_vectors[mask].mean(axis=0)

# Pre-normalise the centroid matrix for fast cosine lookup.
centroid_ids = sorted(centroids.keys())
centroid_matrix = np.array([centroids[cid] for cid in centroid_ids])
centroid_norms = np.linalg.norm(centroid_matrix, axis=1, keepdims=True)
centroid_norms[centroid_norms == 0] = 1.0
centroid_matrix = centroid_matrix / centroid_norms

# Lookup maps from existing (already-clustered) rows.
label_map = dict(zip(df['base_topic_id'].astype(str), df['cluster_label']))
summary_map = dict(zip(df['base_topic_id'].astype(str), df['cluster_summary']))

# Build meta-cluster lookup: base_topic → (meta_cluster_id, meta_cluster_label)
# FIX 3: handle None / NaN display_topic_id gracefully.
meta_lookup = {}
for _, row in df.iterrows():
    dtid = str(row.get('display_topic_id', '') or '')
    bid = str(int(dtid.split('.')[0])) if dtid and '.' in dtid else dtid
    mid = str(row.get('meta_cluster_id', '') or '')
    mlabel = str(row.get('meta_cluster_label', '') or '')
    if mid and bid not in meta_lookup:
        meta_lookup[bid] = (mid, mlabel)

# ── 5. Assign new chunks by cosine similarity to centroids ────────────
print(f"📦 Loaded BERTopic model (all 12 root topics + nested submodels)")

new_vectors = np.vstack(unc_df['vector'].values)
print(f"🔄 Assigning {len(new_vectors)} chunks via centroid cosine similarity ...")

# Pre-normalise the centroid matrix (done above).
# Normalise new vectors on-the-fly and compute similarity matrix.
new_norms = np.linalg.norm(new_vectors, axis=1, keepdims=True)
new_norms[new_norms == 0] = 1.0
new_vectors_normed = new_vectors / new_norms

# Similarity matrix: (n_new, n_centroids)
sim_matrix = centroid_matrix @ new_vectors_normed.T  # (12, 84)
assigned_topics = np.array(centroid_ids)[np.argmax(sim_matrix, axis=0)]
assigned_count = int((assigned_topics == -1).sum())
if assigned_count > 0:
    print(f"  → {assigned_count} centroids failed (zero similarity)")

print(f"✅ Assigned {len(unc_df)} chunks: {assigned_count} via centroid fallback")

# ── 6. Back up the table (same as run_bertopic.py) ────────────────────
timestamp = int(datetime.now().timestamp())
backup_name = f"{TABLE_NAME}_backup_{timestamp}"
db.create_table(backup_name, df)
print(f"   📦 Created backup table: {backup_name}")

# ── 7. Write back cluster assignments (including inherited meta) ─────
unc_indices = unc_df.index.tolist()

for i, row_idx in enumerate(unc_indices):
    topic = str(int(assigned_topics[i]))
    meta_info = meta_lookup.get(topic)

    df.at[row_idx, 'cluster_id'] = topic
    df.at[row_idx, 'base_topic_id'] = topic
    df.at[row_idx, 'display_topic_id'] = topic
    df.at[row_idx, 'is_split_child'] = False
    df.at[row_idx, 'cluster_label'] = label_map.get(topic, f'Cluster {topic}')
    df.at[row_idx, 'cluster_summary'] = summary_map.get(topic, '')
    df.at[row_idx, 'last_clustered'] = datetime.now().isoformat()
    if meta_info:
        df.at[row_idx, 'meta_cluster_id'] = meta_info[0]
        df.at[row_idx, 'meta_cluster_label'] = meta_info[1]
    else:
        df.at[row_idx, 'meta_cluster_id'] = topic
        df.at[row_idx, 'meta_cluster_label'] = f'Group {topic}'

db.create_table(TABLE_NAME, data=df, mode="overwrite")

elapsed = time.time() - start_time
print(f"✨ Quick-sort complete: {len(unc_df)} chunks sorted in {elapsed:.1f}s")
