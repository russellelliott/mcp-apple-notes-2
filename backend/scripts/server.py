import json
import math
import re
import sys
from pathlib import Path
from datetime import datetime, timedelta
from contextlib import asynccontextmanager

import lancedb
import numpy as np
import pandas as pd
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from typing import Any, Dict, List, Optional, Set


# ── REQUIRED PATH FIX: must happen before any `backend.*` import ──────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import umap
    UMAP_AVAILABLE = True
except Exception:
    umap = None
    UMAP_AVAILABLE = False

# Import search logic
from backend.scripts.main import NotesDatabase
from backend.analysis.search_notes import search_and_combine_results
from sklearn.metrics.pairwise import cosine_similarity

# ── PATH FIX ───────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# ────────────────────────────────────────────────────────────────────────────

# Configuration - use the correct data directory for notes
DATA_DIR = Path.home() / ".mcp-apple-notes"
DB_PATH = DATA_DIR / "data"
TABLE_NAME = "notes"
MODEL_NAME = "BAAI/bge-small-en-v1.5"

EMBEDDING_DIM = 15
SIMILARITY_THRESHOLD = 0.3
MAX_SIMILAR_RESULTS = 25


# ── Global State ────────────────────────────────────────────────────────────
class AppState:
    table = None
    model = None
    df_viz = pd.DataFrame()

state = AppState()


# ── Helpers ─────────────────────────────────────────────────────────────────
def get_embedding_model():
    if state.model is None:
        print(f"Loading embedding model: {MODEL_NAME}")
        state.model = SentenceTransformer(MODEL_NAME)
    return state.model


def get_query_embedding(query: str) -> List[float]:
    model = get_embedding_model()
    return model.encode(query).tolist()


def _compute_meta_centroids(df, topic_col="display_topic_id"):
    """Compute centroid (average embedding) for each cluster."""
    if "vector" not in df.columns or df.empty:
        return pd.DataFrame(columns=["cluster_id", "centroid", "meta_cluster_id", "chunk_count"])

    rows = []
    for cid, group in df.groupby(topic_col):
        vectors = np.stack(group["vector"].values)
        centroid = vectors.mean(axis=0)
        meta_id = str(group.iloc[0].get("meta_cluster_id", ""))
        rows.append({
            "cluster_id": str(cid),
            "centroid": centroid,
            "meta_cluster_id": meta_id,
            "chunk_count": len(group),
        })
    return pd.DataFrame(rows)


def load_and_process_data():
    """Loads data from LanceDB. 3D UMAP projections are no longer needed."""
    print("Loading data from LanceDB...")
    try:
        db = lancedb.connect(str(DB_PATH))
        state.table = db.open_table(TABLE_NAME)
        df = state.table.to_pandas()

        if df.empty:
            print("Database is empty.")
            state.df_viz = pd.DataFrame()
            return

        print(f"Loaded {len(df)} rows.")

        if 'vector' not in df.columns:
            print("'vector' column missing.")

        df['chunk_index'] = df['chunk_index'].fillna(0).astype(int)
        df['unique_key'] = df['title'].astype(str) + "_" + df['chunk_index'].astype(str)

        if 'total_chunks' not in df.columns:
            print("Computing total_chunks...")
            df['total_chunks'] = df.groupby('title')['chunk_index'].transform('count')
        else:
            df['total_chunks'] = df['total_chunks'].fillna(1).astype(int)

        if 'cluster_label' not in df.columns:
            df['cluster_label'] = 'Unclustered'
        else:
            df['cluster_label'] = df['cluster_label'].fillna('Unclustered')

        if 'cluster_id' not in df.columns:
            df['cluster_id'] = '-1'
        else:
            df['cluster_id'] = df['cluster_id'].astype(str).fillna('-1')

        if 'base_topic_id' not in df.columns:
            df['base_topic_id'] = df['cluster_id'].astype(str)
        else:
            df['base_topic_id'] = df['base_topic_id'].astype(str).fillna(df['cluster_id'])

        if 'display_topic_id' not in df.columns:
            df['display_topic_id'] = df['base_topic_id'].astype(str)
        else:
            df['display_topic_id'] = df['display_topic_id'].astype(str).fillna(df['base_topic_id'])

        if 'meta_cluster_id' not in df.columns:
            df['meta_cluster_id'] = '-1'
        else:
            df['meta_cluster_id'] = df['meta_cluster_id'].astype(str).fillna('-1')

        if 'meta_cluster_label' not in df.columns:
            df['meta_cluster_label'] = 'Uncategorized'
        else:
            df['meta_cluster_label'] = df['meta_cluster_label'].fillna('Uncategorized')

        for col in ['cluster_id', 'base_topic_id', 'display_topic_id', 'meta_cluster_id']:
            if col in df.columns:
                df[col] = df[col].astype(str).replace(['nan', 'None', '-1.0'], '-1')

        if 'meta_cluster_label' in df.columns:
            df['meta_cluster_label'] = df['meta_cluster_label'].replace(['nan', 'None'], 'Uncategorized')

        # Compute 5-dim UMAP
        print("Computing 5-dim UMAP embeddings...")
        if not UMAP_AVAILABLE:
            print("umap library not available — skipping UMAP projections.")
            df['umap_x'] = 0.0
            df['umap_y'] = 0.0
            df['umap_z'] = 0.0
        else:
            if 'vector' in df.columns:
                embeddings = np.stack(df['vector'].values)
                reducer = umap.UMAP(
                    n_components=5, n_neighbors=30, min_dist=0.0,
                    metric='cosine', n_jobs=-1,
                )
                projections = reducer.fit_transform(embeddings)
                df['umap_x'] = projections[:, 0]
                df['umap_y'] = projections[:, 1]
                df['umap_z'] = projections[:, 2]
            else:
                df['umap_x'] = 0.0
                df['umap_y'] = 0.0
                df['umap_z'] = 0.0

        state.df_viz = df
        print("Data processing complete.")

    except Exception as e:
        print(f"Error loading data: {e}")
        state.df_viz = pd.DataFrame()


# ── Lifespan ────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    get_embedding_model()
    load_and_process_data()
    yield

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic Models ────────────────────────────────────────────────────────
class NotePoint(BaseModel):
    unique_key: str
    title: str
    chunk_index: int
    total_chunks: Optional[int] = None
    cluster_id: Optional[str] = None
    base_topic_id: Optional[str] = None
    display_topic_id: Optional[str] = None
    cluster_label: str
    umap_x: float
    umap_y: float
    umap_z: float
    creation_date: Optional[Any] = None
    modification_date: Optional[Any] = None


class SearchResult(BaseModel):
    unique_key: str
    title: str
    creation_date: Optional[Any] = None
    modification_date: Optional[Any] = None
    chunk_index: int
    total_chunks: Optional[int] = None
    distance: float
    cluster_id: Optional[str] = None
    base_topic_id: Optional[str] = None
    display_topic_id: Optional[str] = None
    cluster_label: str
    preview: Optional[str] = None


class SearchStats(BaseModel):
    total_chunks: int
    unique_notes: int


class SearchResponse(BaseModel):
    results: List[SearchResult]
    match_ids: List[str]
    stats: SearchStats


class NoteContent(BaseModel):
    title: str
    creation_date: Optional[Any] = None
    chunk_index: int
    content: str
    total_chunks: int
    cluster_id: Optional[str] = None
    cluster_label: Optional[str] = None
    base_topic_id: Optional[str] = None
    display_topic_id: Optional[str] = None
    meta_cluster_id: Optional[str] = None
    meta_cluster_label: Optional[str] = None


class SidebarChunk(BaseModel):
    chunk_index: int
    cluster_id: str
    cluster_name: str
    in_cluster: bool
    text: Optional[str] = None


class SidebarNote(BaseModel):
    note_key: str
    title: str
    creation_date: Optional[str] = None
    modification_date: Optional[str] = None
    chunks: List[SidebarChunk]


class SidebarResponse(BaseModel):
    active_cluster_id: str
    notes: List[SidebarNote]


# ── Meta-Cluster & Similarity Models ───────────────────────────────────────
class MetaChildCluster(BaseModel):
    cluster_id: str
    label: str
    chunk_count: int
    color: Optional[str] = None
    centroid: Optional[List[float]] = None


class MetaClusterInfo(BaseModel):
    meta_cluster_id: str
    label: str
    child_clusters: List[MetaChildCluster]
    last_modified: Optional[str] = None


class MetaClusterDistanceSort(BaseModel):
    """Meta-cluster info with distance-based sort score."""
    meta_cluster_id: str
    label: str
    child_clusters: List[MetaChildCluster]
    avg_distance: float
    last_modified: Optional[str] = None


class SimilarClusterInfo(BaseModel):
    cluster_id: str
    label: str
    similarity: float
    chunk_count: int
    color: Optional[str] = None


class SimilarClustersResponse(BaseModel):
    target_cluster_id: str
    target_label: str
    similar_clusters: List[SimilarClusterInfo]


# ── Meta-Cluster Endpoints ─────────────────────────────────────────────────
@app.get("/meta_clusters", response_model=List[MetaClusterInfo])
async def get_meta_clusters():
    """Return the full hierarchy of meta-clusters with child clusters."""
    if state.df_viz.empty:
        return []

    df = state.df_viz
    if "meta_cluster_id" not in df.columns or "meta_cluster_label" not in df.columns:
        return []

    meta_centroids_df = _compute_meta_centroids(df)
    if meta_centroids_df.empty:
        return []

    centroid_lookup: Dict[str, Dict[str, Any]] = {}
    for _, row in meta_centroids_df.iterrows():
        cid = str(row["cluster_id"])
        centroid_lookup[cid] = {
            "centroid": row["centroid"],
            "meta_cluster_id": str(row["meta_cluster_id"]),
            "chunk_count": int(row["chunk_count"]),
        }

    # Compute stable color per cluster based on 5D UMAP position
    all_centroids_arr = np.vstack([v["centroid"] for v in centroid_lookup.values()]) if centroid_lookup else np.zeros((1, 5))
    global_centroid = all_centroids_arr.mean(axis=0) if len(all_centroids_arr) > 0 else np.zeros(5)

    def _cluster_color(cid: str) -> str:
        info = centroid_lookup.get(cid)
        if not info:
            return "#6b7280"
        cent = info["centroid"]
        dx = float(cent[0] - global_centroid[0])
        dy = float(cent[1] - global_centroid[1])
        if not math.isfinite(dx) or not math.isfinite(dy):
            return "#6b7280"
        if abs(dx) < 1e-12 and abs(dy) < 1e-12:
            return "hsl(210, 75%, 45%)"
        angle = math.degrees(math.atan2(dy, dx)) % 360.0
        return f"hsl({int(round(angle))}, 75%, 45%)"

    # Group by meta_cluster_id
    meta_groups: Dict[str, Dict[str, Any]] = {}
    for cid_str in df["display_topic_id"].astype(str).unique():
        child_df = df[df["display_topic_id"] == cid_str]
        if child_df.empty:
            continue
        mid = str(child_df.iloc[0].get("meta_cluster_id", "unknown"))
        mlabel = str(child_df.iloc[0].get("meta_cluster_label", f"Meta {mid}"))
        if mid not in meta_groups:
            meta_groups[mid] = {"id": mid, "label": mlabel, "children": []}
        color = _cluster_color(cid_str)
        centroid_list = None
        cl_info = centroid_lookup.get(cid_str)
        if cl_info:
            centroid_list = cl_info["centroid"].tolist()
        meta_groups[mid]["children"].append({
            "cluster_id": cid_str,
            "label": str(child_df.iloc[0].get("cluster_label", cid_str)),
            "chunk_count": len(child_df),
            "color": color,
            "centroid": centroid_list,
        })

    for mid in meta_groups:
        meta_groups[mid]["children"].sort(key=lambda c: -c["chunk_count"])

    # Compute last_modified per meta-cluster: max(modification_date) across all chunks in all clusters
    def _parse_mod_date(d) -> Optional[str]:
        """Return ISO date string or None."""
        if pd.isna(d) or d is None:
            return None
        s = str(d).strip()
        if not s or s in ('nan', 'None', ''):
            return None
        # Return just the YYYY-MM-DD part if there's a full timestamp
        return s[:10]

    def _meta_last_modified(mg: Dict[str, Any]) -> Optional[str]:
        """Find the most recent modification_date among all chunks in this meta-cluster."""
        best: Optional[str] = None
        for child in mg["children"]:
            cid = child["cluster_id"]
            # Find all rows in df for this cluster_id
            mask = df["display_topic_id"] == cid
            mod_dates = df.loc[mask, "modification_date"]
            for d in mod_dates:
                date_str = _parse_mod_date(d)
                if date_str:
                    if best is None or date_str > best:
                        best = date_str
        return best

    result = []
    for mg in meta_groups.values():
        last_mod = _meta_last_modified(mg)
        result.append(MetaClusterInfo(
            meta_cluster_id=mg["id"],
            label=mg["label"],
            child_clusters=[MetaChildCluster(**c) for c in mg["children"]],
            last_modified=last_mod,
         ))

    # Sort by last_modified DESC (nulls last)
    def _sort_key(m: MetaClusterInfo):
        if m.last_modified is None:
            return ""  # Nulls go to end when sorting descending
        return m.last_modified

    result.sort(key=_sort_key, reverse=True)
    return result


@app.get("/meta_clusters_filtered", response_model=List[MetaClusterInfo])
async def get_meta_clusters_filtered(
    date_from: Optional[str] = Query(None, description="YYYY-MM-DD inclusive start"),
    date_to: Optional[str] = Query(None, description="YYYY-MM-DD inclusive end"),
):
    """Return the meta-cluster hierarchy filtered to notes interacted with in the specified date range.

    If no dates are provided, returns all data (same as /meta_clusters).
    Uses interaction history + creation/modification dates to determine which notes
    were active in the given window.
    """
    if state.df_viz.empty:
        return []

    # If no date range specified, delegate to the full endpoint logic
    if not date_from and not date_to:
        # Use defaults: today only
        date_from = datetime.now().strftime("%Y-%m-%d")
        date_to = date_from

    # Get titles that were interacted with in this date window
    allowed_titles = _get_titles_in_date_range(date_from, date_to)

    # Keep the complete hierarchy visible. Counts below indicate how many
    # distinct notes in each cluster matched the date range.
    filtered_df = state.df_viz[state.df_viz["title"].isin(allowed_titles)].copy()

    # Compute colors and hierarchy from the full dataset so empty clusters
    # retain their normal identity and remain visible in the sidebar.
    hierarchy_df = state.df_viz
    meta_centroids_df = _compute_meta_centroids(hierarchy_df)
    if meta_centroids_df.empty:
        return []

    centroid_lookup: Dict[str, Dict[str, Any]] = {}
    for _, row in meta_centroids_df.iterrows():
        cid = str(row["cluster_id"])
        centroid_lookup[cid] = {
            "centroid": row["centroid"],
            "meta_cluster_id": str(row["meta_cluster_id"]),
            "chunk_count": int(row["chunk_count"]),
        }

    # Compute stable color per cluster based on 5D UMAP position
    all_centroids_arr = np.vstack([v["centroid"] for v in centroid_lookup.values()]) if centroid_lookup else np.zeros((1, 5))
    global_centroid = all_centroids_arr.mean(axis=0) if len(all_centroids_arr) > 0 else np.zeros(5)

    def _cluster_color(cid: str) -> str:
        info = centroid_lookup.get(cid)
        if not info:
            return "#6b7280"
        cent = info["centroid"]
        dx = float(cent[0] - global_centroid[0])
        dy = float(cent[1] - global_centroid[1])
        if not math.isfinite(dx) or not math.isfinite(dy):
            return "#6b7280"
        if abs(dx) < 1e-12 and abs(dy) < 1e-12:
            return "hsl(210, 75%, 45%)"
        angle = math.degrees(math.atan2(dy, dx)) % 360.0
        return f"hsl({int(round(angle))}, 75%, 45%)"

    # Group by meta_cluster_id
    meta_groups: Dict[str, Dict[str, Any]] = {}
    for cid_str in hierarchy_df["display_topic_id"].astype(str).unique():
        child_df = hierarchy_df[hierarchy_df["display_topic_id"] == cid_str]
        if child_df.empty:
            continue
        filtered_child_df = filtered_df[filtered_df["display_topic_id"] == cid_str]
        note_count = filtered_child_df[
            ["title", "creation_date", "modification_date"]
        ].drop_duplicates().shape[0]
        mid = str(child_df.iloc[0].get("meta_cluster_id", "unknown"))
        mlabel = str(child_df.iloc[0].get("meta_cluster_label", f"Meta {mid}"))
        if mid not in meta_groups:
            meta_groups[mid] = {"id": mid, "label": mlabel, "children": []}
        color = _cluster_color(cid_str)
        centroid_list = None
        cl_info = centroid_lookup.get(cid_str)
        if cl_info:
            centroid_list = cl_info["centroid"].tolist()
        meta_groups[mid]["children"].append({
            "cluster_id": cid_str,
            "label": str(child_df.iloc[0].get("cluster_label", cid_str)),
            "chunk_count": note_count,
            "color": color,
            "centroid": centroid_list,
        })

    for mid in meta_groups:
        meta_groups[mid]["children"].sort(key=lambda c: -c["chunk_count"])

    # Compute last_modified per meta-cluster (same as /meta_clusters)
    def _parse_mod_date(d) -> Optional[str]:
        if pd.isna(d) or d is None:
            return None
        s = str(d).strip()
        if not s or s in ('nan', 'None', ''):
            return None
        return s[:10]

    def _meta_last_modified(mg: Dict[str, Any]) -> Optional[str]:
        best: Optional[str] = None
        for child in mg["children"]:
            cid = child["cluster_id"]
            mask = hierarchy_df["display_topic_id"] == cid
            mod_dates = hierarchy_df.loc[mask, "modification_date"]
            for d in mod_dates:
                date_str = _parse_mod_date(d)
                if date_str:
                    if best is None or date_str > best:
                        best = date_str
        return best

    result = []
    for mg in meta_groups.values():
        last_mod = _meta_last_modified(mg)
        result.append(MetaClusterInfo(
            meta_cluster_id=mg["id"],
            label=mg["label"],
            child_clusters=[MetaChildCluster(**c) for c in mg["children"]],
            last_modified=last_mod,
          ))

    # Sort by last_modified DESC (nulls last)
    def _sort_key(m: MetaClusterInfo):
        if m.last_modified is None:
            return ""   # Nulls go to end when sorting descending
        return m.last_modified

    result.sort(key=_sort_key, reverse=True)
    return result


@app.get("/similar_clusters", response_model=SimilarClustersResponse)
async def get_similar_clusters(
    cluster_id: str = Query(..., description="Cluster ID to find similar clusters for"),
    limit: int = Query(MAX_SIMILAR_RESULTS, ge=1, le=100),
    min_similarity: float = Query(SIMILARITY_THRESHOLD, ge=0.0, le=1.0),
):
    """Return clusters ranked by cosine similarity to the target cluster centroid."""
    if state.df_viz.empty:
        raise HTTPException(status_code=503, detail="Data not loaded")

    df = state.df_viz
    centroid_data = _compute_meta_centroids(df)
    if centroid_data.empty:
        raise HTTPException(status_code=503, detail="No cluster centroids available")

    target_row = centroid_data[centroid_data["cluster_id"] == cluster_id]
    if target_row.empty:
        base_id = cluster_id.split(".")[0] if "." in cluster_id else cluster_id
        target_row = centroid_data[centroid_data["cluster_id"] == base_id]

    if target_row.empty:
        raise HTTPException(status_code=404, detail=f"Cluster {cluster_id} not found")

    target_centroid = target_row.iloc[0]["centroid"]
    target_meta_id = str(target_row.iloc[0]["meta_cluster_id"])
    child_df = df[df["display_topic_id"] == cluster_id]
    target_label = str(child_df.iloc[0].get("cluster_label", cluster_id)) if not child_df.empty else cluster_id

    target_norm = np.linalg.norm(target_centroid) or 1e-9
    target_normalized = target_centroid / target_norm

    candidates = centroid_data[
        (centroid_data["meta_cluster_id"] == target_meta_id) &
        (centroid_data["cluster_id"] != cluster_id)
    ]

    if candidates.empty:
        return SimilarClustersResponse(
            target_cluster_id=cluster_id,
            target_label=target_label,
            similar_clusters=[],
        )

    candidate_centroids = np.stack(candidates["centroid"].values)
    candidate_norms = np.linalg.norm(candidate_centroids, axis=1, keepdims=True)
    candidate_norms[candidate_norms == 0] = 1.0
    candidate_normalized = candidate_centroids / candidate_norms

    sims = candidate_normalized @ target_normalized
    sims_np = np.clip(sims, 0, 1)

    results = []
    for idx_idx, (_, crow) in enumerate(candidates.iterrows()):
        sim_val = float(sims_np[idx_idx])
        if sim_val >= min_similarity:
            cid_str = str(crow["cluster_id"])
            cchild_df = df[df["display_topic_id"] == cid_str]
            clabel = str(cchild_df.iloc[0].get("cluster_label", cid_str)) if not cchild_df.empty else cid_str
            results.append({
                "cluster_id": cid_str,
                "label": clabel,
                "similarity": round(sim_val, 4),
                "chunk_count": int(crow["chunk_count"]),
            })

    results.sort(key=lambda r: -r["similarity"])
    results = results[:limit]

    return SimilarClustersResponse(
        target_cluster_id=cluster_id,
        target_label=target_label,
        similar_clusters=[SimilarClusterInfo(**r) for r in results],
    )


# ── Cluster Colors Endpoint ────────────────────────────────────────────────
@app.get("/cluster_colors")
async def get_cluster_colors() -> Dict[str, str]:
    """Return the stable display color for every cluster."""
    if state.df_viz.empty or "display_topic_id" not in state.df_viz.columns:
        return {}

    colors: Dict[str, str] = {}
    for cluster_id, group in state.df_viz.groupby("display_topic_id"):
        cluster_id = str(cluster_id)
        if "vector" not in group.columns:
            colors[cluster_id] = "#6b7280"
            continue

        vectors = np.stack(group["vector"].values)
        centroid = vectors.mean(axis=0)
        dx = float(centroid[0])
        dy = float(centroid[1])
        if not math.isfinite(dx) or not math.isfinite(dy):
            colors[cluster_id] = "#6b7280"
            continue

        angle = math.degrees(math.atan2(dy, dx)) % 360.0
        colors[cluster_id] = f"hsl({int(round(angle))}, 75%, 45%)"

    return colors


@app.get("/note_content", response_model=NoteContent)
async def get_note_content(
    title: str = Query(...),
    chunk_index: int = Query(...),
    creation_date: str = Query(...),
):
    """Return the content and metadata for one note chunk."""
    try:
        mask = (
            (state.df_viz['title'].astype(str) == str(title))
            & (state.df_viz['chunk_index'].astype(int) == int(chunk_index))
        )
        if 'creation_date' not in state.df_viz.columns:
            raise HTTPException(status_code=500, detail="Creation date column is unavailable")
        mask = mask & (state.df_viz['creation_date'].astype(str) == str(creation_date))
        row = state.df_viz[mask]

        if row.empty:
            raise HTTPException(status_code=404, detail="Chunk not found")

        content = row.iloc[0].get('chunk_content', '')
        if pd.isna(content) or content == '':
            content = row.iloc[0].get('text', '')
            if pd.isna(content):
                content = ""

        total = row.iloc[0].get('total_chunks', 1)

        return NoteContent(
            title=title,
            creation_date=(str(row.iloc[0].get('creation_date')) if row.iloc[0].get('creation_date') is not None else None),
            chunk_index=chunk_index,
            content=str(content),
            total_chunks=int(total),
            cluster_id=(str(row.iloc[0].get('cluster_id')) if row.iloc[0].get('cluster_id') is not None else None),
            cluster_label=(str(row.iloc[0].get('cluster_label')) if row.iloc[0].get('cluster_label') is not None else None),
            base_topic_id=(str(row.iloc[0].get('base_topic_id')) if row.iloc[0].get('base_topic_id') is not None else None),
            display_topic_id=(str(row.iloc[0].get('display_topic_id')) if row.iloc[0].get('display_topic_id') is not None else None),
            meta_cluster_id=(str(row.iloc[0].get('meta_cluster_id')) if row.iloc[0].get('meta_cluster_id') is not None else None),
            meta_cluster_label=(str(row.iloc[0].get('meta_cluster_label')) if row.iloc[0].get('meta_cluster_label') is not None else None),
        )
    except Exception as e:
        print(f"Error fetching content: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/cluster_sidebar", response_model=SidebarResponse)
async def get_cluster_sidebar(active_cluster_id: str):
    """Return note cards for a cluster with full chunk rails and selective text payload."""
    if state.df_viz.empty:
        return SidebarResponse(active_cluster_id=active_cluster_id, notes=[])

    try:
        working_df = state.df_viz.copy()
        cluster_col = 'display_topic_id' if 'display_topic_id' in working_df.columns else 'cluster_id'
        if cluster_col not in working_df.columns:
            raise HTTPException(status_code=500, detail="Cluster column missing")

        working_df[cluster_col] = working_df[cluster_col].astype(str).fillna('-1')
        working_df['title'] = working_df['title'].astype(str)
        working_df['chunk_index'] = working_df['chunk_index'].fillna(0).astype(int)
        for col in ['creation_date', 'modification_date', 'cluster_label']:
            if col not in working_df.columns:
                working_df[col] = 'Unclustered' if col == 'cluster_label' else ''
            else:
                working_df[col] = working_df[col].astype(str).fillna('Unclustered' if col == 'cluster_label' else '')

        active_rows = working_df[working_df[cluster_col] == str(active_cluster_id)].copy()
        if active_rows.empty:
            return SidebarResponse(active_cluster_id=active_cluster_id, notes=[])

        note_identity_cols = ['title', 'creation_date', 'modification_date']
        note_keys_df = active_rows[note_identity_cols].drop_duplicates().copy()
        note_keys_df['note_key'] = (
            note_keys_df['title'] + '|||' + note_keys_df['creation_date'] + '|||' + note_keys_df['modification_date']
        )

        merged = working_df.merge(note_keys_df, on=note_identity_cols, how='inner')
        merged = merged.sort_values(['note_key', 'chunk_index'])

        notes: List[SidebarNote] = []
        for note_key, group in merged.groupby('note_key', sort=False):
            title = str(group.iloc[0]['title'])
            creation_date = str(group.iloc[0].get('creation_date', ''))
            modification_date = str(group.iloc[0].get('modification_date', ''))

            chunks: List[SidebarChunk] = []
            seen_chunk_indexes = set()
            for _, row in group.iterrows():
                chunk_index_val = int(row.get('chunk_index', 0))
                if chunk_index_val in seen_chunk_indexes:
                    continue
                seen_chunk_indexes.add(chunk_index_val)

                chunk_cluster_id = str(row.get(cluster_col, '-1'))
                in_cluster = chunk_cluster_id == str(active_cluster_id)

                chunk_text = None
                if in_cluster:
                    chunk_text = row.get('chunk_content', '')
                    if pd.isna(chunk_text) or chunk_text == '':
                        chunk_text = row.get('text', '')
                    if pd.isna(chunk_text):
                        chunk_text = ''
                    chunk_text = str(chunk_text)

                chunks.append(SidebarChunk(
                    chunk_index=chunk_index_val,
                    cluster_id=chunk_cluster_id,
                    cluster_name=str(row.get('cluster_label', 'Unclustered')),
                    in_cluster=in_cluster,
                    text=chunk_text,
                ))

            notes.append(SidebarNote(
                note_key=str(note_key),
                title=title,
                creation_date=creation_date,
                modification_date=modification_date,
                chunks=chunks,
            ))

        return SidebarResponse(active_cluster_id=active_cluster_id, notes=notes)
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error building cluster sidebar: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/points", response_model=List[NotePoint])
async def get_points():
    """Get all points for visualization."""
    if state.df_viz.empty:
        return []

    valid_df = state.df_viz.where(pd.notnull(state.df_viz), None)
    points_df = valid_df.copy()
    points_df['cluster_id'] = points_df['display_topic_id']

    records = points_df[[
        'unique_key', 'title', 'chunk_index', 'total_chunks', 'cluster_id',
        'base_topic_id', 'display_topic_id', 'cluster_label',
        'umap_x', 'umap_y', 'umap_z', 'creation_date', 'modification_date'
    ]].to_dict(orient='records')

    return records


@app.get("/search", response_model=SearchResponse)
async def search(
    q: Optional[str] = Query(None, min_length=1),
    limit: int = Query(1000, ge=1),
    max_distance: float = Query(0.8, ge=0.0, le=1.0),
    date_from: Optional[str] = Query(None, description="YYYY-MM-DD inclusive start"),
    date_to: Optional[str] = Query(None, description="YYYY-MM-DD inclusive end"),
    date_field: str = Query("both", description="'creation_date', 'modification_date', or 'both'"),
):
    """
    Modes:
       1. q only             -> semantic search, no date filter
       2. q + date range     -> semantic search, results filtered to date window
       3. date range only    -> return all notes created/modified/interacted in window
                               defaults: if neither date given, window = today only
    """
    if state.df_viz.empty:
        raise HTTPException(status_code=503, detail="Database not initialized")

    has_query = bool(q)
    has_dates = bool(date_from or date_to)

    # --- Mode 3: date-only defaults ---
    if not has_query:
        today = datetime.now().strftime("%Y-%m-%d")
        if not date_from and not date_to:
            date_from = today
            date_to = today
        elif date_from and not date_to:
            date_to = datetime.now().strftime("%Y-%m-%d")  # now
        elif date_to and not date_from:
            # default 1 week back from date_to
            dt_end = datetime.strptime(date_to, "%Y-%m-%d")
            date_from = (dt_end - timedelta(days=7)).strftime("%Y-%m-%d")

    # -- Build the allowed-title set from date range + interactions ---------
    allowed_titles: Optional[set] = None
    if date_from or date_to:
        df = state.df_viz.copy()
        dt_from = pd.Timestamp(date_from) if date_from else pd.Timestamp.min
        dt_to = pd.Timestamp(date_to + " 23:59:59") if date_to else pd.Timestamp.max

        # Notes created or modified in window
        note_mask = pd.Series([False] * len(df), index=df.index)
        for field in (["creation_date", "modification_date"] if date_field == "both"
                      else [date_field]):
            if field in df.columns:
                 # Remove strict format to handle Apple Notes date formats like "9/25/2026, 10:30:00 AM"
                parsed = pd.to_datetime(df[field], errors="coerce")
                note_mask |= (parsed >= dt_from) & (parsed <= dt_to)

        title_from_notes: set = set(df[note_mask]["title"].astype(str).unique())

        # Notes with interactions in window
        title_from_interactions: set = set()
        try:
            db_obj = NotesDatabase(db_path=DB_PATH)
            _, interactions_table = db_obj.get_interactions_db()
            if interactions_table is not None:
                int_df = interactions_table.to_pandas()
                if not int_df.empty and "interaction_log" in int_df.columns:
                    for _, row in int_df.iterrows():
                        title = str(row.get("title", "")).strip()
                        if not title:
                            continue
                        events = _parse_interaction_events(row.get("interaction_log", "[]"))
                        for ev in events:
                            ev_date = _event_date(ev.get("dt", ""))
                            if ev_date:
                                ev_ts = pd.Timestamp(ev_date)
                                if dt_from.normalize() <= ev_ts <= dt_to.normalize():
                                    title_from_interactions.add(title)
                                    break
        except Exception as e:
            print(f"Warning: could not load interactions for date filter: {e}")

        allowed_titles = title_from_notes | title_from_interactions

    # -- Mode 3: no query -> return all notes in date window ----------------
    if not has_query:
        if not allowed_titles:
            return SearchResponse(results=[], match_ids=[],
                                  stats=SearchStats(total_chunks=0, unique_notes=0))

        filtered = state.df_viz[state.df_viz["title"].astype(str).isin(allowed_titles)]
        formatted_results, match_ids = _build_search_results(filtered, state.df_viz)
        unique_notes = len({r.title for r in formatted_results})
        return SearchResponse(
            results=formatted_results, match_ids=match_ids,
            stats=SearchStats(total_chunks=len(formatted_results), unique_notes=unique_notes),
        )

    # -- Modes 1 & 2: vector search -------------------------------------------
    if state.table is None:
        raise HTTPException(status_code=503, detail="Database not initialized")

    print(f"Searching for: {q} (threshold: {max_distance})")

    embedding_fn = lambda query: get_query_embedding(query)

    try:
        results = search_and_combine_results(
            state.table, q, display_limit=limit,
            max_distance=max_distance, compute_query_embedding=embedding_fn,
        )
    except Exception as e:
        print(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    # Post-filter by date window (Mode 2)
    if allowed_titles is not None:
        results = [r for r in results if r.get("title", "") in allowed_titles]

    formatted_results, match_ids = _build_search_results_from_raw(results, state.df_viz)
    unique_notes = len({r.title for r in formatted_results})
    print(f"Found {len(formatted_results)} matching chunks across {unique_notes} notes.")
    return SearchResponse(
        results=formatted_results, match_ids=match_ids,
        stats=SearchStats(total_chunks=len(formatted_results), unique_notes=unique_notes),
    )


@app.get("/health")
async def health():
    return {"status": "ok", "loaded_rows": len(state.df_viz)}


@app.get("/debug_state")
async def debug_state():
    """Return internal debug info."""
    try:
        loaded = 0 if state.df_viz is None or state.df_viz.empty else len(state.df_viz)
        cols = [] if state.df_viz is None or state.df_viz.empty else list(state.df_viz.columns)
        sample = [] if state.df_viz is None or state.df_viz.empty else state.df_viz.head(5).to_dict(orient='records')
        return {
            'loaded_rows': loaded, 'columns': cols,
            'sample_count': len(sample), 'sample': sample,
            'table_present': state.table is not None,
            'db_path': str(DB_PATH), 'table_name': TABLE_NAME,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/reload_data")
async def reload_data():
    """Force reload data from LanceDB and recompute projections."""
    try:
        load_and_process_data()
        return {"reloaded": True, "loaded_rows": len(state.df_viz)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Interaction Tracking Endpoints ─────────────────────────────────────────
class InteractionRequest(BaseModel):
    title: str
    event_type: str


class InteractionResponse(BaseModel):
    success: bool
    message: str
    last_opened: Optional[str] = None


class InteractionLogResponse(BaseModel):
    title: str
    last_opened: Optional[str]
    interaction_log: List[Dict[str, str]]


@app.post("/interaction/log")
async def log_interaction(request: InteractionRequest):
    """Log an interaction event for a note (opened/modified)."""
    try:
        if request.event_type not in ["opened", "modified"]:
            raise HTTPException(status_code=400, detail="event_type must be 'opened' or 'modified'")

        db = NotesDatabase(db_path=DB_PATH)
        notes_table = db.get_or_create_table()

        chunks = notes_table.to_pandas()
        note_titles = chunks[chunks['title'] == request.title]['title'].tolist()

        if not note_titles:
            return InteractionResponse(
                success=False, message=f"Note '{request.title}' not found in database"
            )

        if request.event_type == "opened":
            db.log_note_opened(request.title)
        else:
            db.log_note_modified(request.title)

        last_opened = db.get_last_opened(request.title)

        return InteractionResponse(
            success=True,
            message=f"Successfully logged {request.event_type} event for '{request.title}'",
            last_opened=last_opened,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to log interaction: {str(e)}")


@app.get("/interaction/{title}")
async def get_interaction(title: str):
    """Get interaction data for a specific note."""
    try:
        db = NotesDatabase(db_path=DB_PATH)
        last_opened = db.get_last_opened(title)
        interaction_log = db.get_interaction_log(title)
        if interaction_log is None:
            interaction_log = []

        return InteractionLogResponse(
            title=title, last_opened=last_opened, interaction_log=interaction_log,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get interaction data: {str(e)}")


@app.get("/interactions/list")
async def list_interactions(limit: Optional[int] = None):
    """Get a list of all notes with their last_opened timestamps."""
    try:
        db = NotesDatabase(db_path=DB_PATH)
        interactions = db.list_all_interactions(limit=limit)
        return {"interactions": interactions, "count": len(interactions)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list interactions: {str(e)}")


# ── Date Range Filtering Endpoints ─────────────────────────────────────────
class InteractionsByDateResponse(BaseModel):
    titles: List[str]


def _get_titles_in_date_range(date_from: Optional[str], date_to: Optional[str]) -> set:
    """Get note titles that were interacted with in the specified date range."""
    db = NotesDatabase(db_path=DB_PATH)
    _, interactions_table = db.get_interactions_db()
    if interactions_table is None:
        return set()

    interactions_df = interactions_table.to_pandas()
    if interactions_df.empty or "interaction_log" not in interactions_df.columns:
        return set()

    # Set defaults if date range is partially specified
    dt_from = pd.Timestamp(date_from + " 00:00:00") if date_from else pd.Timestamp.min
    dt_to = pd.Timestamp((date_to + " 23:59:59") if date_to else "9999-12-31 23:59:59")

    titles_set: set = set()
    for _, row in interactions_df.iterrows():
        title = str(row.get("title", "")).strip()
        if not title:
            continue
        events = _parse_interaction_events(row.get("interaction_log", "[]"))
        for ev in events:
            ev_date = _event_date(ev.get("dt", ""))
            if ev_date:
                ev_ts = pd.Timestamp(ev_date + " 12:00:00")
                if dt_from <= ev_ts <= dt_to:
                    titles_set.add(title)
                    break

     # Also include notes that were created/modified in the date range
    df_viz = state.df_viz
    if not df_viz.empty:
        note_mask = pd.Series([False] * len(df_viz), index=df_viz.index)
        for field in ["creation_date", "modification_date"]:
            if field in df_viz.columns:
                # Remove strict format to handle Apple Notes date formats like "9/25/2026, 10:30:00 AM"
                parsed = pd.to_datetime(df_viz[field], errors="coerce")
                note_mask |= (parsed >= dt_from) & (parsed <= dt_to)
        titles_from_notes = set(df_viz[note_mask]["title"].astype(str).unique())
        titles_set = titles_set | titles_from_notes

    return titles_set


@app.get("/interactions_by_date", response_model=InteractionsByDateResponse)
async def get_interactions_by_date(
    date_from: Optional[str] = Query(None, description="YYYY-MM-DD"),
    date_to: Optional[str] = Query(None, description="YYYY-MM-DD"),
):
    """Get note titles that were interacted with in the specified date range."""
    titles = _get_titles_in_date_range(date_from, date_to)
    return InteractionsByDateResponse(titles=sorted(list(titles)))


class SearchDistanceInput(BaseModel):
    """Input for distance-based meta-cluster sorting."""
    cluster_distances: Dict[str, List[float]]
    # Maps cluster_id -> list of distances (one per search result chunk for that cluster)


@app.post("/meta_clusters_search_sort", response_model=List[MetaClusterDistanceSort])
async def get_meta_clusters_search_sort(
    input: SearchDistanceInput,
):
    """Return meta-clusters sorted by average cosine distance from search results.

    Lower avg_distance = more relevant to search query = appears first.
    Within same distance, sorts alphabetically by label.
    """
    if state.df_viz.empty:
        return []

    df = state.df_viz
    if "meta_cluster_id" not in df.columns or "meta_cluster_label" not in df.columns:
        return []

    # Build reverse lookup: cluster_id -> average distance
    avg_distance_map: Dict[str, float] = {}
    for cid, distances in input.cluster_distances.items():
        if distances:
            avg_distance_map[cid] = sum(distances) / len(distances)
        else:
            avg_distance_map[cid] = float('inf')

    meta_centroids_df = _compute_meta_centroids(df)
    if meta_centroids_df.empty:
        return []

    centroid_lookup: Dict[str, Dict[str, Any]] = {}
    for _, row in meta_centroids_df.iterrows():
        cid = str(row["cluster_id"])
        centroid_lookup[cid] = {
            "centroid": row["centroid"],
            "meta_cluster_id": str(row["meta_cluster_id"]),
            "chunk_count": int(row["chunk_count"]),
        }

    # Compute stable color per cluster based on 5D UMAP position
    all_centroids_arr = np.vstack([v["centroid"] for v in centroid_lookup.values()]) if centroid_lookup else np.zeros((1, 5))
    global_centroid = all_centroids_arr.mean(axis=0) if len(all_centroids_arr) > 0 else np.zeros(5)

    def _cluster_color(cid: str) -> str:
        info = centroid_lookup.get(cid)
        if not info:
            return "#6b7280"
        cent = info["centroid"]
        dx = float(cent[0] - global_centroid[0])
        dy = float(cent[1] - global_centroid[1])
        if not math.isfinite(dx) or not math.isfinite(dy):
            return "#6b7280"
        if abs(dx) < 1e-12 and abs(dy) < 1e-12:
            return "hsl(210, 75%, 45%)"
        angle = math.degrees(math.atan2(dy, dx)) % 360.0
        return f"hsl({int(round(angle))}, 75%, 45%)"

    # Group by meta_cluster_id
    meta_groups: Dict[str, Dict[str, Any]] = {}
    for cid_str in df["display_topic_id"].astype(str).unique():
        child_df = df[df["display_topic_id"] == cid_str]
        if child_df.empty:
            continue
        mid = str(child_df.iloc[0].get("meta_cluster_id", "unknown"))
        mlabel = str(child_df.iloc[0].get("meta_cluster_label", f"Meta {mid}"))
        if mid not in meta_groups:
            meta_groups[mid] = {
                "id": mid,
                "label": mlabel,
                "children": [],
                "child_cluster_ids": set(),
            }
        color = _cluster_color(cid_str)
        centroid_list = None
        cl_info = centroid_lookup.get(cid_str)
        if cl_info:
            centroid_list = cl_info["centroid"].tolist()
        meta_groups[mid]["children"].append({
            "cluster_id": cid_str,
            "label": str(child_df.iloc[0].get("cluster_label", cid_str)),
            "chunk_count": len(child_df),
            "color": color,
            "centroid": centroid_list,
        })
        meta_groups[mid]["child_cluster_ids"].add(cid_str)

    for mid in meta_groups:
        meta_groups[mid]["children"].sort(key=lambda c: -c["chunk_count"])

    def _parse_mod_date(d) -> Optional[str]:
        if pd.isna(d) or d is None:
            return None
        s = str(d).strip()
        if not s or s in ('nan', 'None', ''):
            return None
        return s[:10]

    def _meta_last_modified(mg: Dict[str, Any]) -> Optional[str]:
        best: Optional[str] = None
        for child in mg["children"]:
            cid = child["cluster_id"]
            mask = df["display_topic_id"] == cid
            mod_dates = df.loc[mask, "modification_date"]
            for d in mod_dates:
                date_str = _parse_mod_date(d)
                if date_str:
                    if best is None or date_str > best:
                        best = date_str
        return best

    # Compute avg distance per meta-cluster: average of all child cluster avg distances
    result = []
    for mg in meta_groups.values():
        child_ids = mg["child_cluster_ids"]
        distances_for_meta = [avg_distance_map.get(cid, float('inf')) for cid in child_ids]
        # Filter out inf values for averaging; if all are inf, use inf
        valid_distances = [d for d in distances_for_meta if math.isfinite(d)]
        if valid_distances:
            avg_dist = sum(valid_distances) / len(valid_distances)
        else:
            avg_dist = float('inf')

        last_mod = _meta_last_modified(mg)
        result.append(MetaClusterDistanceSort(
            meta_cluster_id=mg["id"],
            label=mg["label"],
            child_clusters=[MetaChildCluster(**c) for c in mg["children"]],
            avg_distance=round(avg_dist, 6),
            last_modified=last_mod,
        ))

    # Sort by avg_distance ascending (lowest = most relevant first), then alphabetically
    result.sort(key=lambda m: (m.avg_distance, m.label))
    return result


@app.get("/meta_clusters_search_sort_simple")
async def get_meta_clusters_search_sort_simple(
    cluster_ids: str = Query(..., description="Comma-separated cluster_ids that appear in search results"),
):
    """Return meta-clusters containing the given cluster_ids, sorted alphabetically.

    This is a simpler alternative used when we just want to filter which meta-clusters show
    without distance-based sorting (distance info computed on frontend).
    """
    if state.df_viz.empty:
        return []

    df = state.df_viz
    if "meta_cluster_id" not in df.columns or "meta_cluster_label" not in df.columns:
        return []

    allowed_clusters = set(cid.strip() for cid in cluster_ids.split(",") if cid.strip())
    if not allowed_clusters:
        return []

    # Filter to only rows whose display_topic_id is in the allowed set
    working_df = df[df["display_topic_id"].isin(allowed_clusters)].copy()
    if working_df.empty:
        return []

    meta_centroids_df = _compute_meta_centroids(working_df)
    if meta_centroids_df.empty:
        return []

    centroid_lookup: Dict[str, Dict[str, Any]] = {}
    for _, row in meta_centroids_df.iterrows():
        cid = str(row["cluster_id"])
        centroid_lookup[cid] = {
            "centroid": row["centroid"],
            "meta_cluster_id": str(row["meta_cluster_id"]),
            "chunk_count": int(row["chunk_count"]),
        }

    all_centroids_arr = np.vstack([v["centroid"] for v in centroid_lookup.values()]) if centroid_lookup else np.zeros((1, 5))
    global_centroid = all_centroids_arr.mean(axis=0) if len(all_centroids_arr) > 0 else np.zeros(5)

    def _cluster_color(cid: str) -> str:
        info = centroid_lookup.get(cid)
        if not info:
            return "#6b7280"
        cent = info["centroid"]
        dx = float(cent[0] - global_centroid[0])
        dy = float(cent[1] - global_centroid[1])
        if not math.isfinite(dx) or not math.isfinite(dy):
            return "#6b7280"
        if abs(dx) < 1e-12 and abs(dy) < 1e-12:
            return "hsl(210, 75%, 45%)"
        angle = math.degrees(math.atan2(dy, dx)) % 360.0
        return f"hsl({int(round(angle))}, 75%, 45%)"

    # Group by meta_cluster_id
    meta_groups: Dict[str, Dict[str, Any]] = {}
    for cid_str in working_df["display_topic_id"].astype(str).unique():
        child_df = working_df[working_df["display_topic_id"] == cid_str]
        if child_df.empty:
            continue
        mid = str(child_df.iloc[0].get("meta_cluster_id", "unknown"))
        mlabel = str(child_df.iloc[0].get("meta_cluster_label", f"Meta {mid}"))
        if mid not in meta_groups:
            meta_groups[mid] = {
                "id": mid,
                "label": mlabel,
                "children": [],
            }
        color = _cluster_color(cid_str)
        centroid_list = None
        cl_info = centroid_lookup.get(cid_str)
        if cl_info:
            centroid_list = cl_info["centroid"].tolist()
        meta_groups[mid]["children"].append({
            "cluster_id": cid_str,
            "label": str(child_df.iloc[0].get("cluster_label", cid_str)),
            "chunk_count": len(child_df),
            "color": color,
            "centroid": centroid_list,
        })

    for mid in meta_groups:
        meta_groups[mid]["children"].sort(key=lambda c: -c["chunk_count"])

    def _parse_mod_date(d) -> Optional[str]:
        if pd.isna(d) or d is None:
            return None
        s = str(d).strip()
        if not s or s in ('nan', 'None', ''):
            return None
        return s[:10]

    def _meta_last_modified(mg: Dict[str, Any]) -> Optional[str]:
        best: Optional[str] = None
        for child in mg["children"]:
            cid = child["cluster_id"]
            mask = working_df["display_topic_id"] == cid
            mod_dates = working_df.loc[mask, "modification_date"]
            for d in mod_dates:
                date_str = _parse_mod_date(d)
                if date_str:
                    if best is None or date_str > best:
                        best = date_str
        return best

    # Sort alphabetically by label
    result = []
    for mg in sorted(meta_groups.values(), key=lambda m: m["label"]):
        last_mod = _meta_last_modified(mg)
        result.append(MetaClusterInfo(
            meta_cluster_id=mg["id"],
            label=mg["label"],
            child_clusters=[MetaChildCluster(**c) for c in mg["children"]],
            last_modified=last_mod,
        ))

    return result


@app.get("/cluster_sidebar_filtered")
async def get_cluster_sidebar_filtered(
    active_cluster_id: str = Query(...),
    date_from: Optional[str] = Query(None, description="YYYY-MM-DD"),
    date_to: Optional[str] = Query(None, description="YYYY-MM-DD"),
):
    """Return note cards for a cluster, filtered by date range."""
    if state.df_viz.empty:
        return {"active_cluster_id": active_cluster_id, "notes": []}

    # Get allowed titles from date range
    allowed_titles = _get_titles_in_date_range(date_from, date_to)

    # If no dates specified, use normal sidebar logic
    if not date_from and not date_to:
        sidebar_resp = await get_cluster_sidebar(active_cluster_id)
        return {"active_cluster_id": sidebar_resp.active_cluster_id, "notes": sidebar_resp.notes}

    # Filter to allowed titles only
    working_df = state.df_viz[
        (state.df_viz["title"].isin(allowed_titles)) &
        (state.df_viz["display_topic_id"] == active_cluster_id)
    ].copy()

    if working_df.empty:
        return {"active_cluster_id": active_cluster_id, "notes": []}

    # Build notes structure manually
    working_df['title'] = working_df['title'].astype(str)
    for col in ['creation_date', 'modification_date', 'cluster_label', 'display_topic_id']:
        if col not in working_df.columns:
            working_df[col] = '-1' if col in ['creation_date', 'modification_date'] else 'Unclustered'
        else:
            working_df[col] = working_df[col].astype(str)

    note_identity_cols = ['title', 'creation_date', 'modification_date']
    note_keys_df = working_df[note_identity_cols].drop_duplicates().copy()
    note_keys_df['note_key'] = (
        note_keys_df['title'] + '|||' + note_keys_df['creation_date'] + '|||' + note_keys_df['modification_date']
    )

    merged = working_df.merge(note_keys_df, on=note_identity_cols, how='inner')
    merged = merged.sort_values(['note_key', 'chunk_index'])

    notes_list = []
    for note_key, group in merged.groupby('note_key', sort=False):
        title = str(group.iloc[0].get('title', ''))
        creation_date = str(group.iloc[0].get('creation_date', ''))
        modification_date = str(group.iloc[0].get('modification_date', ''))

        chunks = []
        seen_chunk_indexes = set()
        for _, row in group.iterrows():
            chunk_index_val = int(row.get('chunk_index', 0))
            if chunk_index_val in seen_chunk_indexes:
                continue
            seen_chunk_indexes.add(chunk_index_val)

            chunk_cluster_id = str(row.get('display_topic_id', '-1'))
            in_cluster = chunk_cluster_id == active_cluster_id

            chunk_text = row.get('chunk_content', '')
            if pd.isna(chunk_text) or chunk_text == '':
                chunk_text = row.get('text', '')
            if pd.isna(chunk_text):
                chunk_text = ''

            chunks.append({
                "chunk_index": chunk_index_val,
                "cluster_id": chunk_cluster_id,
                "cluster_name": str(row.get('cluster_label', 'Unclustered')),
                "in_cluster": in_cluster,
                "text": str(chunk_text),
            })

        notes_list.append({
            "note_key": str(note_key),
            "title": title,
            "creation_date": creation_date,
            "modification_date": modification_date,
            "chunks": chunks,
        })

    return {"active_cluster_id": active_cluster_id, "notes": notes_list}


@app.get("/all_notes_first_chunk")
async def get_all_notes_first_chunk(
    date_from: Optional[str] = Query(None, description="YYYY-MM-DD"),
    date_to: Optional[str] = Query(None, description="YYYY-MM-DD"),
):
    """Return ALL notes (first chunk of each) across ALL clusters."""
    if state.df_viz.empty:
        return {"notes": []}

    working_df = state.df_viz.copy()


    # Early return if no data
    if working_df.empty:
        return {"notes": []}
    # Apply date filtering if specified
    if date_from or date_to:
        dt_from = pd.Timestamp(date_from) if date_from else pd.Timestamp.min
        dt_to = pd.Timestamp(date_to + " 23:59:59") if date_to else pd.Timestamp.max

        # 1. Notes created/modified in window (existing behaviour)
        note_mask = pd.Series([False] * len(working_df), index=working_df.index)
        for field in ["creation_date", "modification_date"]:
            if field in working_df.columns:
                parsed = pd.to_datetime(working_df[field], errors="coerce")
                note_mask |= (parsed >= dt_from) & (parsed <= dt_to)
        working_df = working_df[note_mask].copy()

        # 2. Also include notes whose titles appear in notes_interactions with
        #    an interaction event falling within the same date range.
        titles_from_interactions: set = set()
        try:
            db_obj = NotesDatabase(db_path=DB_PATH)
            _, interactions_table = db_obj.get_interactions_db()
            if interactions_table is not None:
                int_df = interactions_table.to_pandas()
                if not int_df.empty and "interaction_log" in int_df.columns:
                    for _, int_row in int_df.iterrows():
                        int_title = str(int_row.get("title", "")).strip()
                        if not int_title:
                            continue
                        events = _parse_interaction_events(int_row.get("interaction_log", "[]"))
                        for ev in events:
                            ev_date = _event_date(ev.get("dt", ""))
                            if ev_date:
                                ev_ts = pd.Timestamp(ev_date + " 12:00:00")
                                if dt_from <= ev_ts <= dt_to:
                                    titles_from_interactions.add(int_title)
                                    break
        except Exception as e:
            print(f"Warning: could not load interactions for all_notes_first_chunk: {e}")

        # Add ALL notes (from full dataframe) whose titles appear in the interactions table
        # within the date range.  This catches notes whose creation/modification dates are
        # outside the window but that the user interacted with during that period.
        if titles_from_interactions:
            interaction_note_rows = state.df_viz[state.df_viz["title"].astype(str).isin(titles_from_interactions)]
            if not interaction_note_rows.empty:
                working_df = pd.concat([working_df, interaction_note_rows], ignore_index=True)


    if working_df.empty:
        return {"notes": []}


    working_df['title'] = working_df['title'].astype(str)
    for col in ['creation_date', 'modification_date', 'cluster_label', 'display_topic_id']:
        if col not in working_df.columns:
            working_df[col] = '-1' if col in ['creation_date', 'modification_date'] else 'Unclustered'
        else:
            working_df[col] = working_df[col].astype(str)

    # Build note keys
    note_identity_cols = ['title', 'creation_date', 'modification_date']
    note_keys_df = working_df[note_identity_cols].drop_duplicates().copy()
    note_keys_df['note_key'] = (
        note_keys_df['title'] + '|||' + note_keys_df['creation_date'] + '|||' + note_keys_df['modification_date']
    )

    merged = working_df.merge(note_keys_df, on=note_identity_cols, how='inner')
    merged = merged.sort_values(['note_key', 'chunk_index'])

    notes_list = []
    for note_key, group in merged.groupby('note_key', sort=False):
        title = str(group.iloc[0].get('title', ''))
        creation_date = str(group.iloc[0].get('creation_date', ''))
        modification_date = str(group.iloc[0].get('modification_date', ''))

        # Only take the FIRST chunk (index 0)
        chunk_index_val = int(group.iloc[0].get('chunk_index', 0))
        chunk_cluster_id = str(group.iloc[0].get('display_topic_id', '-1'))

        chunk_text = group.iloc[0].get('chunk_content', '')
        if pd.isna(chunk_text) or chunk_text == '':
            chunk_text = group.iloc[0].get('text', '')
        if pd.isna(chunk_text):
            chunk_text = ''

        chunks = [{
            "chunk_index": chunk_index_val,
            "cluster_id": chunk_cluster_id,
            "cluster_name": str(group.iloc[0].get('cluster_label', 'Unclustered')),
            "in_cluster": chunk_cluster_id == chunk_cluster_id,  # always true for single-chunk
            "text": str(chunk_text),
        }]

        notes_list.append({
            "note_key": str(note_key),
            "title": title,
            "creation_date": creation_date,
            "modification_date": modification_date,
            "chunks": chunks,
        })

    return {"notes": notes_list}


class FilteredNotesAllResponse(BaseModel):
    notes_by_cluster: Dict[str, List[Dict[str, Any]]]


@app.get("/filtered_notes_all", response_model=FilteredNotesAllResponse)
async def get_filtered_notes_all(
    date_from: Optional[str] = Query(None, description="YYYY-MM-DD"),
    date_to: Optional[str] = Query(None, description="YYYY-MM-DD"),
):
    """Return ALL notes (with full chunk content) for ALL clusters within the specified date range in one call."""
    if state.df_viz.empty:
        return {"notes_by_cluster": {}}

     # Get allowed titles from date range
    allowed_titles = _get_titles_in_date_range(date_from, date_to)

    if not allowed_titles:
        return {"notes_by_cluster": {}}

     # Filter to allowed titles only — preserve all clustering columns
    working_df = state.df_viz[state.df_viz["title"].isin(allowed_titles)].copy()

    if working_df.empty:
        return {"notes_by_cluster": {}}

    # Normalize columns
    working_df['title'] = working_df['title'].astype(str)
    for col in ['creation_date', 'modification_date', 'cluster_label', 'display_topic_id']:
        if col not in working_df.columns:
            working_df[col] = '-1' if col in ['creation_date', 'modification_date'] else 'Unclustered'
        else:
            working_df[col] = working_df[col].astype(str)

    # Build note keys from ALL working_df rows (not just current cluster)
    # This ensures each note includes ALL its chunks, so dots/dashes and gap labels render correctly
    note_identity_cols = ['title', 'creation_date', 'modification_date']
    note_keys_df = working_df[note_identity_cols].drop_duplicates().copy()
    note_keys_df['note_key'] = (
        note_keys_df['title'] + '|||' + note_keys_df['creation_date'] + '|||' + note_keys_df['modification_date']
    )

    # Group ALL rows by note_key to get every chunk for each note
    all_merged = working_df.merge(note_keys_df, on=note_identity_cols, how='inner')
    all_merged = all_merged.sort_values(['note_key', 'chunk_index'])

    # Build a map of note_key -> list of chunks (across ALL clusters)
    note_chunks_map: Dict[str, List[Dict[str, Any]]] = {}
    note_meta_map: Dict[str, Dict[str, Any]] = {}

    for note_key, group in all_merged.groupby('note_key', sort=False):
        title_val = str(group.iloc[0].get('title', ''))
        creation_date_val = str(group.iloc[0].get('creation_date', ''))
        modification_date_val = str(group.iloc[0].get('modification_date', ''))

        chunks_list: List[Dict[str, Any]] = []
        seen_chunk_indexes: set = set()
        for _, row in group.iterrows():
            chunk_index_val = int(row.get('chunk_index', 0))
            if chunk_index_val in seen_chunk_indexes:
                continue
            seen_chunk_indexes.add(chunk_index_val)

            chunk_cluster_id = str(row.get('display_topic_id', '-1'))

            chunk_text = row.get('chunk_content', '')
            if pd.isna(chunk_text) or chunk_text == '':
                chunk_text = row.get('text', '')
            if pd.isna(chunk_text):
                chunk_text = ''

            meta_cid = str(row.get('meta_cluster_id', ''))
            meta_clabel = str(row.get('meta_cluster_label', ''))
            if not meta_cid or meta_cid in ('nan', 'None', '', '-1'):
                meta_cid = None
            if not meta_clabel or meta_clabel in ('nan', 'None', '', 'Uncategorized'):
                meta_clabel = None

            chunks_list.append({
                "note_key": str(note_key),
                "chunk_index": chunk_index_val,
                "cluster_id": chunk_cluster_id,
                "cluster_name": str(row.get('cluster_label', 'Unclustered')),
                "in_cluster": False,  # Will be set by caller based on selectedClusters
                "text": str(chunk_text),
                "meta_cluster_id": meta_cid,
                "meta_cluster_label": meta_clabel,
            })

        note_chunks_map[note_key] = chunks_list
        note_meta_map[note_key] = {
            "note_key": str(note_key),
            "title": title_val,
            "creation_date": creation_date_val,
            "modification_date": modification_date_val,
            "meta_cluster_id": next(
                (c.get("meta_cluster_id") for c in chunks_list if c.get("meta_cluster_id")),
                None,
            ),
            "meta_cluster_label": next(
                (c.get("meta_cluster_label") for c in chunks_list if c.get("meta_cluster_label")),
                None,
            ),
        }

    # Now organize notes by cluster: for each cluster, find notes that have chunks belonging to it
    # and mark those chunks as in_cluster=True
    notes_by_cluster: Dict[str, List[Dict[str, Any]]] = {}
    for cluster_id_val in working_df['display_topic_id'].unique():
        notes_list: List[Dict[str, Any]] = []

        # Get all unique note_keys that have at least one chunk in this cluster
        cluster_note_keys = set()
        cluster_chunks_for_marking: Dict[str, Set[int]] = {}  # note_key -> set of chunk_indexes in this cluster

        for _, row in working_df[working_df['display_topic_id'] == cluster_id_val].iterrows():
            note_match = note_keys_df[
                (note_keys_df['title'] == row['title'])
                & (note_keys_df['creation_date'] == row['creation_date'])
                & (note_keys_df['modification_date'] == row['modification_date'])
            ]
            if len(note_match) > 0:
                nk = str(note_match.iloc[0]['note_key'])
                if nk and nk in note_chunks_map:
                    chunk_idx = int(row.get('chunk_index', 0))
                    cluster_note_keys.add(nk)
                    if nk not in cluster_chunks_for_marking:
                        cluster_chunks_for_marking[nk] = set()
                    cluster_chunks_for_marking[nk].add(chunk_idx)

        for note_key in cluster_note_keys:
            note_meta = note_meta_map.get(note_key)
            all_chunks = note_chunks_map.get(note_key, [])
            if not note_meta or not all_chunks:
                continue

            # Mark chunks that belong to this cluster as in_cluster=True
            marked_chunks = []
            for chunk in all_chunks:
                if chunk["chunk_index"] in cluster_chunks_for_marking.get(note_key, set()):
                    marked_chunks.append({**chunk, "in_cluster": True})
                else:
                    marked_chunks.append(chunk)

            notes_list.append({
                **note_meta,
                "chunks": marked_chunks,
            })

        if notes_list:
            notes_by_cluster[cluster_id_val] = notes_list

    return {"notes_by_cluster": notes_by_cluster}


# ── Daily History Endpoints ────────────────────────────────────────────────
class DayResponse(BaseModel):
    date: str
    titles: List[str]
    notes: List[Dict[str, Any]]


def _parse_interaction_events(raw_log: Any) -> List[Dict[str, Any]]:
    if raw_log is None:
        return []
    try:
        events = json.loads(raw_log) if isinstance(raw_log, str) else raw_log
    except Exception:
        return []
    if isinstance(events, dict):
        events = [events]
    return events if isinstance(events, list) else []


def _event_date(dt_str: Any) -> Optional[str]:
    if not dt_str:
        return None
    dt_value = str(dt_str)
    if len(dt_value) < 10:
        return None
    date_only = dt_value[:10]
    if re.match(r'^\d{4}-\d{2}-\d{2}$', date_only):
        return date_only
    return None


def _get_latest_interaction_date(title: str, interactions_df: pd.DataFrame) -> Optional[str]:
    """Get the latest interaction date for a specific note title.
    
    Returns the ISO date string (YYYY-MM-DD) of the latest interaction event,
    or None if no interactions found.
    """
    if interactions_df is None or interactions_df.empty:
        return None
    
    # Find the row for this title
    mask = interactions_df["title"].astype(str).str.strip() == title
    title_rows = interactions_df[mask]
    
    if title_rows.empty:
        return None
    
    for _, row in title_rows.iterrows():
        log_data = row.get("interaction_log", "[]")
        events = _parse_interaction_events(log_data)
        
        latest_dt = None
        for ev in events:
            dt_str = ev.get("dt", "")
            date_only = _event_date(dt_str)
            if date_only:
                if latest_dt is None or date_only > latest_dt:
                    latest_dt = date_only
        
        if latest_dt:
            return latest_dt
    
    return None


def _get_effective_modification_date(
    stored_mod_date: Optional[str], 
    title: str,
    interactions_df: Optional[pd.DataFrame] = None
) -> Optional[str]:
    """Get the effective modification date for display purposes.
    
    If the interaction log has a more recent date than the stored modification_date,
    return the interaction date instead. This ensures that notes interacted with
    recently (even if not modified) show the correct "last active" date.
    """
    # First try the stored modification date
    display_date = stored_mod_date
    
    # Parse both dates for comparison
    stored_parsed = None
    if display_date:
        try:
            stored_parsed = pd.to_datetime(display_date, errors="coerce")
        except:
            stored_parsed = None
    
    # Get the latest interaction date
    latest_interaction = _get_latest_interaction_date(title, interactions_df) if interactions_df is not None else None
    
    if latest_interaction:
        latest_interaction_parsed = pd.to_datetime(latest_interaction, errors="coerce")
        
        # If no stored date or interaction is more recent, use interaction date
        if stored_parsed is None or latest_interaction_parsed > stored_parsed:
            return latest_interaction
    
    return display_date


def _build_search_results_from_raw(results, df_viz):
    """Build SearchResult list from search_and_combine_results output."""
    cluster_map = {}
    cluster_id_map = {}
    base_topic_id_map = {}
    display_topic_id_map = {}
    if not df_viz.empty:
        cluster_map = df_viz.set_index('unique_key')['cluster_label'].to_dict()
        cluster_id_map = df_viz.set_index('unique_key')['cluster_id'].to_dict()
        if 'base_topic_id' in df_viz.columns:
            base_topic_id_map = df_viz.set_index('unique_key')['base_topic_id'].to_dict()
        if 'display_topic_id' in df_viz.columns:
            display_topic_id_map = df_viz.set_index('unique_key')['display_topic_id'].to_dict()

    formatted, ids = [], []
    for r in results:
        title = r.get('title', '')
        idx = r.get('_chunk_index', r.get('chunk_index', 0))
        total = r.get('_total_chunks', r.get('total_chunks'))
        score = r.get('_relevance_score', 0)
        preview = r.get('_matching_chunk_preview', '') or r.get('chunk_content', '')
        uk = f"{title}_{idx}"
        dt = str(display_topic_id_map.get(uk, cluster_id_map.get(uk, "-1")))
        bt = str(base_topic_id_map.get(uk, cluster_id_map.get(uk, "-1")))
        formatted.append(SearchResult(
            unique_key=uk, title=title,
            creation_date=r.get('creation_date'),
            modification_date=r.get('modification_date'),
            chunk_index=int(idx) if isinstance(idx, (int, float, str)) else 0,
            total_chunks=int(total) if total is not None else None,
            distance=float(score), cluster_id=dt, base_topic_id=bt,
            display_topic_id=dt, cluster_label=cluster_map.get(uk, "Unknown"), preview=str(preview) if preview else None,
        ))
        ids.append(uk)
    return formatted, ids


def _build_search_results(filtered_df, df_viz):
    """Build SearchResult list directly from a filtered DataFrame (mode 3)."""
    formatted, ids = [], []
    for _, row in filtered_df.iterrows():
        uk = str(row.get('unique_key', f"{row.get('title','')}_{row.get('chunk_index',0)}"))
        preview = str(row.get('chunk_content', ''))
        if pd.isna(preview) or preview == 'nan':
            preview = ''
        dt = str(row.get('display_topic_id', row.get('cluster_id', '-1')))
        bt = str(row.get('base_topic_id', row.get('cluster_id', '-1')))
        chunk_index_val = row.get('chunk_index', 0)
        total_chunks_val = row.get('total_chunks', 1)
        formatted.append(SearchResult(
            unique_key=uk,
            title=str(row.get('title', '')),
            creation_date=row.get('creation_date'),
            modification_date=row.get('modification_date'),
            chunk_index=int(chunk_index_val) if pd.notna(chunk_index_val) else 0,
            total_chunks=int(total_chunks_val) if pd.notna(total_chunks_val) else None,
            distance=0.0,
            cluster_id=str(dt),
            base_topic_id=str(bt),
            display_topic_id=str(dt),
            cluster_label=str(row.get('cluster_label', 'Unknown')),
            preview=preview,
        ))
        ids.append(uk)
    return formatted, ids


def _collect_history_by_title(date_str: str) -> Dict[str, Dict[str, Any]]:
    """Collect interaction history by title for a specific date.
    
    Returns a dict mapping title -> {title, opened_at, last_opened_at, opened_count}
    based on notes_interactions table.
    """
    history_by_title: Dict[str, Dict[str, Any]] = {}

    db = NotesDatabase(db_path=DB_PATH)
    _, interactions_table = db.get_interactions_db()
    if interactions_table is None:
        return history_by_title

    interactions_df = interactions_table.to_pandas()
    if interactions_df.empty or "interaction_log" not in interactions_df.columns:
        return history_by_title

    for _, row in interactions_df.iterrows():
        title = str(row.get("title", "")).strip()
        if not title:
            continue

        events = _parse_interaction_events(row.get("interaction_log", "[]"))
        if not events:
            continue

        matching_timestamps = [
            str(ev.get("dt", "")) for ev in events
            if _event_date(ev.get("dt")) == date_str
        ]
        if not matching_timestamps:
            continue

        matching_timestamps.sort()
        title_info = history_by_title.setdefault(
            title, {
                "title": title,
                "opened_at": matching_timestamps[0],
                "last_opened_at": matching_timestamps[-1],
                 "opened_count": 0,
                 "_latest_interaction_dt": matching_timestamps[-1],  # Internal field for effective date
             },
         )
        title_info["opened_count"] += len(matching_timestamps)
        title_info["opened_at"] = min(title_info["opened_at"], matching_timestamps[0])
        title_info["last_opened_at"] = max(title_info["last_opened_at"], matching_timestamps[-1])

    return history_by_title


@app.get("/history/dates")
async def get_history_dates():
    """Return a sorted list of all dates (YYYY-MM-DD) with interaction data."""
    try:
        db = NotesDatabase(db_path=DB_PATH)
        _, interactions_table = db.get_interactions_db()
        if interactions_table is None:
            return {"dates": []}

        interactions_df = interactions_table.to_pandas()
        if interactions_df.empty or "interaction_log" not in interactions_df.columns:
            return {"dates": []}

        dates_set = set()
        for log_json in interactions_df["interaction_log"].dropna():
            for event in _parse_interaction_events(log_json):
                date_only = _event_date(event.get("dt", ""))
                if date_only:
                    dates_set.add(date_only)

        return {"dates": sorted(list(dates_set))}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch dates: {str(e)}")


@app.get("/history/day/{date_str}")
async def get_history_for_day(date_str: str):
    """Get all distinct note titles and their full metadata opened on a given date.
    
    For the modification_date display: if the note has a more recent interaction date
    from notes_interactions, that will be used as the effective modification date instead
    of the stored modification_date from the main notes table.
    """
    try:
        if not re.match(r'^\d{4}-\d{2}-\d{2}$', date_str):
            raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD")

         # Get interaction history from notes_interactions table
        history_by_title = _collect_history_by_title(date_str)
        
         # Also collect ALL titles (not just those interacted with this date) to build a complete interactions_df
        db = NotesDatabase(db_path=DB_PATH)
        _, interactions_table = db.get_interactions_db()
        interactions_df = None
        if interactions_table is not None:
            interactions_df = interactions_table.to_pandas()
        
        active_titles = sorted(history_by_title.keys())

        if not active_titles:
            return {"date": date_str, "titles": [], "notes": []}

        print(f"Found {len(active_titles)} titles for {date_str}")

        if state.df_viz.empty:
            load_and_process_data()

        if not state.df_viz.empty:
            working_df = state.df_viz.copy()
            working_df['title'] = working_df['title'].astype(str)
            for col in ['creation_date', 'modification_date', 'cluster_label', 'cluster_id', 'display_topic_id']:
                if col not in working_df.columns:
                    working_df[col] = 'Unclustered' if col == 'cluster_label' else '-1'
                else:
                    working_df[col] = working_df[col].astype(str).fillna(
                         'Unclustered' if col == 'cluster_label' else '-1'
                     )

            notes_df = working_df[working_df['title'].isin(active_titles)].copy()
            note_identity_cols = ['title', 'creation_date', 'modification_date']
            note_keys_df = notes_df[note_identity_cols].drop_duplicates().copy()
            note_keys_df['note_key'] = (
                note_keys_df['title'] + '|||' + note_keys_df['creation_date'] + '|||' + note_keys_df['modification_date']
             )

            merged = working_df.merge(note_keys_df, on=note_identity_cols, how='inner')
            merged = merged.sort_values(['note_key', 'chunk_index'])

            notes_list = []
            for note_key, group in merged.groupby('note_key', sort=False):
                title = str(group.iloc[0].get('title', ''))
                history_info = history_by_title.get(title, {})
                creation_date = str(group.iloc[0].get('creation_date', ''))
                stored_mod_date = str(group.iloc[0].get('modification_date', ''))
                
                 # Use effective modification date: if interaction date is more recent than stored mod date, use it
                display_modification_date = _get_effective_modification_date(
                    stored_mod_date, title, interactions_df
                )

                cluster_counts: Dict[str, int] = {}
                cluster_first_seen: Dict[str, int] = {}
                for position, (_, row) in enumerate(group.iterrows()):
                    ck = str(row.get('display_topic_id', row.get('cluster_id', '-1')))
                    if not ck or ck == 'nan':
                        ck = '-1'
                    cluster_counts[ck] = cluster_counts.get(ck, 0) + 1
                    if ck not in cluster_first_seen:
                        cluster_first_seen[ck] = position

                primary_cluster_id = '-1'
                if cluster_counts:
                    primary_cluster_id = sorted(
                        cluster_counts.items(),
                        key=lambda item: (-item[1], cluster_first_seen.get(item[0], 0)),
                     )[0][0]

                chunks = []
                seen_chunk_indexes = set()
                for _, row in group.iterrows():
                    chunk_index_val = int(row.get('chunk_index', 0))
                    if chunk_index_val in seen_chunk_indexes:
                        continue
                    seen_chunk_indexes.add(chunk_index_val)

                    chunk_text = row.get('chunk_content', '')
                    if pd.isna(chunk_text) or chunk_text == '':
                        chunk_text = row.get('text', '')
                    if pd.isna(chunk_text):
                        chunk_text = ''

                    ckid = str(row.get('display_topic_id', row.get('cluster_id', '-1')))
                    if not ckid or ckid == 'nan':
                        ckid = '-1'

                    chunks.append({
                         "chunk_index": chunk_index_val,
                         "cluster_id": ckid,
                         "cluster_name": str(row.get('cluster_label', 'Unclustered')),
                         "in_cluster": ckid == primary_cluster_id,
                         "text": str(chunk_text),
                     })

                notes_list.append({
                     "note_key": str(note_key),
                     "title": title,
                      "creation_date": creation_date,
                     "modification_date": display_modification_date,
                     "primary_cluster_id": primary_cluster_id,
                      "opened_at": history_info.get("opened_at"),
                      "last_opened_at": history_info.get("last_opened_at"),
                      "opened_count": history_info.get("opened_count", 0),
                     "chunks": chunks,
                 })

            notes_list.sort(key=lambda item: item.get("opened_at") or "", reverse=True)
            return {"date": date_str, "titles": active_titles, "notes": notes_list}

        return {"date": date_str, "titles": active_titles, "notes": []}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch day history: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)