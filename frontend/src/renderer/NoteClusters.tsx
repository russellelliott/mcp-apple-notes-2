import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import axios from 'axios';
import * as THREE from 'three';
import SpatialClusterCanvas from './spatial/SpatialClusterCanvas';
import { buildSpatialMetaClusters } from './spatial/layout';
import type { ApiMetaCluster, SearchMatchCounts, SpatialMetaCluster } from './spatial/types';

export interface NotePoint {
  unique_key: string;
  title: string;
  chunk_index: number;
  total_chunks?: number;
  cluster_id?: string;
  base_topic_id?: string;
  display_topic_id?: string;
  cluster_label: string;
  cluster_color?: string;
  dot_color?: string;
  umap_x: number;
  umap_y: number;
  umap_z: number;
  display_x?: number;   // ← ADD
  display_y?: number;   // ← ADD
  display_z?: number;   // ← ADD
  creation_date?: string;
  modification_date?: string;
}

interface SearchResult {
  unique_key: string;
  title: string;
  creation_date?: string;
  modification_date?: string;
  chunk_index: number;
  total_chunks?: number;
  distance: number;
  cluster_id?: string;
  base_topic_id?: string;
  display_topic_id?: string;
  cluster_label: string;
  preview: string;
}

interface NoteContent {
  title: string;
  chunk_index: number;
  content: string;
  total_chunks: number;
  unique_key: string;
  cluster_id?: string;
  base_topic_id?: string;
  display_topic_id?: string;
  cluster_label?: string;
  dot_color?: string;
  cluster_color?: string;
  creation_date?: string;
  modification_date?: string;
  meta_cluster_id?: string;
  meta_cluster_label?: string;
}

interface SidebarChunkData {
  chunk_index: number;
  cluster_id: string;
  cluster_name: string;
  in_cluster: boolean;
  text?: string | null;
}

interface SidebarNoteData {
  note_key: string;
  title: string;
  creation_date?: string;
  modification_date?: string;
  meta_cluster_id?: string | null;
  meta_cluster_label?: string | null;
  chunks: SidebarChunkData[];
}

interface HistorySidebarNoteData extends SidebarNoteData {
  opened_at?: string;
  last_opened_at?: string;
  opened_count?: number;
}

type ClusterOrderMode = 'spike' | 'momentum';
type SidebarMode = 'global' | 'history';
type SearchLegendOrderMode = 'results' | 'similarity';
type NotesSortMetric = 'modified' | 'title' | 'size' | 'search';
type SortDirection = 'desc' | 'asc';
type ClusterSortMetric = 'recency' | 'momentum' | 'az' | 'size' | 'search' | 'history' | 'similarity';

interface ClusterPointMeta {
  unique_key: string;
  title: string;
  chunk_index: number;
  total_chunks?: number;
  cluster_id: string;
  base_topic_id?: string;
  display_topic_id?: string;
  cluster_label: string;
  cluster_color?: string;
  dot_color?: string;
  creation_date?: string;
  modification_date?: string;
}

interface ClusterGroup {
  x: number[];
  y: number[];
  z: number[];
  customdata: ClusterPointMeta[];
  text: string[];
  clusterId?: string;
  clusterLabel?: string;
  clusterColor?: string;
  chunkCount?: number;
}

const colorToRgba = (color: THREE.Color, alpha: number) => {
  const r = Math.round(color.r * 255);
  const g = Math.round(color.g * 255);
  const b = Math.round(color.b * 255);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
};

const mixColorWithWhite = (baseColor: string, whiteMix: number) => {
  const mixed = new THREE.Color(baseColor).lerp(new THREE.Color('#ffffff'), whiteMix);
  return mixed.getStyle();
};

const compareTopicIds = (a: string, b: string) => {
  const aParts = String(a).split('.').map((part) => (part.match(/^-?\d+$/) ? Number(part) : part));
  const bParts = String(b).split('.').map((part) => (part.match(/^-?\d+$/) ? Number(part) : part));
  const maxLen = Math.max(aParts.length, bParts.length);

  for (let i = 0; i < maxLen; i += 1) {
    const aVal = aParts[i];
    const bVal = bParts[i];
    if (aVal === undefined) return -1;
    if (bVal === undefined) return 1;
    if (typeof aVal === 'number' && typeof bVal === 'number' && aVal !== bVal) {
      return aVal - bVal;
    }
    if (String(aVal) !== String(bVal)) {
      return String(aVal).localeCompare(String(bVal), undefined, { numeric: true });
    }
  }
  return 0;
};

// URL regex: matches http:// or https:// followed by non-whitespace characters
const URL_REGEX = /(https?:\/\/[^\s]+)/g;

const parseTextWithLinks = (text: string): Array<{ type: 'text'; value: string } | { type: 'link'; href: string }> => {
  const segments: Array<{ type: 'text'; value: string } | { type: 'link'; href: string }> = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = URL_REGEX.exec(text)) !== null) {
    // Add plain text before this URL
    if (match.index > lastIndex) {
      segments.push({ type: 'text', value: text.slice(lastIndex, match.index) });
    }
    // Add the link segment
    segments.push({ type: 'link', href: match[1] });
    lastIndex = URL_REGEX.lastIndex;
  }
  // Add any remaining text after the last URL
  if (lastIndex < text.length) {
    segments.push({ type: 'text', value: text.slice(lastIndex) });
  }
  return segments;
};

const NoteContentDisplay: React.FC<{ text: string }> = ({ text }) => {
  const segments = useMemo(() => parseTextWithLinks(text), [text]);

  return (
    <span>
      {segments.map((segment, i) =>
        segment.type === 'link' ? (
          <a
            key={i}
            href={segment.href}
            target="_blank"
            rel="noopener noreferrer"
            style={{
              color: '#0066cc',
              textDecoration: 'underline',
              cursor: 'pointer',
              marginLeft: '2px',
              marginRight: '2px',
            }}
            onClick={(e) => {
              e.stopPropagation();
            }}
          >
            {segment.href}
          </a>
        ) : (
          <span key={i}>{segment.value}</span>
        ),
      )}
    </span>
  );
};

const SegmentedRail = ({
  chunks,
  activeClusterIds,
  currentChunkIndex,
  getClusterColor,
  onActiveDotClick,
  onInactiveDashClick,
}: {
  chunks: SidebarChunkData[];
  activeClusterIds: Set<string>;
  currentChunkIndex: number | null;
  getClusterColor: (clusterId: string) => string;
  onActiveDotClick: (chunk: SidebarChunkData, e: React.MouseEvent) => void;
  onInactiveDashClick: (chunk: SidebarChunkData, e: React.MouseEvent) => void;
}) => {
  return (
    <div
      style={{
        display: 'flex',
        alignItems: 'center',
        gap: '3px',
        flexWrap: 'wrap',
        margin: '6px 0 8px 0',
        backgroundColor: '#000000',
        borderRadius: '6px',
        padding: '4px 6px',
      }}
    >
      {chunks.map((chunk) => {
        const isDot = activeClusterIds.has(chunk.cluster_id);
        const symbol = isDot ? '●' : '−';
        const isCurrent = currentChunkIndex !== null && chunk.chunk_index === currentChunkIndex;
        return (
          <button
            type="button"
            key={`rail-${chunk.chunk_index}-${chunk.cluster_id}`}
            onClick={(e) => (isDot ? onActiveDotClick(chunk, e) : onInactiveDashClick(chunk, e))}
            title={`Chunk ${chunk.chunk_index + 1} | Cluster: ${chunk.cluster_name}`}
            style={{
              border: 'none',
              background: 'transparent',
              cursor: 'pointer',
              color: isDot ? '#ffffff' : getClusterColor(chunk.cluster_id),
              fontSize: isDot ? '15px' : '14px',
              lineHeight: 1,
              padding: 0,
              margin: 0,
              opacity: isCurrent ? 1 : 0.82,
              transform: isCurrent ? 'scale(1.15)' : 'scale(1)',
            }}
            aria-label={`Chunk ${chunk.chunk_index + 1} in cluster ${chunk.cluster_name}`}
          >
            {symbol}
          </button>
        );
      })}
    </div>
  );
};

export default function NoteClusters() {
  const [data, setData] = useState<NotePoint[]>([]);
  const [searchResults, setSearchResults] = useState<SearchResult[]>([]);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const [viewMode, setViewMode] = useState<SidebarMode>('global');
  const [historyDates, setHistoryDates] = useState<string[]>([]);
  const [selectedHistoryDateIndex, setSelectedHistoryDateIndex] = useState<number>(-1);
  const [historySidebarNotes, setHistorySidebarNotes] = useState<HistorySidebarNoteData[]>([]);
  const [isLoadingHistory, setIsLoadingHistory] = useState(false);
  const [clusterOrderMode, setClusterOrderMode] = useState<ClusterOrderMode>('spike');
  const [clusterSortMetric, setClusterSortMetric] = useState<ClusterSortMetric>('recency');
  const [clusterSortDirection, setClusterSortDirection] = useState<SortDirection>('desc');
  const [notesSortMetric, setNotesSortMetric] = useState<NotesSortMetric>('modified');
  const [notesSortDirection, setNotesSortDirection] = useState<SortDirection>('desc');

   // Date range filtering state
   const [dateFrom, setDateFrom] = useState<string>('');
   const [dateTo, setDateTo] = useState<string>('');
   const [allFilteredNotes, setAllFilteredNotes] = useState<Record<string, SidebarNoteData[]> | null>(null);
   const [selectedSearchNotes, setSelectedSearchNotes] = useState<Set<string>>(new Set());
  // ── Search query persistence: the last query that was searched (for "showing results for" display) ──
  const [savedSearchQuery, setSavedSearchQuery] = useState<string | null>(null);
  const [searchLegendOrderMode, setSearchLegendOrderMode] = useState<SearchLegendOrderMode>('results');
  const [sidebarNotes, setSidebarNotes] = useState<SidebarNoteData[]>([]);
  const [isLoadingSidebar, setIsLoadingSidebar] = useState(false);
  const [loadedSidebarCluster, setLoadedSidebarCluster] = useState<string | null>(null);
  const [pendingScrollNoteKey, setPendingScrollNoteKey] = useState<string | null>(null);
  const [pendingScrollNoteTitle, setPendingScrollNoteTitle] = useState<string | null>(null);
  const [pendingScrollTargetCluster, setPendingScrollTargetCluster] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [isSearching, setIsSearching] = useState(false);
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [highlightedNodeId, setHighlightedNodeId] = useState<string | null>(null);
  const [hoverSource, setHoverSource] = useState<'canvas' | 'list' | null>(null);
  const [selectedNode, setSelectedNode] = useState<NoteContent | null>(null);
  const [isLoadingContent, setIsLoadingContent] = useState(false);
  const [selectedClusters, setSelectedClusters] = useState<Set<string>>(new Set());
  const [savedClustersBeforeSearch, setSavedClustersBeforeSearch] = useState<Set<string>>(new Set());
  const [clusterColorsFromAPI, setClusterColorsFromAPI] = useState<Record<string, string>>({});
  const [clusterColorsFromMetaTree, setClusterColorsFromMetaTree] = useState<Record<string, string>>({});
  const [apiMetaClusters, setApiMetaClusters] = useState<ApiMetaCluster[]>([]);

  // ── spatial canvas: fetch metaclusters (honoring the date range filter) ──
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        let url = 'http://127.0.0.1:8000/meta_clusters';
        if (dateFrom || dateTo) {
          const params = new URLSearchParams();
          if (dateFrom) params.set('date_from', dateFrom);
          if (dateTo) params.set('date_to', dateTo);
          url = `http://127.0.0.1:8000/meta_clusters_filtered?${params.toString()}`;
        }
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const json: ApiMetaCluster[] = await res.json();
        if (!active) return;
        setApiMetaClusters(json);
        // Publish per-cluster colors so the 3D dots stay in sync
        const colors: Record<string, string> = {};
        json.forEach((meta) => {
          meta.child_clusters.forEach((child) => {
            if (child.color) colors[child.cluster_id] = child.color;
          });
        });
        setClusterColorsFromMetaTree(colors);
      } catch (err) {
        if (!active) return;
        console.warn('Failed to fetch meta_clusters for spatial canvas:', err);
      }
    })();
    return () => {
      active = false;
    };
  }, [dateFrom, dateTo]);
  const sidebarCardRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const legendClusterRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const legendContainerRef = useRef<HTMLDivElement | null>(null);
  const notesListRef = useRef<HTMLDivElement | null>(null);
  const recentClusterInfoCache = useRef<Map<string, { clusterId: string; clusterLabel: string; color?: string }>>(new Map());



  const makePointCacheKey = useCallback(
    (uniqueKey: string, _creationDate?: string | null, _modificationDate?: string | null) => uniqueKey, // Drop dates to ensure hits match
    [],
  );

  const fetchNoteContent = async (
    title: string,
    chunkIndex: number,
    initialClusterId?: string,
    initialClusterLabel?: string,
    initialDisplayTopicId?: string,
    initialBaseTopicId?: string,
    creationDate?: string,
    modificationDate?: string,
  ) => {
    setIsLoadingContent(true);
    try {
      const params = new URLSearchParams({
        title,
        chunk_index: String(chunkIndex),
      });
      if (creationDate) params.set('creation_date', creationDate);
      if (modificationDate) params.set('modification_date', modificationDate);

      const response = await axios.get(
        `http://127.0.0.1:8000/note_content?${params.toString()}`,
      );

      const newUniqueKey = `${title}_${chunkIndex}`;

      // Prefer authoritative values from the backend row for the opened chunk.
      const cluster_id = response.data?.cluster_id || initialClusterId;
      const cluster_label = response.data?.cluster_label || initialClusterLabel;
      const display_topic_id = response.data?.display_topic_id || initialDisplayTopicId;
      const base_topic_id = response.data?.base_topic_id || initialBaseTopicId;

      // Compute cluster_color from the resolved display_topic_id / cluster_id
      const resolvedClusterKey = display_topic_id || cluster_id || '-1';
      const computedClusterColor = clusterColors[resolvedClusterKey]
        || response.data?.dot_color
        || response.data?.cluster_color
        || null;

      setSelectedNode({
         ...response.data,
        cluster_id,
        display_topic_id,
        base_topic_id,
        cluster_label,
        meta_cluster_label: response.data?.meta_cluster_label || null,
        cluster_color: computedClusterColor,
        creation_date: creationDate,
        modification_date: modificationDate,
        unique_key: newUniqueKey,
       });
      // Cache the authoritative cluster info from backend for this unique_key
      const cacheClusId = display_topic_id || cluster_id || '-1';
      const color = response.data?.dot_color || response.data?.cluster_color;
      const cacheKey = makePointCacheKey(newUniqueKey);
      recentClusterInfoCache.current.set(cacheKey, {
        clusterId: cacheClusId,
        clusterLabel: cluster_label || '',
        color: color, // Store the color from the backend response
      });
    } catch (err) {
      console.error(err);
    } finally {
      setIsLoadingContent(false);
    }
  };

  const handleNextChunk = () => {
    if (!selectedNode) return;
    let nextIndex = selectedNode.chunk_index + 1;
    if (nextIndex >= selectedNode.total_chunks) nextIndex = 0;
    fetchNoteContent(
      selectedNode.title,
      nextIndex,
      selectedNode.cluster_id,
      selectedNode.cluster_label,
      selectedNode.display_topic_id,
      selectedNode.base_topic_id,
      selectedNode.creation_date,
      selectedNode.modification_date,
    );
  };

  const handlePrevChunk = () => {
    if (!selectedNode) return;
    let prevIndex = selectedNode.chunk_index - 1;
    if (prevIndex < 0) prevIndex = selectedNode.total_chunks - 1;
    fetchNoteContent(
      selectedNode.title,
      prevIndex,
      selectedNode.cluster_id,
      selectedNode.cluster_label,
      selectedNode.display_topic_id,
      selectedNode.base_topic_id,
      selectedNode.creation_date,
      selectedNode.modification_date,
    );
  };

  const closePopup = () => setSelectedNode(null);

  const formatTimeHHMM = (iso?: string | number | null) => {
    if (!iso) return '';
    const t = typeof iso === 'number' ? new Date(iso) : new Date(String(iso));
    if (Number.isNaN(t.getTime())) return '';
    return new Intl.DateTimeFormat(undefined, {
      hour: 'numeric',
      minute: '2-digit',
    }).format(t);
  };

  useEffect(() => {
    const fetchData = async () => {
      try {
        // Try shaped points first, fall back to raw points if unavailable
        let response = null;
        try {
          response = await axios.get('http://127.0.0.1:8000/points_shaped');
        } catch (err) {
          console.warn('points_shaped fetch failed, will try /points', err);
        }

        if (!response || !Array.isArray(response.data) || response.data.length === 0) {
          // fallback to legacy endpoint
          try {
            response = await axios.get('http://127.0.0.1:8000/points');
          } catch (err) {
            console.error('Fallback /points fetch failed', err);
            response = null;
          }
        }

        const points = response && Array.isArray(response.data) ? response.data : [];
        console.info(`Fetched ${points.length} points from backend`);
        setData(points);
      } catch (error) {
        console.error('Error fetching data:', error);
      } finally {
        setLoading(false);
      }
    };

    fetchData();
  }, []);

  // Fetch cluster colors once from the single source of truth
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const res = await axios.get('http://127.0.0.1:8000/cluster_colors');
        if (active && res.data) {
          setClusterColorsFromAPI(res.data as Record<string, string>);
        }
      } catch (err) {
        console.warn('Failed to fetch cluster_colors:', err);
      }
    })();
    return () => { active = false; };
  }, []);

  // ── spatial layout data ───────────────────────────────────────────────────
  const spatialMetaClusters = useMemo<SpatialMetaCluster[]>(
    () =>
      buildSpatialMetaClusters(
        apiMetaClusters,
        data,
        { ...clusterColorsFromAPI, ...clusterColorsFromMetaTree },
      ),
    [apiMetaClusters, data, clusterColorsFromAPI, clusterColorsFromMetaTree],
  );

  const spatialSearchMatches = useMemo<SearchMatchCounts | undefined>(() => {
    if (searchResults.length === 0) return undefined;
    const map: SearchMatchCounts = {};
    for (const r of searchResults) {
      const key = r.display_topic_id || r.cluster_id || '-1';
      map[key] = (map[key] || 0) + 1;
    }
    return map;
  }, [searchResults]);

  useEffect(() => {
    let active = true;

    const fetchHistoryDates = async () => {
      try {
        const response = await axios.get('http://127.0.0.1:8000/history/dates');
        const dates = Array.isArray(response.data?.dates) ? response.data.dates.filter((value: unknown) => typeof value === 'string') : [];
        if (!active) return;

        setHistoryDates(dates);
        setSelectedHistoryDateIndex((current) => {
          if (dates.length === 0) return -1;
          if (current >= 0 && current < dates.length) return current;
          return dates.length - 1;
        });
      } catch (error) {
        console.error('Error loading history dates:', error);
        if (active) {
          setHistoryDates([]);
          setSelectedHistoryDateIndex(-1);
        }
      }
    };

    fetchHistoryDates();

    return () => {
      active = false;
    };
  }, []);

  const historyClusterFirstSeenRank = useMemo(() => {
    const rankMap = new Map<string, number>();
    historySidebarNotes.forEach((note, noteIndex) => {
      note.chunks.forEach((chunk) => {
        if (!rankMap.has(chunk.cluster_id)) {
          rankMap.set(chunk.cluster_id, noteIndex);
        }
      });
    });
    return rankMap;
  }, [historySidebarNotes]);

  const onInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
  };

  const runSearch = useCallback(() => {
    const query = (searchInputRef.current?.value || "").trim();
    if (query === '') {
      setSavedSearchQuery(null);
      setSearchResults([]);
      return;
    }
    // Persist the search query for the "showing results for" display
    setSavedSearchQuery(query);
    setIsSearching(true);
    (async () => {
      try {
        const response = await axios.get(
          `http://127.0.0.1:8000/search?q=${encodeURIComponent(query)}&limit=1000&max_distance=0.8`,
        );
        setSearchResults(response.data.results || []);
        setIsSearching(false);
      } catch (error) {
        console.error('Error searching:', error);
        setSearchResults([]);
        setIsSearching(false);
      }
    })();
  }, []);
  const clearSearch = useCallback(() => {
    if (searchInputRef.current) searchInputRef.current.value = "";
    setSavedSearchQuery(null);
    setSearchResults([]);
    setIsSearching(false);
  }, []);

const formatDateMMDDYYYY = (value?: string | number | null) => {
  if (!value) return "";

  // API interaction dates are YYYY-MM-DD calendar values.
  if (typeof value === "string" && /^\d{4}-\d{2}-\d{2}$/.test(value)) {
    const [yyyy, mm, dd] = value.split("-");
    return `${mm}/${dd}/${yyyy}`;
  }

  // Retain timestamp handling for modification/creation dates.
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";

  const mm = String(date.getMonth() + 1).padStart(2, "0");
  const dd = String(date.getDate()).padStart(2, "0");
  const yyyy = String(date.getFullYear());

  return `${mm}/${dd}/${yyyy}`;
};

  // Manage cluster selection in search mode
  useEffect(() => {
    if (viewMode !== 'global') {
      if (savedClustersBeforeSearch.size > 0) {
        setSelectedClusters(new Set(savedClustersBeforeSearch));
        setSavedClustersBeforeSearch(new Set());
      }
      return;
    }

    if (searchResults.length > 0) {
      // Search is active - save current selection and clear it
      if (selectedClusters.size > 0 && savedClustersBeforeSearch.size === 0) {
        setSavedClustersBeforeSearch(new Set(selectedClusters));
        setSelectedClusters(new Set());
      }
    } else if (searchResults.length === 0 && savedClustersBeforeSearch.size > 0) {
      // Search ended - restore previously saved clusters
      setSelectedClusters(new Set(savedClustersBeforeSearch));
      setSavedClustersBeforeSearch(new Set());
    }
  }, [searchResults.length, selectedClusters.size, savedClustersBeforeSearch.size]);

  const searchScoreMap = useMemo(() => {
    const map = new Map<string, number>();
    searchResults.forEach((r) => map.set(r.unique_key, r.distance));
    return map;
  }, [searchResults]);

  const clusterNameById = useMemo(() => {
    const map = new Map<string, string>();
    data.forEach((point) => {
      const clusterId = point.display_topic_id || point.cluster_id || '-1';
      if (!map.has(clusterId) && point.cluster_label) {
        map.set(clusterId, point.cluster_label);
      }
    });
    return map;
  }, [data]);

  const { clusterGroups, clusterColors, clusterTints, clusterOpaqueTints } = useMemo(() => {
    const processingGroups: Record<string, ClusterGroup> = {};

    if (data.length > 0) {
      data.forEach((point) => {
        const clusterKey = point.display_topic_id || point.cluster_id || '-1';
        const clusterLabel = point.cluster_label || `Cluster ${clusterKey}`;
        if (!processingGroups[clusterKey]) {
          processingGroups[clusterKey] = {
            x: [],
            y: [],
            z: [],
            customdata: [],
            text: [],
            clusterId: clusterKey,
            clusterLabel,
            clusterColor: point.cluster_color || point.dot_color,
          };
        }
        if (!processingGroups[clusterKey].clusterColor && (point.cluster_color || point.dot_color)) {
          processingGroups[clusterKey].clusterColor = point.cluster_color || point.dot_color;
        }
        processingGroups[clusterKey].x.push(point.umap_x);
        processingGroups[clusterKey].y.push(point.umap_y);
        processingGroups[clusterKey].z.push(point.umap_z);

        const total = point.total_chunks || '?';
        const cid = clusterKey;
        processingGroups[clusterKey].clusterLabel = clusterLabel;

        processingGroups[clusterKey].text.push(
          `<b>${point.title}</b><br>Chunk ${point.chunk_index + 1} of ${total}<br>Cluster: ${cid} (${clusterLabel})`,
        );

        processingGroups[clusterKey].customdata.push({
          unique_key: point.unique_key,
          title: point.title,
          chunk_index: point.chunk_index,
          total_chunks: point.total_chunks,
          cluster_id: cid,
          base_topic_id: point.base_topic_id,
          display_topic_id: point.display_topic_id,
          cluster_label: clusterLabel,
          creation_date: point.creation_date,
          modification_date: point.modification_date,
        });
      });
    }

    const processingColors: Record<string, string> = {};
    const processingTints: Record<string, string> = {};
    const processingHoverTints: Record<string, string> = {};
    const processingOpaqueTints: Record<string, string> = {};

    Object.keys(processingGroups).forEach((label) => {
      const points = processingGroups[label];
      processingColors[label] = clusterColorsFromMetaTree[label]
        || clusterColorsFromAPI[label]
        || points.clusterColor
        || '#6b7280';
    });

    Object.entries(processingColors).forEach(([label, baseColor]) => {
      const color = new THREE.Color(baseColor);
      processingTints[label] = colorToRgba(color, 0.25);
      processingHoverTints[label] = colorToRgba(color, 0.45);
      // Use dot color as the single source of truth, then lift toward white for surfaces.
      processingOpaqueTints[label] = mixColorWithWhite(baseColor, 0.35);
    });

    return {
      clusterGroups: processingGroups,
      clusterColors: processingColors,
      clusterTints: processingTints,
      clusterHoverTints: processingHoverTints,
      clusterOpaqueTints: processingOpaqueTints,
    };
  }, [data, clusterColorsFromAPI, clusterColorsFromMetaTree]);

  const clusterAverageRelevance = useMemo(() => {
    // compute average relevance per cluster from searchResults (lower distance = better)
    if (searchResults.length === 0) return new Map<string, number>();
    const byCluster = new Map<string, number[]>();
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    searchResults.forEach((r) => {
      const label = r.display_topic_id || r.cluster_id || '-1';
      const arr = byCluster.get(label) || [];
      arr.push(r.distance);
      byCluster.set(label, arr);
      if (r.distance < min) min = r.distance;
      if (r.distance > max) max = r.distance;
    });
    const map = new Map<string, number>();
    const range = Math.max(1e-6, max - min);
    byCluster.forEach((arr, label) => {
      const avg = arr.reduce((a, b) => a + b, 0) / arr.length;
      const normalized = 1 - (avg - min) / range; // higher => more relevant
      map.set(label, Math.max(0, Math.min(1, normalized)));
    });
    return map;
  }, [searchResults]);

  // When similarity ordering is requested and notes are selected, compute a centroid
  const selectedNotesCentroid = useMemo(() => {
    if (selectedSearchNotes.size === 0) return null;
    const pts = data.filter((d) => selectedSearchNotes.has(d.unique_key));
    if (pts.length === 0) return null;
    const acc = pts.reduce((acc2, p) => ({ x: acc2.x + p.umap_x, y: acc2.y + p.umap_y, z: acc2.z + p.umap_z }), { x: 0, y: 0, z: 0 });
    acc.x /= pts.length; acc.y /= pts.length; acc.z /= pts.length;
    const norm = Math.sqrt(acc.x * acc.x + acc.y * acc.y + acc.z * acc.z) || 1;
    return { x: acc.x, y: acc.y, z: acc.z, norm };
  }, [selectedSearchNotes, data]);

  const clusterCentroids = useMemo(() => {
    const centroids = new Map<string, { x: number; y: number; z: number }>();
    Object.keys(clusterGroups).forEach((label) => {
      const group = clusterGroups[label];
      if (!group || group.x.length === 0) return;
      const x = group.x.reduce((sum, value) => sum + value, 0) / group.x.length;
      const y = group.y.reduce((sum, value) => sum + value, 0) / group.y.length;
      const z = group.z.reduce((sum, value) => sum + value, 0) / group.z.length;
      centroids.set(label, { x, y, z });
    });
    return centroids;
  }, [clusterGroups]);

  const selectedClustersCentroid = useMemo(() => {
    if (selectedClusters.size === 0) return null;
    const centroids = Array.from(selectedClusters)
      .map((label) => clusterCentroids.get(label))
      .filter((centroid): centroid is { x: number; y: number; z: number } => !!centroid);
    if (centroids.length === 0) return null;
    const sum = centroids.reduce((acc, centroid) => ({
      x: acc.x + centroid.x,
      y: acc.y + centroid.y,
      z: acc.z + centroid.z,
    }), { x: 0, y: 0, z: 0 });
    sum.x /= centroids.length;
    sum.y /= centroids.length;
    sum.z /= centroids.length;
    const norm = Math.sqrt(sum.x * sum.x + sum.y * sum.y + sum.z * sum.z) || 1;
    return { x: sum.x, y: sum.y, z: sum.z, norm };
  }, [clusterCentroids, selectedClusters]);

  const distanceToNearestCluster = useCallback(
    (label: string, anchors: string[]) => {
      const current = clusterCentroids.get(label);
      if (!current || anchors.length === 0) return Number.POSITIVE_INFINITY;

      let minDistance = Number.POSITIVE_INFINITY;
      anchors.forEach((anchorLabel) => {
        const centroid = clusterCentroids.get(anchorLabel);
        if (!centroid) return;
        const dx = current.x - centroid.x;
        const dy = current.y - centroid.y;
        const dz = current.z - centroid.z;
        const distance = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (distance < minDistance) minDistance = distance;
      });
      return minDistance;
    },
    [clusterCentroids],
  );

  const clusterOrderScores = useMemo(() => {
    const scores = new Map<string, { spike: number; momentum: number }>();
    const sums = new Map<string, { sum: number; count: number; max: number }>();

    data.forEach((point) => {
      const label = point.display_topic_id || point.cluster_id || '-1';
      const raw = point.modification_date || '';
      const ts = Date.parse(String(raw));
      if (!Number.isFinite(ts)) return;

      const current = sums.get(label) || { sum: 0, count: 0, max: Number.NEGATIVE_INFINITY };
      current.sum += ts;
      current.count += 1;
      current.max = Math.max(current.max, ts);
      sums.set(label, current);
    });

    Object.keys(clusterGroups).forEach((label) => {
      const stat = sums.get(label);
      if (!stat || stat.count === 0) {
        scores.set(label, { spike: Number.NEGATIVE_INFINITY, momentum: Number.NEGATIVE_INFINITY });
      } else {
        scores.set(label, { spike: stat.max, momentum: stat.sum / stat.count });
      }
    });

    return scores;
  }, [clusterGroups, data]);

  const sortedLabels = useMemo(() => {
    const sorted = Object.keys(clusterGroups);

    // When similarity ordering is requested via selected clusters or selected notes
    if (searchLegendOrderMode === 'similarity' && selectedSearchNotes.size > 0 && selectedNotesCentroid) {
      const collective = selectedNotesCentroid;

      const cosineSimilarity = (a: { x: number; y: number; z: number }) => {
        const dot = a.x * collective.x + a.y * collective.y + a.z * collective.z;
        const normA = Math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z) || 1;
        return dot / (normA * collective.norm);
      };

      sorted.sort((a, b) => {
        const aSelected = selectedClusters.has(a);
        const bSelected = selectedClusters.has(b);

        if (aSelected && !bSelected) return -1;
        if (!aSelected && bSelected) return 1;

        if (aSelected && bSelected) {
          const idA = clusterGroups[a].clusterId || a;
          const idB = clusterGroups[b].clusterId || b;
          return compareTopicIds(String(idA), String(idB));
        }

        const centroidA = clusterCentroids.get(a);
        const centroidB = clusterCentroids.get(b);

        const simA = centroidA ? cosineSimilarity(centroidA) : -Infinity;
        const simB = centroidB ? cosineSimilarity(centroidB) : -Infinity;

        if (simA !== simB) return simB - simA; // higher similarity first

        const idA = clusterGroups[a].clusterId || a;
        const idB = clusterGroups[b].clusterId || b;
        return compareTopicIds(String(idA), String(idB));
      });
      return sorted;
    } else if (searchLegendOrderMode === 'similarity' && selectedClusters.size > 0) {
      // Compute the collective centroid (average) of currently selected clusters
      const selectedCentroids: { x: number; y: number; z: number }[] = Array.from(selectedClusters)
        .map((label) => clusterCentroids.get(label))
        .filter((c): c is { x: number; y: number; z: number } => !!c);

      if (selectedCentroids.length === 0) {
        // fallback to previous behavior when there are no available centroids for selection
        // (falls through to other branches below)
      } else {
        const collective = selectedCentroids.reduce(
          (acc, cur) => ({ x: acc.x + cur.x, y: acc.y + cur.y, z: acc.z + cur.z }),
          { x: 0, y: 0, z: 0 },
        );
        collective.x /= selectedCentroids.length;
        collective.y /= selectedCentroids.length;
        collective.z /= selectedCentroids.length;

        const collectiveNorm = Math.sqrt(collective.x * collective.x + collective.y * collective.y + collective.z * collective.z) || 1;

        const cosineSimilarity = (a: { x: number; y: number; z: number }) => {
          const dot = a.x * collective.x + a.y * collective.y + a.z * collective.z;
          const normA = Math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z) || 1;
          return dot / (normA * collectiveNorm);
        };

        sorted.sort((a, b) => {
          const aSelected = selectedClusters.has(a);
          const bSelected = selectedClusters.has(b);

          if (aSelected && !bSelected) return -1;
          if (!aSelected && bSelected) return 1;

          if (aSelected && bSelected) {
            const idA = clusterGroups[a].clusterId || a;
            const idB = clusterGroups[b].clusterId || b;
            return compareTopicIds(String(idA), String(idB));
          }

          const centroidA = clusterCentroids.get(a);
          const centroidB = clusterCentroids.get(b);

          const simA = centroidA ? cosineSimilarity(centroidA) : -Infinity;
          const simB = centroidB ? cosineSimilarity(centroidB) : -Infinity;

          if (simA !== simB) return simB - simA; // higher similarity first

          const idA = clusterGroups[a].clusterId || a;
          const idB = clusterGroups[b].clusterId || b;
          return compareTopicIds(String(idA), String(idB));
        });
        return sorted;
      }
    } else if (searchLegendOrderMode === 'similarity' && searchResults.length > 0) {
      const hitLabels = sorted.filter((label) => {
        const group = clusterGroups[label];
        return group.customdata.some((pointData) => searchScoreMap.has(pointData.unique_key));
      });

      const distanceToNearestHitCluster = (label: string) => {
        return distanceToNearestCluster(label, hitLabels);
      };

      sorted.sort((a, b) => {
        const groupA = clusterGroups[a];
        const groupB = clusterGroups[b];

        let minDistA = Infinity;
        groupA.customdata.forEach((pointData) => {
          const score = searchScoreMap.get(pointData.unique_key);
          if (score !== undefined && score < minDistA) minDistA = score;
        });

        let minDistB = Infinity;
        groupB.customdata.forEach((pointData) => {
          const score = searchScoreMap.get(pointData.unique_key);
          if (score !== undefined && score < minDistB) minDistB = score;
        });

        if (minDistA === Infinity && minDistB === Infinity) {
          const clusterDistA = distanceToNearestHitCluster(a);
          const clusterDistB = distanceToNearestHitCluster(b);
          if (clusterDistA !== clusterDistB) return clusterDistA - clusterDistB;

          const idA = clusterGroups[a].clusterId || a;
          const idB = clusterGroups[b].clusterId || b;
          return compareTopicIds(String(idA), String(idB));
        }
        if (minDistA === Infinity) return 1;
        if (minDistB === Infinity) return -1;

        if (minDistA !== minDistB) return minDistA - minDistB;

        const idA = clusterGroups[a].clusterId || a;
        const idB = clusterGroups[b].clusterId || b;
        return compareTopicIds(String(idA), String(idB));
      });
    } else if (searchLegendOrderMode === 'results' && searchResults.length > 0) {
      const firstSeenRank = new Map<string, number>();
      searchResults.forEach((result, idx) => {
        const label = result.display_topic_id || result.cluster_id || '-1';
        if (clusterGroups[label] && !firstSeenRank.has(label)) {
          firstSeenRank.set(label, idx);
        }
      });

      const hitLabels = Array.from(firstSeenRank.keys());

      sorted.sort((a, b) => {
        const rankA = firstSeenRank.get(a);
        const rankB = firstSeenRank.get(b);

        if (rankA !== undefined && rankB !== undefined) return rankA - rankB;
        if (rankA !== undefined) return -1;
        if (rankB !== undefined) return 1;

        const distA = distanceToNearestCluster(a, hitLabels);
        const distB = distanceToNearestCluster(b, hitLabels);
        if (distA !== distB) return distA - distB;

        const idA = clusterGroups[a].clusterId || a;
        const idB = clusterGroups[b].clusterId || b;
        return compareTopicIds(String(idA), String(idB));
      });
    } else {
      sorted.sort((a, b) => {
        const scoreA = clusterOrderScores.get(a);
        const scoreB = clusterOrderScores.get(b);
        const metricA = clusterOrderMode === 'spike' ? scoreA?.spike ?? Number.NEGATIVE_INFINITY : scoreA?.momentum ?? Number.NEGATIVE_INFINITY;
        const metricB = clusterOrderMode === 'spike' ? scoreB?.spike ?? Number.NEGATIVE_INFINITY : scoreB?.momentum ?? Number.NEGATIVE_INFINITY;

        if (metricA !== metricB) return metricB - metricA;

        const idA = clusterGroups[a].clusterId || a;
        const idB = clusterGroups[b].clusterId || b;
        return compareTopicIds(String(idA), String(idB));
      });
    }
    return sorted;
  }, [
    clusterCentroids,
    clusterGroups,
    clusterOrderMode,
    clusterOrderScores,
    searchLegendOrderMode,
    selectedClusters,
    searchScoreMap,
    searchResults.length,
    selectedSearchNotes,
    selectedNotesCentroid,
  ]);

  const displayedClusterLabels = useMemo(() => {
    let list = sortedLabels.slice();
    if (clusterSortMetric === 'az') {
      list = list.slice().sort((a, b) => {
        const aLabel = (clusterGroups[a]?.clusterLabel || a).toLowerCase();
        const bLabel = (clusterGroups[b]?.clusterLabel || b).toLowerCase();
        return aLabel.localeCompare(bLabel, undefined, { numeric: true });
      });
    } else if (clusterSortMetric === 'size') {
      list = list.slice().sort((a, b) => {
        const sa = clusterGroups[a]?.customdata.length || 0;
        const sb = clusterGroups[b]?.customdata.length || 0;
        return clusterSortDirection === 'asc' ? sa - sb : sb - sa;
      });
    } else if (clusterSortMetric === 'search') {
      const firstSeenRank = new Map<string, number>();
      searchResults.forEach((result, index) => {
        const label = result.display_topic_id || result.cluster_id || '-1';
        if (clusterGroups[label] && !firstSeenRank.has(label)) {
          firstSeenRank.set(label, index);
        }
      });

      const hitLabels = Array.from(firstSeenRank.keys());

      list = list.slice().sort((a, b) => {
        const rankA = firstSeenRank.get(a);
        const rankB = firstSeenRank.get(b);

        if (rankA !== undefined && rankB !== undefined) {
          return clusterSortDirection === 'asc' ? rankA - rankB : rankB - rankA;
        }
        if (rankA !== undefined) return -1;
        if (rankB !== undefined) return 1;

        const distA = distanceToNearestCluster(a, hitLabels);
        const distB = distanceToNearestCluster(b, hitLabels);
        if (distA !== distB) {
          return clusterSortDirection === 'asc' ? distA - distB : distB - distA;
        }

        const idA = clusterGroups[a].clusterId || a;
        const idB = clusterGroups[b].clusterId || b;
        return compareTopicIds(String(idA), String(idB));
      });
    } else if (clusterSortMetric === 'history') {
      list = list.slice().sort((a, b) => {
        const rankA = historyClusterFirstSeenRank.get(a);
        const rankB = historyClusterFirstSeenRank.get(b);

        if (rankA !== undefined && rankB !== undefined) {
          return clusterSortDirection === 'asc' ? rankB - rankA : rankA - rankB;
        }
        if (rankA !== undefined) return -1;
        if (rankB !== undefined) return 1;

        const idA = clusterGroups[a].clusterId || a;
        const idB = clusterGroups[b].clusterId || b;
        return compareTopicIds(String(idA), String(idB));
      });
    } else if (clusterSortMetric === 'similarity') {
      list = list.slice().sort((a, b) => {
        const centroid = selectedClustersCentroid;
        if (!centroid) return compareTopicIds(String(clusterGroups[a]?.clusterId || a), String(clusterGroups[b]?.clusterId || b));

        const similarity = (label: string) => {
          const point = clusterCentroids.get(label);
          if (!point) return Number.NEGATIVE_INFINITY;
          const dot = point.x * centroid.x + point.y * centroid.y + point.z * centroid.z;
          const norm = Math.sqrt(point.x * point.x + point.y * point.y + point.z * point.z) || 1;
          return dot / (norm * centroid.norm);
        };

        const sa = similarity(a);
        const sb = similarity(b);
        return clusterSortDirection === 'asc' ? sa - sb : sb - sa;
      });
    } else if (clusterSortMetric === 'recency') {
      list = list.slice().sort((a, b) => {
        const as = clusterGroups[a]?.customdata.map((d) => Date.parse(String(d.modification_date || ''))).filter(Number.isFinite) || [];
        const bs = clusterGroups[b]?.customdata.map((d) => Date.parse(String(d.modification_date || ''))).filter(Number.isFinite) || [];
        const aMax = as.length ? Math.max(...as) : Number.NEGATIVE_INFINITY;
        const bMax = bs.length ? Math.max(...bs) : Number.NEGATIVE_INFINITY;
        return clusterSortDirection === 'asc' ? aMax - bMax : bMax - aMax;
      });
    } else if (clusterSortMetric === 'momentum') {
      // use previously computed clusterOrderScores (momentum = average)
      list = list.slice().sort((a, b) => {
        const sa = clusterOrderScores.get(a)?.momentum ?? Number.NEGATIVE_INFINITY;
        const sb = clusterOrderScores.get(b)?.momentum ?? Number.NEGATIVE_INFINITY;
        return clusterSortDirection === 'asc' ? sa - sb : sb - sa;
      });
    }

    return list;
  }, [sortedLabels, clusterGroups, clusterSortMetric, clusterSortDirection, clusterOrderScores, clusterAverageRelevance, clusterCentroids, selectedClustersCentroid, historyClusterFirstSeenRank]);

  const displayedSearchResults = useMemo(() => {
    const sorted = searchResults.slice();

    const getModifiedTimestamp = (result: SearchResult) => {
      const match = data.find((point) => point.unique_key === result.unique_key);
      const parsed = Date.parse(String(match?.modification_date || ''));
      return Number.isFinite(parsed) ? parsed : Number.NEGATIVE_INFINITY;
    };

    const getSize = (result: SearchResult) => {
      const match = data.find((point) => point.unique_key === result.unique_key);
      return match?.total_chunks ?? result.total_chunks ?? 0;
    };

    if (notesSortMetric === 'search') {
      const order = new Map(searchResults.map((result, index) => [result.unique_key, index]));
      sorted.sort((a, b) => {
        const ra = order.get(a.unique_key) ?? Number.POSITIVE_INFINITY;
        const rb = order.get(b.unique_key) ?? Number.POSITIVE_INFINITY;
        if (ra !== rb) {
          return notesSortDirection === 'asc' ? ra - rb : rb - ra;
        }
        return notesSortDirection === 'asc'
          ? a.title.localeCompare(b.title, undefined, { numeric: true })
          : b.title.localeCompare(a.title, undefined, { numeric: true });
      });
      return sorted;
    }

    sorted.sort((a, b) => {
      let cmp = 0;
      if (notesSortMetric === 'size') {
        cmp = getSize(a) - getSize(b);
      } else if (notesSortMetric === 'title') {
        cmp = a.title.localeCompare(b.title, undefined, { numeric: true });
      } else {
        cmp = getModifiedTimestamp(a) - getModifiedTimestamp(b);
      }

      if (cmp === 0 && notesSortMetric !== 'title') {
        cmp = a.title.localeCompare(b.title, undefined, { numeric: true });
      }

      return notesSortDirection === 'asc' ? cmp : -cmp;
    });

    return sorted;
  }, [data, notesSortDirection, notesSortMetric, searchResults]);


  useEffect(() => {
    if (clusterSortMetric === 'search' && searchResults.length === 0) {
      setClusterSortMetric('momentum');
    }
    if (clusterSortMetric === 'history' && historySidebarNotes.length === 0) {
      setClusterSortMetric('momentum');
    }
    if (clusterSortMetric === 'similarity' && selectedClusters.size === 0) {
      setClusterSortMetric('momentum');
    }
  }, [clusterSortMetric, historySidebarNotes.length, searchResults.length, selectedClusters.size]);


  const hasActiveClusterFilter = selectedClusters.size > 0;
  const visibleLabels = displayedClusterLabels;

  // ── Date filter active? (used to determine viewMode for SpatialClusterCanvas) ──
  const isDateFilterActive = !!(dateFrom || dateTo);

  // ── Per-cluster note counts for filtered mode (date filter only) ──
  // Maps clusterId -> count of notes in that cluster within the date range.
  const clusterVisibleNoteCounts = useMemo<SearchMatchCounts | undefined>(() => {
    if (!isDateFilterActive || !allFilteredNotes) return undefined;
    const map: SearchMatchCounts = {};
    const clusters = Object.values(allFilteredNotes);
    for (const noteList of clusters) {
      for (const note of noteList) {
        const clusterId = note.chunks[0]?.cluster_id || '-1';
        map[clusterId] = (map[clusterId] || 0) + 1;
      }
    }
    return map;
  }, [allFilteredNotes, isDateFilterActive]);

  // ── Visible note keys: the union of search + date filtered note unique_keys ──
  // When both search and date filters are active, this is the intersection.
  // Used by SpatialClusterCanvas to determine which clusters to render.
  const visibleNoteKeys = useMemo<Set<string> | undefined>(() => {
    // No filters: show all (undefined)
    if (searchResults.length === 0 && !isDateFilterActive) return undefined;

    // Only date filter: get all unique_keys from allFilteredNotes
    if (searchResults.length === 0 && allFilteredNotes) {
      const keys = new Set<string>();
      const clusters = Object.values(allFilteredNotes);
      for (const noteList of clusters) {
        for (const note of noteList) {
          keys.add(note.note_key);
        }
      }
      return keys;
    }

    // Only search filter: get all unique_keys from search results
    if (allFilteredNotes && !isDateFilterActive) {
      const keys = new Set<string>();
      for (const r of searchResults) {
        keys.add(r.unique_key);
      }
      return keys;
    }

    // Both filters: intersection of search results AND date-filtered notes
    // Matching: note_key from backend = title|||creation_date|||modification_date
    const dateNoteKeys = new Set<string>();
    if (allFilteredNotes) {
      const clusters = Object.values(allFilteredNotes);
      for (const noteList of clusters) {
        for (const note of noteList) {
          dateNoteKeys.add(note.note_key);
        }
      }
    }
    const keys = new Set<string>();
    for (const r of searchResults) {
      // Build the backend note_key from the search result's properties
      // backend: note_key = title|||creation_date|||modification_date
      const searchResultNoteKey = `${r.title}|||${r.creation_date}|||${r.modification_date}`;
      if (dateNoteKeys.has(searchResultNoteKey)) {
        keys.add(r.unique_key);
      }
    }
    return keys;
  }, [searchResults, allFilteredNotes, isDateFilterActive, dateFrom, dateTo]);

   // ── Batch fetch all filtered notes when date range changes ──
   useEffect(() => {
     let active = true;
     const fetchAllFiltered = async () => {
       if (!(dateFrom || dateTo)) {
         if (active) setAllFilteredNotes(null);
         return;
       }
       try {
         const params = new URLSearchParams();
         if (dateFrom) params.set('date_from', dateFrom);
         if (dateTo) params.set('date_to', dateTo);
         const res = await axios.get(
           `http://127.0.0.1:8000/filtered_notes_all?${params.toString()}`,
         );
         const data = res.data?.notes_by_cluster;
         if (active) setAllFilteredNotes(data ?? null);
       } catch (err) {
         console.error('Batch filtered notes fetch failed:', err);
         if (active) setAllFilteredNotes(null);
       }
     };
     fetchAllFiltered();
     return () => { active = false; };
   }, [dateFrom, dateTo]);

   const fetchSidebar = async () => {
     if (viewMode === 'history') {
       setSidebarNotes([]);
       setLoadedSidebarCluster(null);
       setIsLoadingSidebar(false);
       return;
     }

     // When no cluster selected, fetch all notes (first chunk each) in a single call
     if (selectedClusters.size === 0) {
       const params = new URLSearchParams();
       if (dateFrom) params.set('date_from', dateFrom);
       if (dateTo) params.set('date_to', dateTo);
       const response = await axios.get(
         `http://127.0.0.1:8000/all_notes_first_chunk?${params.toString()}`,
       );
       const notes = Array.isArray(response.data?.notes) ? response.data.notes : [];
       setSidebarNotes(notes);
       setLoadedSidebarCluster(null);
       return;
     }

     const clusterArray = Array.from(selectedClusters);
    setIsLoadingSidebar(true);
    try {
       // Use cached filtered data when date range is specified
      if (allFilteredNotes) {
        const allNotes: SidebarNoteData[] = [];
        const noteKeys = new Set<string>();

        for (const clusterId of clusterArray) {
          const notes = allFilteredNotes[clusterId] || [];
          notes.forEach((note: SidebarNoteData) => {
            if (!noteKeys.has(note.note_key)) {
              allNotes.push(note);
              noteKeys.add(note.note_key);
             }
           });
         }

        setSidebarNotes(allNotes);
        setLoadedSidebarCluster(clusterArray[0]);
       } else if (dateFrom || dateTo) {
        // Date range active but batch data not yet loaded — fall back to individual fetches
        const allNotes: SidebarNoteData[] = [];
        const noteKeys = new Set<string>();

        for (const clusterId of clusterArray) {
          const params = new URLSearchParams({
            active_cluster_id: clusterId,
             ...(dateFrom && { date_from: dateFrom }),
             ...(dateTo && { date_to: dateTo }),
           });
          const response = await axios.get(
             `http://127.0.0.1:8000/cluster_sidebar_filtered?${params.toString()}`,
           );
          const notes = Array.isArray(response.data?.notes) ? response.data.notes : [];
          notes.forEach((note: SidebarNoteData) => {
            if (!noteKeys.has(note.note_key)) {
              allNotes.push(note);
              noteKeys.add(note.note_key);
             }
           });
         }

        setSidebarNotes(allNotes);
        setLoadedSidebarCluster(clusterArray[0]);
       } else {
        // Use normal endpoint when no date range
        const allNotes: SidebarNoteData[] = [];
        const noteKeys = new Set<string>();

        for (const clusterId of clusterArray) {
          const response = await axios.get(
            `http://127.0.0.1:8000/cluster_sidebar?active_cluster_id=${encodeURIComponent(clusterId)}`,
          );
          const notes = Array.isArray(response.data?.notes) ? response.data.notes : [];
          notes.forEach((note: SidebarNoteData) => {
            if (!noteKeys.has(note.note_key)) {
              allNotes.push(note);
              noteKeys.add(note.note_key);
            }
          });
        }

        setSidebarNotes(allNotes);
        setLoadedSidebarCluster(clusterArray[0]);
      }
    } catch (error) {
      console.error('Error loading sidebar notes:', error);
      setSidebarNotes([]);
      setLoadedSidebarCluster(null);
    } finally {
      setIsLoadingSidebar(false);
    }
  };

  useEffect(() => {
    let active = true;
    fetchSidebar();
    return () => { active = false; };
  }, [selectedClusters, viewMode, allFilteredNotes, dateFrom, dateTo]);


  useEffect(() => {
    if (!pendingScrollNoteKey) return;
    if (!pendingScrollTargetCluster) return;
    if (isLoadingSidebar) return;
    if (loadedSidebarCluster !== pendingScrollTargetCluster) return;

    const byKey = sidebarNotes.find((note) => note.note_key === pendingScrollNoteKey);
    const byTitle = pendingScrollNoteTitle
      ? sidebarNotes.find((note) => note.title === pendingScrollNoteTitle)
      : undefined;
    const matched = byKey || byTitle;

    if (!matched) {
      setPendingScrollNoteKey(null);
      setPendingScrollNoteTitle(null);
      setPendingScrollTargetCluster(null);
      return;
    }

    const element = sidebarCardRefs.current[matched.note_key];
    if (!element) return;
    element.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    setPendingScrollNoteKey(null);
    setPendingScrollNoteTitle(null);
    setPendingScrollTargetCluster(null);
  }, [
    isLoadingSidebar,
    loadedSidebarCluster,
    pendingScrollNoteKey,
    pendingScrollNoteTitle,
    pendingScrollTargetCluster,
    sidebarNotes,
  ]);


  const selectedClusterSummaries = useMemo(() => {
    if (selectedClusters.size > 0) {
      return Array.from(selectedClusters)
        .map((clusterId) => {
          const group = clusterGroups[clusterId];
          return {
            clusterId: clusterId || '?',
            clusterLabel: group?.clusterLabel || clusterId || 'Unknown cluster',
            chunkCount: group?.customdata?.length ?? group?.chunkCount ?? null,
          };
        })
        .sort((a, b) => a.clusterId.localeCompare(b.clusterId, undefined, { numeric: true }));
    }

    if (selectedNode) {
      return [
        {
          clusterId: selectedNode.cluster_id && selectedNode.cluster_id !== '-1' ? selectedNode.cluster_id : '?',
          clusterLabel: selectedNode.cluster_label || 'Unknown cluster',
          chunkCount: selectedNode.total_chunks ?? null,
        },
      ];
    }

    return [] as Array<{ clusterId: string; clusterLabel: string; chunkCount: number | null }>;
  }, [clusterGroups, selectedClusters, selectedNode]);


  const openSidebarNote = useCallback(
   (note: SidebarNoteData, preferredChunkIndex?: number) => {
     // When date range is active and we have cached data for this note, use it directly
     if (allFilteredNotes && (dateFrom || dateTo)) {
       const inClusterChunk = note.chunks.find((chunk) => chunk.in_cluster);
       const fallbackChunk = note.chunks[0];
       const targetCluster = Array.from(selectedClusters)[0] || inClusterChunk?.cluster_id || fallbackChunk?.cluster_id;
       const clusterIdToUse = targetCluster || (inClusterChunk ? inClusterChunk.cluster_id : fallbackChunk?.cluster_id || '-1');

       // Look up cached notes for this cluster
       const cachedNotesForCluster = allFilteredNotes[targetCluster] ?? null;
       if (cachedNotesForCluster) {
         // Find exact note by key
         const cachedNote = cachedNotesForCluster.find(
           (cn: SidebarNoteData) => cn.note_key === note.note_key,
         );
         if (cachedNote) {
           // Find the preferred chunk
           const preferredIdx = preferredChunkIndex ?? inClusterChunk?.chunk_index;
           const chunkToOpen = cachedNote.chunks.find(
             (c: SidebarChunkData) => c.chunk_index === (preferredIdx !== undefined ? preferredIdx : 0),
           ) || cachedNote.chunks[0];
            if (chunkToOpen) {
                 // Construct full note from cache — no API call needed
              setSelectedNode({
                title: cachedNote.title,
                chunk_index: chunkToOpen.chunk_index,
                content: chunkToOpen.text ?? '',
                total_chunks: cachedNote.chunks.length,
                unique_key: cachedNote.note_key,
                cluster_id: targetCluster || '-1',
                display_topic_id: targetCluster || '-1',
                base_topic_id: targetCluster || '-1',
                cluster_label: clusterGroups[targetCluster]?.clusterLabel ?? chunkToOpen.cluster_name ?? 'Unclustered',
                meta_cluster_label: cachedNote.meta_cluster_label ?? undefined,
                dot_color: clusterColorsFromAPI[targetCluster] ?? undefined,
                cluster_color: clusterColorsFromAPI[targetCluster] ?? undefined,
                creation_date: cachedNote.creation_date,
                modification_date: cachedNote.modification_date,
                });
              return;
            }
         }

            // If preferred chunk not in cache, open first available cached chunk for this note
          const cachedFirstChunk = cachedNote?.chunks[0] ?? null;
          if (cachedNote && cachedFirstChunk) {
            setSelectedNode({
              title: cachedNote.title,
              chunk_index: cachedFirstChunk.chunk_index,
              content: cachedFirstChunk.text ?? '',
              total_chunks: cachedNote.chunks.length,
              unique_key: cachedNote.note_key,
              cluster_id: targetCluster || '-1',
              display_topic_id: targetCluster || '-1',
              base_topic_id: targetCluster || '-1',
              cluster_label: clusterGroups[targetCluster]?.clusterLabel ?? cachedFirstChunk.cluster_name ?? 'Unclustered',
              meta_cluster_label: cachedNote.meta_cluster_label ?? undefined,
              dot_color: clusterColorsFromAPI[targetCluster] ?? undefined,
              cluster_color: clusterColorsFromAPI[targetCluster] ?? undefined,
              creation_date: cachedNote.creation_date,
              modification_date: cachedNote.modification_date,
              });
            return;
          }
       }

        // Fallback: if we have the note but not from this cluster's cache, try other cached clusters
       // (This block is intentionally left as a no-op since we need a different approach)
      }

      // Standard path: no date range or no cache — use API
     const inClusterChunk = note.chunks.find((chunk) => chunk.in_cluster);
     const fallbackChunk = note.chunks[0];
     const chunkIndex =
       preferredChunkIndex ??
       inClusterChunk?.chunk_index ??
       fallbackChunk?.chunk_index ??
        0;

     const targetCluster =
       Array.from(selectedClusters)[0] ||
       inClusterChunk?.cluster_id ||
       fallbackChunk?.cluster_id;

     const clusterGroup = targetCluster ? clusterGroups[targetCluster] : null;

     fetchNoteContent(
       note.title,
       chunkIndex,
       fallbackChunk?.cluster_id || undefined,
       clusterGroup?.clusterLabel,
       targetCluster || undefined,
       targetCluster || undefined,
       note.creation_date,
       note.modification_date,
      );
    },
    [clusterGroups, selectedClusters, allFilteredNotes, dateFrom, dateTo, clusterColorsFromAPI],
  );

  const handleActiveRailClick = useCallback((note: SidebarNoteData, chunk: SidebarChunkData) => {
    const uniqueKey = `${note.title}_${chunk.chunk_index}`;
    setHighlightedNodeId(uniqueKey);
    setHoveredId(uniqueKey);
    setHoverSource('list');
    // Select this chunk's cluster as the sole selection
    setSelectedClusters(new Set([chunk.cluster_id]));
    // Ensure the sidebar will scroll to this note after cluster load
    setPendingScrollNoteKey(note.note_key);
    setPendingScrollNoteTitle(note.title);
    setPendingScrollTargetCluster(chunk.cluster_id);
    openSidebarNote(note, chunk.chunk_index);
  }, [openSidebarNote]);

  const handleInactiveRailClickForHistory = useCallback(
    (chunk: SidebarChunkData) => {
      // In history mode, clicking a dash selects that cluster instead of opening the note
      setSelectedClusters(new Set([chunk.cluster_id]));
    },
    [],
  );

  const handleInactiveRailClick = useCallback(
    (note: SidebarNoteData, chunk: SidebarChunkData, e?: React.MouseEvent) => {
      // Immediately scroll the note to the top of the notes list
      const leftContainer = notesListRef.current;
      const cardEl = sidebarCardRefs.current[note.note_key];
      if (leftContainer && cardEl) {
        const cardRect = cardEl.getBoundingClientRect();
        const containerRect = leftContainer.getBoundingClientRect();
        const offsetFromTop = cardRect.top - containerRect.top;
        leftContainer.scrollTop += offsetFromTop;
      }

      // Always select sole cluster — no multi-select
      setSelectedClusters(new Set([chunk.cluster_id]));

      setPendingScrollNoteKey(note.note_key);
      setPendingScrollNoteTitle(note.title);
      setPendingScrollTargetCluster(chunk.cluster_id);

      // After state updates, scroll legend cluster into view (centered)
      setTimeout(() => {
        const legendEl = legendClusterRefs.current[chunk.cluster_id];
        const legendContainer = legendContainerRef.current;
        if (legendEl && legendContainer) {
          const parentRect = legendContainer.getBoundingClientRect();
          const elRect = legendEl.getBoundingClientRect();
          const offset = elRect.top - parentRect.top;
          const target = offset - legendContainer.clientHeight / 2 + elRect.height / 2;
          try {
            legendContainer.scrollTo({ top: target, behavior: 'smooth' });
          } catch (err) {
            legendContainer.scrollTop = target;
          }
        }
      }, 60);
    },
    [],
  );

  const getClusterColor = useCallback(
    (clusterId: string) => {
      return clusterColorsFromMetaTree[clusterId]
        || clusterColorsFromAPI[clusterId]
        || clusterColors[clusterId]
        || '#6b7280';
    },
    [clusterColors, clusterColorsFromAPI, clusterColorsFromMetaTree],
  );

  const displayedSidebarNotes = useMemo(() => {
    const deduped = sidebarNotes.map((note) => {
      const seen = new Set<number>();
      const chunks = note.chunks
        .slice()
        .sort((a, b) => a.chunk_index - b.chunk_index)
        .filter((chunk) => {
          if (seen.has(chunk.chunk_index)) return false;
          seen.add(chunk.chunk_index);
          return true;
        });
      return { ...note, chunks };
    });

    const sorted = deduped.slice();

    if (notesSortMetric === 'search' && searchResults.length > 0) {
      const firstSeenRank = new Map<string, number>();
      searchResults.forEach((r, idx) => {
        const key = `${r.title}`;
        if (!firstSeenRank.has(key)) firstSeenRank.set(key, idx);
      });

      sorted.sort((a, b) => {
        const ra = firstSeenRank.get(a.title);
        const rb = firstSeenRank.get(b.title);
        if (ra !== undefined && rb !== undefined) return ra - rb;
        if (ra !== undefined) return -1;
        if (rb !== undefined) return 1;
        return notesSortDirection === 'asc'
          ? a.title.localeCompare(b.title, undefined, { numeric: true })
          : b.title.localeCompare(a.title, undefined, { numeric: true });
      });
    } else {
      sorted.sort((a, b) => {
        let cmp = 0;
        if (notesSortMetric === 'size') {
          cmp = b.chunks.length - a.chunks.length;
        } else if (notesSortMetric === 'title') {
          cmp = a.title.localeCompare(b.title, undefined, { numeric: true });
        } else {
          const aTs = Date.parse(String(a.modification_date || ''));
          const bTs = Date.parse(String(b.modification_date || ''));
          const safeA = Number.isFinite(aTs) ? aTs : Number.NEGATIVE_INFINITY;
          const safeB = Number.isFinite(bTs) ? bTs : Number.NEGATIVE_INFINITY;
          cmp = safeB - safeA;
        }

        if (cmp === 0 && notesSortMetric !== 'title') {
          cmp = a.title.localeCompare(b.title, undefined, { numeric: true });
        }

        return notesSortDirection === 'asc' ? -cmp : cmp;
      });
    }

    return sorted;
  }, [notesSortDirection, notesSortMetric, sidebarNotes]);

  // ── Sidebar: combined search + date filtering helpers ──
  // When both search and date filters are active, filter the sidebar lists
  // to show only items matching BOTH criteria (intersection).
  const filteredSearchResults = useMemo(() => {
    if (searchResults.length === 0 || !isDateFilterActive || !allFilteredNotes) {
      return displayedSearchResults;
    }
    // Build set of date-filtered note keys
    const dateNoteKeys = new Set<string>();
    const clusters = Object.values(allFilteredNotes);
    for (const noteList of clusters) {
      for (const note of noteList) {
        dateNoteKeys.add(note.note_key);
      }
    }
    // Filter search results: construct backend note_key from properties
    // and match against date-filtered note keys (exact match)
    return displayedSearchResults.filter((r) => {
      const matchingNoteKey = `${r.title}|||${r.creation_date}|||${r.modification_date}`;
      return dateNoteKeys.has(matchingNoteKey);
    });
  }, [displayedSearchResults, searchResults, allFilteredNotes, isDateFilterActive]);

  const filteredSidebarNotes = useMemo(() => {
    if (searchResults.length === 0 || !isDateFilterActive || !allFilteredNotes) {
      return displayedSidebarNotes;
    }
    // Build set of date-filtered note keys
    const dateNoteKeys = new Set<string>();
    const clusters = Object.values(allFilteredNotes);
    for (const noteList of clusters) {
      for (const note of noteList) {
        dateNoteKeys.add(note.note_key);
      }
    }
    // Build set of search note keys using backend-style note_key format
    // (title|||creation_date|||modification_date) instead of extracting from unique_key
    const searchNoteKeys = new Set<string>();
    for (const r of searchResults) {
      const searchNoteKey = `${r.title}|||${r.creation_date}|||${r.modification_date}`;
      searchNoteKeys.add(searchNoteKey);
    }
    // Keep only sidebar notes whose note_key matches both date filter AND search
    return displayedSidebarNotes.filter((n) =>
      dateNoteKeys.has(n.note_key) && searchNoteKeys.has(n.note_key),
    );
  }, [displayedSidebarNotes, searchResults, allFilteredNotes, isDateFilterActive]);

  // Resolve authoritative cluster color from the API for header accent
  const modalClusterKey = selectedNode?.display_topic_id || selectedNode?.cluster_id || '';
  const modalApiColor = modalClusterKey
    ? (clusterColorsFromAPI[modalClusterKey] || selectedNode?.cluster_color || selectedNode?.dot_color || null)
    : null;

  const modalRailChunks = useMemo(() => {
    if (!selectedNode) return [] as SidebarChunkData[];

    const title = selectedNode.title;
    const creationDate = selectedNode.creation_date;
    const modificationDate = selectedNode.modification_date;
    const displayTopicId = selectedNode.display_topic_id;
    const clusterId = selectedNode.cluster_id;

    const noteRows = data
       .filter((row) => {
        if (row.title !== title) return false;
        if (creationDate && row.creation_date !== creationDate) return false;
        if (modificationDate && row.modification_date !== modificationDate) return false;
        return true;
       })
       .sort((a, b) => a.chunk_index - b.chunk_index);

    const seen = new Set<number>();
    const selectedClusterId = displayTopicId || clusterId || '';
    return noteRows
      .filter((row) => {
        if (seen.has(row.chunk_index)) return false;
        seen.add(row.chunk_index);
        return true;
      })
      .map((row) => ({
        chunk_index: row.chunk_index,
        cluster_id: row.display_topic_id || row.cluster_id || '-1',
        cluster_name:
          clusterNameById.get(row.display_topic_id || row.cluster_id || '-1')
          || row.cluster_label
          || 'Unclustered',
        in_cluster: (row.display_topic_id || row.cluster_id || '') === selectedClusterId,
        text: null,
      }));
  }, [clusterNameById, data, selectedNode]);

  const handleModalChunkJump = useCallback(
    (chunkIndexOrChunk: number | SidebarChunkData) => {
      if (!selectedNode) return;
      // Handle both number and chunk object for backward compatibility
      const idx = typeof chunkIndexOrChunk === 'number'
        ? chunkIndexOrChunk
        : chunkIndexOrChunk.chunk_index;
      fetchNoteContent(
        selectedNode.title,
        idx,
        selectedNode.cluster_id,
        selectedNode.cluster_label,
        selectedNode.display_topic_id,
        selectedNode.base_topic_id,
        selectedNode.creation_date,
        selectedNode.modification_date,
      );
    },
    [selectedNode, fetchNoteContent],
  );

  return (
    <div style={{ width: '100vw', height: '100vh', overflow: 'hidden' }}>
      {loading ? (
        <div
          style={{
            display: 'flex',
            justifyContent: 'center',
            alignItems: 'center',
            height: '100%',
            color: '#333',
          }}
        >
          Loading visualization...
        </div>
      ) : (
        <div style={{ display: 'flex', width: '100%', height: '100%' }}>
          {/* Left column: Notes list */}
          <div
            style={{
              width: '26%',
              minWidth: '240px',
              flexShrink: 0,
              display: 'flex',
              flexDirection: 'column',
              borderRight: '1px solid #e0e0e0',
              backgroundColor: '#f9f9f9',
              padding: '10px',
              boxSizing: 'border-box',
              zIndex: 10,
            }}
          >
            {/* Search Bar and such */}

            <div style={{ marginBottom: '15px' }}>
              <div style={{ display: 'flex', gap: '8px' }}>
                  <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
                <input
                  type="text"
                  placeholder="Search..."
                  ref={searchInputRef}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') runSearch();
                  }}
                  style={{
                    flex: 1,
                    padding: '10px',
                    fontSize: '14px',
                    borderRadius: '4px',
                    border: '1px solid #ccc',
                    boxSizing: 'border-box',
                  }}
                />
                <button
                  onClick={runSearch}
                  disabled={isSearching}
                  title="Search"
                  style={{
                    padding: '10px 14px',
                    fontSize: '16px',
                    borderRadius: '4px',
                    border: '1px solid #ccc',
                    backgroundColor: '#3b82f6',
                    color: '#ffffff',
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    minWidth: '44px',
                  }}
                >
                  {isSearching ? (
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                      <circle cx="12" cy="12" r="10" stroke="transparent" strokeWidth="4" />
                      <path d="M12 2a10 10 0 1 1 -10 10" fill="none" stroke="currentColor" strokeWidth="3" strokeDasharray="63" strokeDashoffset="30" style={{animation: "spin 1s linear infinite", transformOrigin: "12px 12px"}} />
                    </svg>
                  ) : (
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                      <circle cx="11" cy="11" r="8" />
                      <line x1="21" y1="21" x2="16.65" y2="16.65" />
                    </svg>
                  )}
                </button>
                  {searchResults.length > 0 && (
                  <button
                    onClick={clearSearch}
                    title="Clear search"
                    style={{
                      padding: '10px 14px',
                      fontSize: '16px',
                      borderRadius: '4px',
                      border: '1px solid #ccc',
                      backgroundColor: '#f3f4f6',
                      color: '#6b7280',
                      cursor: 'pointer',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      minWidth: '44px',
                    }}
                  >
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                      <line x1="18" y1="6" x2="6" y2="18" />
                      <line x1="6" y1="6" x2="18" y2="18" />
                    </svg>
                  </button>
                )}
              </div>
              {/* Search query indicator — shown when a search is active */}
              {(searchResults.length > 0 || (savedSearchQuery && searchResults.length === 0)) && (
                <div
                  style={{
                    marginTop: '8px',
                    padding: '6px 10px',
                    borderRadius: '6px',
                    backgroundColor: '#eff6ff',
                    border: '1px solid #bfdbfe',
                    fontSize: '12px',
                    color: '#1e40af',
                    fontWeight: 500,
                  }}
                >
                  showing results for "{savedSearchQuery}"
                </div>
              )}
              {selectedClusterSummaries.length > 0 && (
                <div
                  style={{
                    marginTop: '8px',
                    padding: '8px 10px',
                    borderRadius: '6px',
                    backgroundColor: '#f3f4f6',
                    border: '1px solid #e5e7eb',
                    fontSize: '12px',
                    lineHeight: 1.4,
                    color: '#1f2937',
                  }}
                >
                  <div style={{ fontWeight: 700, marginBottom: '6px' }}>Selected Cluster</div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                    {selectedClusterSummaries.map((summary) => {
                      const tint = clusterTints[summary.clusterId] || '#f3f4f6';
                      const border = clusterOpaqueTints[summary.clusterId] || '#e5e7eb';
                      return (
                        <div
                          key={summary.clusterId}
                          style={{
                            display: 'flex',
                            alignItems: 'flex-start',
                            gap: '8px',
                            backgroundColor: tint,
                            border: `1px solid ${border}`,
                            padding: '6px 8px',
                            borderRadius: '6px',
                          }}
                        >
                          <div style={{ fontWeight: 700, flexShrink: 0 }}>#{summary.clusterId}</div>
                          <div
                            style={{
                              flex: 1,
                              color: '#4b5563',
                              wordBreak: 'break-word',
                              whiteSpace: 'normal',
                              lineHeight: 1.3,
                              minWidth: 0,
                            }}
                          >
                            {summary.clusterLabel}
                          </div>
                          {summary.chunkCount != null && (
                            <div
                              style={{
                                flexShrink: 0,
                                marginLeft: 'auto',
                                color: '#9ca3af',
                                fontSize: '11px',
                                whiteSpace: 'nowrap',
                              }}
                            >
                              {summary.chunkCount} chunks
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>

            {/* Sort buttons */}
            <div style={{ display: 'flex', gap: '6px', marginTop: '10px', flexWrap: 'wrap' }}>
              <button
                onClick={() => { setNotesSortMetric('modified'); setNotesSortDirection(notesSortDirection === 'asc' ? 'desc' : 'asc'); }}
                style={{
                  padding: '5px 10px',
                  fontSize: '12px',
                  borderRadius: '4px',
                  border: '1px solid #d1d5db',
                  backgroundColor: notesSortMetric === 'modified' ? '#3b82f6' : '#ffffff',
                  color: notesSortMetric === 'modified' ? '#ffffff' : '#374151',
                  cursor: 'pointer',
                }}
                title={notesSortDirection === 'asc' ? 'Sort by Date: Ascending (click to flip)' : 'Sort by Date: Descending (click to flip)'}
              >
                Sort by Date {notesSortDirection === 'asc' ? '↑' : '↓'}
              </button>
              <button
                onClick={() => { setNotesSortMetric('title'); setNotesSortDirection(notesSortDirection === 'asc' ? 'desc' : 'asc'); }}
                style={{
                  padding: '5px 10px',
                  fontSize: '12px',
                  borderRadius: '4px',
                  border: '1px solid #d1d5db',
                  backgroundColor: notesSortMetric === 'title' ? '#3b82f6' : '#ffffff',
                  color: notesSortMetric === 'title' ? '#ffffff' : '#374151',
                  cursor: 'pointer',
                }}
                title={notesSortDirection === 'asc' ? 'Sort by Title: Ascending (click to flip)' : 'Sort by Title: Descending (click to flip)'}
              >
                Sort by Title {notesSortDirection === 'asc' ? '↑' : '↓'}
              </button>
              {searchResults.length > 0 && (
                <button
                  onClick={() => { setNotesSortMetric('search'); setNotesSortDirection('asc'); }}
                  style={{
                    padding: '5px 10px',
                    fontSize: '12px',
                    borderRadius: '4px',
                    border: notesSortMetric === 'search' ? '1px solid #3b82f6' : '1px solid #d1d5db',
                    backgroundColor: notesSortMetric === 'search' ? '#3b82f6' : '#ffffff',
                    color: notesSortMetric === 'search' ? '#ffffff' : '#374151',
                    cursor: 'pointer',
                  }}
                  title="Sort by Search Order (order results appear in)"
                >
                  Sort by Search Order
                </button>
              )}
            </div>

            <div ref={notesListRef} style={{ flex: 1, overflowY: 'auto', display: 'block' }}>
              {(searchResults.length === 0 && (searchInputRef.current?.value?.trim() ?? "") && !isSearching) && (
                <div style={{ color: '#666', fontStyle: 'italic', padding: '10px' }}>No results found.</div>
              )}
              {dateFrom && dateTo && selectedClusters.size > 0 && allFilteredNotes !== null && (filteredSearchResults.length === 0 && filteredSidebarNotes.length === 0) && (
                <div style={{ color: '#666', fontStyle: 'italic', padding: '10px' }}>
                  No notes were interacted with in this date range for the selected cluster.
                </div>
              )}
              {filteredSearchResults.map((result) => {
                const resultClusterKey = result.display_topic_id || result.cluster_id || '-1';
                const preview = (result.preview || '').trim();
                const isHovered = hoveredId === result.unique_key;
                const pointMatch = data.find((d) => d.unique_key === result.unique_key);
                // Use API colors for search snippet backgrounds in the left column
                const resolvedColor = clusterColorsFromMetaTree[resultClusterKey]
                  || clusterColorsFromAPI[resultClusterKey]
                  || clusterColors[resultClusterKey];
                const apiTint = resolvedColor ? mixColorWithWhite(resolvedColor, 0.82) : undefined;
                return (
                  <div
                    key={result.unique_key}
                    onMouseEnter={() => {
                      setHoveredId(result.unique_key);
                      setHoverSource('list');
                    }}
                    onMouseLeave={() => {
                      setHoveredId(null);
                      setHoverSource(null);
                    }}
                    onClick={() =>
                      fetchNoteContent(
                        result.title,
                        result.chunk_index,
                        result.cluster_id,
                        result.cluster_label,
                        result.display_topic_id,
                        result.base_topic_id,
                        pointMatch?.creation_date,
                        pointMatch?.modification_date,
                      )
                    }
                    style={{
                      padding: '12px',
                      marginBottom: '8px',
                      borderRadius: '6px',
                      backgroundColor: apiTint || clusterTints[resultClusterKey] || 'white',
                      border: '1px solid #eee',
                      cursor: 'pointer',
                      transition: 'transform 0.15s ease, box-shadow 0.15s ease',
                      transform: isHovered ? 'scale(1.015)' : 'scale(1)',
                      transformOrigin: 'left center',
                      boxShadow: isHovered ? '0 6px 12px rgba(0,0,0,0.12)' : '0 1px 2px rgba(0,0,0,0.05)',
                      overflowWrap: 'anywhere',
                      wordBreak: 'break-word',
                      position: 'relative',
                    }}
                  >
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setSelectedSearchNotes((prev) => {
                          const next = new Set(prev);
                          if (next.has(result.unique_key)) next.delete(result.unique_key);
                          else next.add(result.unique_key);
                          return next;
                        });
                      }}
                      aria-pressed={selectedSearchNotes.has(result.unique_key)}
                      style={{
                        position: 'absolute',
                        left: 8,
                        top: 8,
                        width: 18,
                        height: 18,
                        borderRadius: 4,
                        border: '1px solid rgba(0,0,0,0.12)',
                        background: selectedSearchNotes.has(result.unique_key) ? '#fde68a' : 'transparent',
                        cursor: 'pointer',
                      }}
                      title={selectedSearchNotes.has(result.unique_key) ? 'Deselect for similarity' : 'Select for similarity'}
                    />
                    <div style={{ fontWeight: 'bold', marginBottom: '4px', color: 'black' }}>
                      {result.title}
                      <span
                        style={{
                          fontWeight: 'normal',
                          color: '#555',
                          fontSize: '0.85em',
                          marginLeft: '6px',
                        }}
                      >
                        (Chunk {result.chunk_index + 1} of {result.total_chunks || '?'})
                      </span>
                      {pointMatch?.modification_date && (
                        <span style={{ float: 'right', fontSize: '0.8em', color: '#666' }}>{formatDateMMDDYYYY(pointMatch.modification_date)}</span>
                      )}
                    </div>
                    <div
                      style={{
                        fontSize: '0.8em',
                        color: '#444',
                        marginBottom: '6px',
                        fontStyle: 'italic',
                      }}
                    >
                      Cluster{' '}
                      {result.cluster_id && result.cluster_id !== '-1' ? result.cluster_id : '?'}:{' '}
                      {result.cluster_label}
                    </div>
                    <div style={{ fontSize: '12px', color: '#555', lineHeight: 1.35 }}>
                      {preview.slice(0, 180)}
                      {preview.length > 180 ? '...' : ''}
                    </div>
                  </div>
                );
              })}
              {filteredSidebarNotes.map((note) => (
                <div
                  key={note.note_key}
                  ref={(el) => {
                    sidebarCardRefs.current[note.note_key] = el;
                  }}
                  onClick={(e) => {
                    if (selectedClusters.size === 0 && note.chunks.length > 0) {
                      e.stopPropagation();
                      handleInactiveRailClick(note, note.chunks[0]);
                    }
                  }}
                  style={{
                    padding: '10px',
                    marginBottom: '8px',
                    borderRadius: '8px',
                    border: '1px solid #e5e7eb',
                    backgroundColor: '#ffffff',
                    boxShadow: '0 1px 2px rgba(0,0,0,0.05)',
                    cursor: selectedClusters.size === 0 ? 'pointer' : 'default',
                  }}
                >
                  <div
                   style={{
                     padding: 0,
                     margin: 0,
                     fontWeight: 700,
                     color: '#111827',
                     textAlign: 'left',
                     width: '100%',
                     overflowWrap: 'anywhere',
                     userSelect: 'none',
                    }}
                   title={note.title}
                  >
                   <span>{note.title}</span>
                   {note.modification_date ? (
                     <span style={{ marginLeft: 8, fontWeight: 500, color: '#6b7280', fontSize: '0.85em' }}>
                       {formatDateMMDDYYYY(note.modification_date)}
                     </span>
                   ) : null}
                  </div>

                  {note.chunks.length > 1 && (
                    (() => {
                      const isSameAsSelected = !!selectedNode
                        && selectedNode.title === note.title
                        && selectedNode.creation_date === note.creation_date
                        && selectedNode.modification_date === note.modification_date;
                      const activeClusterIds = isSameAsSelected
                        ? new Set([selectedNode!.display_topic_id || selectedNode!.cluster_id || ''])
                        : selectedClusters;
                      const currentChunkIndex = isSameAsSelected ? selectedNode!.chunk_index : null;
                      return (
                        <SegmentedRail
                          chunks={note.chunks}
                          activeClusterIds={activeClusterIds}
                          currentChunkIndex={currentChunkIndex}
                          getClusterColor={getClusterColor}
                          onActiveDotClick={(chunk, _e) => handleActiveRailClick(note, chunk)}
                          onInactiveDashClick={(chunk, e) => handleInactiveRailClick(note, chunk, e)}
                        />
                      );
                    })()
                  )}

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                    {(() => {
                      const rows: React.ReactNode[] = [];
                      let i = 0;
                      while (i < note.chunks.length) {
                        const chunk = note.chunks[i];
                        if (chunk.in_cluster) {
                          const preview = (chunk.text || '').trim() || '(Empty chunk)';
                          // Resolve cluster color from the API so it matches the right column
                          const resolvedColor = clusterColorsFromMetaTree[chunk.cluster_id]
                            || clusterColorsFromAPI[chunk.cluster_id]
                            || clusterColors[chunk.cluster_id]
                            || '#f3f4f6';
                          const lightenedColor = new THREE.Color(resolvedColor).lerp(new THREE.Color('#ffffff'), 0.75).getStyle();
                          rows.push(
                            <button
                              type="button"
                              key={`snippet-${note.note_key}-${chunk.chunk_index}`}
                              onClick={() => openSidebarNote(note, chunk.chunk_index)}
                              style={{
                                border: `1px solid ${resolvedColor}`,
                                background: lightenedColor,
                                borderRadius: '6px',
                                padding: '6px 8px',
                                cursor: 'pointer',
                                textAlign: 'left',
                                color: '#374151',
                                fontSize: '12px',
                                lineHeight: 1.35,
                                whiteSpace: 'normal',
                                overflowWrap: 'anywhere',
                                wordBreak: 'break-word',
                              }}
                              title={`Open chunk ${chunk.chunk_index + 1}`}
                            >
                              <strong>Chunk {chunk.chunk_index + 1}:</strong> {preview.slice(0, 180)}
                              {preview.length > 180 ? '...' : ''}
                            </button>,
                          );
                          i += 1;
                          continue;
                        }

                        let gapCount = 0;
                        while (i < note.chunks.length && !note.chunks[i].in_cluster) {
                          gapCount += 1;
                          i += 1;
                        }

                        rows.push(
                          <div
                            key={`gap-${note.note_key}-${i}-${gapCount}`}
                            style={{
                              fontSize: '11px',
                              color: '#6b7280',
                              fontStyle: 'italic',
                              padding: '2px 4px',
                            }}
                          >
                            --- {gapCount} Chunks ---
                          </div>,
                        );
                      }
                      return rows;
                    })()}
                  </div>
                </div>
              ))}
            </div>
          </div>


           {/* Center column: Date range + SpatialClusterCanvas */}
           <div style={{
            flex: 1,
            minWidth: '200px',
            display: 'flex',
            flexDirection: 'column',
            minHeight: 0,
            borderLeft: '1px solid #e0e0e0',
            borderRight: '1px solid #e0e0e0',
            backgroundColor: '#f9f9f9',
            padding: '10px',
            boxSizing: 'border-box',
           }}>
             <div style={{
              fontSize: '13px',
              fontWeight: 700,
              color: '#1f2937',
              marginBottom: '8px',
              textAlign: 'center',
              flexShrink: 0,
             }}>
              Spatial Clusters
             </div>

             {/* Date Range Input */}
             <div style={{
              display: 'flex',
              alignItems: 'center',
              gap: '8px',
              marginBottom: '12px',
              padding: '8px 10px',
              backgroundColor: '#ffffff',
              borderRadius: '6px',
              border: '1px solid #e5e7eb',
             }}>
               <span style={{ fontSize: '11px', color: '#6b7280', fontWeight: 600 }}>Date Range:</span>
               <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                 <label htmlFor="date-from" style={{ fontSize: '10px', color: '#9ca3af' }}>From</label>
                 <input
                  id="date-from"
                  type="date"
                  value={dateFrom}
                  onChange={(e) => setDateFrom(e.target.value)}
                  style={{
                    fontSize: '11px',
                    padding: '2px 4px',
                    borderRadius: '4px',
                    border: '1px solid #d1d5db',
                    backgroundColor: '#f9fafb',
                   }}
                 />
               </div>
               <span style={{ fontSize: '10px', color: '#9ca3af' }}>→</span>
               <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                 <label htmlFor="date-to" style={{ fontSize: '10px', color: '#9ca3af' }}>To</label>
                 <input
                  id="date-to"
                  type="date"
                  value={dateTo}
                  onChange={(e) => setDateTo(e.target.value)}
                  style={{
                    fontSize: '11px',
                    padding: '2px 4px',
                    borderRadius: '4px',
                    border: '1px solid #d1d5db',
                    backgroundColor: '#f9fafb',
                   }}
                 />
               </div>
               {(dateFrom || dateTo) && (
                 <button
                  onClick={() => { setDateFrom(''); setDateTo(''); }}
                  style={{
                    fontSize: '10px',
                    padding: '2px 6px',
                    borderRadius: '4px',
                    border: '1px solid #d1d5db',
                    backgroundColor: '#ffffff',
                    color: '#6b7280',
                    cursor: 'pointer',
                   }}
                 >
                  Clear
                 </button>
               )}
              <span style={{ fontSize: '11px', color: '#6b7280', fontWeight: 600 }}>{spatialMetaClusters.length} metaclusters · {spatialMetaClusters.flatMap(m => m.clusters).length} clusters</span>
             </div>

             <div style={{
               flex: 1,
               minHeight: 0,
               minWidth: 0,
              }}>
                <SpatialClusterCanvas
                 data={data}
                 metaClusters={spatialMetaClusters}
                 selectedClusterId={selectedClusters.size > 0 ? Array.from(selectedClusters)[0] : null}
                 onSelectCluster={(clusterId) => {
                   setSelectedClusters(clusterId ? new Set([clusterId]) : new Set());
                  }}
                 searchMatches={spatialSearchMatches}
                 isSearchActive={(!!(searchInputRef.current?.value?.trim()) || isDateFilterActive) && searchResults.length > 0 && selectedClusters.size === 0}
                  isDateFilterActive={isDateFilterActive}
                  clusterVisibleNoteCounts={clusterVisibleNoteCounts}
                  visibleNoteKeys={visibleNoteKeys}
                  searchQueryText={savedSearchQuery}
                />
              </div>
          </div>





          {/* Modal Popup for Note Content */}
          {selectedNode && (
            <div
              style={{
                position: 'fixed',
                top: 0,
                left: 0,
                right: 0,
                bottom: 0,
                backgroundColor: 'rgba(0, 0, 0, 0.4)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                zIndex: 9999,
                pointerEvents: 'auto',
              }}
              onClick={closePopup}
            >
              <div
                style={{
                  position: 'relative',
                  width: 'min(520px, 90vw)',
                  maxHeight: '80vh',
                  backgroundColor: '#fff',
                  borderRadius: '12px',
                  boxShadow: '0 20px 60px rgba(0, 0, 0, 0.3)',
                  display: 'flex',
                  flexDirection: 'column',
                  overflow: 'hidden',
                  pointerEvents: 'auto',
                }}
                onClick={(e) => e.stopPropagation()}
              >
                {/* Close button (X) in upper right */}
                <button
                  type="button"
                  onClick={closePopup}
                  style={{
                    position: 'absolute',
                    top: '10px',
                    right: '10px',
                    width: '32px',
                    height: '32px',
                    borderRadius: '6px',
                    border: 'none',
                    backgroundColor: 'transparent',
                    color: '#6b7280',
                    fontSize: '18px',
                    fontWeight: 700,
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    padding: 0,
                    zIndex: 10,
                  }}
                  onMouseEnter={(e) => { e.currentTarget.style.backgroundColor = '#f3f4f6'; e.currentTarget.style.color = '#111827'; }}
                  onMouseLeave={(e) => { e.currentTarget.style.backgroundColor = 'transparent'; e.currentTarget.style.color = '#6b7280'; }}
                  title="Close"
                >
                  ×
                </button>

                {/* Header with cluster color accent */}
                <div style={{
                  padding: '16px 16px 12px 16px',
                  borderBottom: `1px solid ${modalApiColor ? mixColorWithWhite(modalApiColor, 0.85) : '#e5e7eb'}`,
                  backgroundColor: modalApiColor
                    ? mixColorWithWhite(modalApiColor, 0.88)
                    : '#f9fafb',
                }}>
                  <div style={{
                    fontWeight: 700,
                    fontSize: '15px',
                    color: '#111827',
                    marginBottom: '4px',
                    overflow: 'hidden',
                    textOverflow: 'ellipsis',
                    whiteSpace: 'nowrap',
                  }}>
                    {selectedNode.title}
                  </div>

                  {/* Thin colored accent bar at top of header */}
                  {modalApiColor && (
                    <div style={{
                      position: 'absolute',
                      top: 0,
                      left: 0,
                      right: 0,
                      height: '3px',
                      backgroundColor: modalApiColor,
                    }} />
                  )}

                   {/* MetaCluster and Cluster info */}
                   {selectedNode.meta_cluster_label && (
                     <div style={{
                       fontSize: '12px',
                       color: '#6b7280',
                       marginBottom: '2px',
                      }}>
                       <span style={{ fontWeight: 600 }}>MetaCluster:</span>{' '}
                       <span style={{
                        color: selectedNode.cluster_color || '#4b5563',
                        fontWeight: 600,
                       }}>
                        {selectedNode.meta_cluster_label}
                       </span>
                     </div>
                   )}
                    <div style={{
                    fontSize: '12px',
                    color: '#6b7280',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '4px',
                    }}>
                      {selectedNode.display_topic_id && selectedNode.display_topic_id !== '-1' && (
                        <span>
                         Cluster <strong>{selectedNode.display_topic_id}</strong>:{' '}
                        </span>
                      )}
                     <span style={{
                      color: selectedNode.cluster_color || '#4b5563',
                      fontWeight: 600,
                     }}>
                      {selectedNode.cluster_label}
                     </span>
                     <span>Chunk {selectedNode.chunk_index + 1} of {selectedNode.total_chunks}</span>
                   </div>

                  {/* Dot/Dash Segmented Rail for cluster navigation in modal */}
                  {modalRailChunks.length > 0 && (
                    <SegmentedRail
                      chunks={modalRailChunks}
                      activeClusterIds={new Set([selectedNode.display_topic_id || selectedNode.cluster_id || ''])}
                      currentChunkIndex={selectedNode.chunk_index}
                      getClusterColor={(clusterId) => clusterColorsFromMetaTree[clusterId]
                        || clusterColorsFromAPI[clusterId]
                        || clusterColors[clusterId]
                        || '#6b7280'}
                      onActiveDotClick={(chunk) => handleModalChunkJump(chunk.chunk_index)}
                      onInactiveDashClick={(chunk) => {
                        // Clicking a dash: select that cluster, navigate to the chunk
                        setSelectedClusters(new Set([chunk.cluster_id]));
                        fetchNoteContent(
                          selectedNode.title,
                          chunk.chunk_index,
                          selectedNode.cluster_id,
                          selectedNode.cluster_label,
                          chunk.cluster_id,
                          selectedNode.base_topic_id,
                          selectedNode.creation_date,
                          selectedNode.modification_date,
                        );
                      }}
                    />
                  )}
                </div>

                {/* Navigation and Content */}
                <div style={{
                  flex: 1,
                  overflowY: 'auto',
                  padding: '16px',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '12px',
                }}>
                  {/* Navigation buttons */}
                  <div style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                  }}>
                    <button
                      type="button"
                      onClick={handlePrevChunk}
                      style={{
                        padding: '8px 16px',
                        borderRadius: '6px',
                        border: '1px solid #d1d5db',
                        backgroundColor: '#fff',
                        cursor: 'pointer',
                        fontSize: '13px',
                        fontWeight: 600,
                      }}
                    >
                      ← Previous
                    </button>
                    <span style={{ fontSize: '12px', color: '#6b7280' }}>
                      {selectedNode.chunk_index + 1} / {selectedNode.total_chunks}
                    </span>
                    <button
                      type="button"
                      onClick={handleNextChunk}
                      style={{
                        padding: '8px 16px',
                        borderRadius: '6px',
                        border: '1px solid #d1d5db',
                        backgroundColor: '#fff',
                        cursor: 'pointer',
                        fontSize: '13px',
                        fontWeight: 600,
                      }}
                    >
                      Next →
                    </button>
                  </div>

                  {/* Content area */}
                  <div style={{
                    flex: 1,
                    overflowY: 'auto',
                    fontSize: '13px',
                    lineHeight: '1.6',
                    color: '#374151',
                    whiteSpace: 'pre-wrap',
                    wordBreak: 'break-word',
                  }}>
                    {isLoadingContent ? (
                      <div style={{ textAlign: 'center', padding: '20px', color: '#9ca3af' }}>
                        Loading...
                      </div>
                    ) : (
                      <NoteContentDisplay text={selectedNode.content || ''} />
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
