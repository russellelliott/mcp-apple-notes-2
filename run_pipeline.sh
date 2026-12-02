#!/bin/bash
set -e

# Store the root directory
ROOT_DIR="$(pwd)"

# Parse --quick-sort flag
QUICK_SORT=false
for arg in "$@"; do
  if [ "$arg" = "--quick-sort" ]; then
    QUICK_SORT=true
  fi
done

if $QUICK_SORT; then
  # ─── Quick-sort pipeline ────────────────────────────────────────
  echo "Starting quick-sort pipeline..."

  # 1. Fetch new/modified notes (CLI handles chunking + embedding)
  echo "Running server CLI..."
  cd "$ROOT_DIR/server"
  bun cli.ts --mode=incremental-since

  # 2. Quick-sort: assign new chunks to existing clusters (NO Ollama, NO splitting)
  echo "Running quick-sort (incremental cluster assignment)..."
  cd "$ROOT_DIR/backend/analysis"
  python incremental_quick_sort.py

  # 3. Create FTS (full-text search) indexes
  echo ""
  echo "Creating FTS (full-text search) indexes..."
  cd "$ROOT_DIR"
  python3 backend/scripts/create_inverted_index.py

  echo "Quick-sort pipeline finished."
else
  # ─── Full rebuild pipeline (existing behaviour) ─────────────────
  echo "Starting pipeline..."

  # 1. Run bun cli.ts --mode=incremental-since from server folder
  echo "Running server CLI..."
  cd "$ROOT_DIR/server"
  bun cli.ts --mode=incremental-since

  # 2. Run backend/analysis/run_bertopic.py
  echo "Running BERTopic analysis..."
  cd "$ROOT_DIR/backend/analysis"
  python run_bertopic.py

  # 3. Run backend/analysis/load_topic_model.py
  echo "Running topic-generation utilities (load saved model)..."
  python load_topic_model.py

  echo "Topic generation step finished."

  # 4. Create FTS (full-text search) indexes before BERTopic
  echo ""
  echo "Creating FTS (full-text search) indexes..."
  cd "$ROOT_DIR"
  python3 backend/scripts/create_inverted_index.py

  echo "Pipeline finished successfully."
fi
