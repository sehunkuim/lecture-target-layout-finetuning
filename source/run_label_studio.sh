#!/usr/bin/env bash
# Label Studio 실행 (로컬 이미지 서빙 켜짐).
# 이미지가 outputs/images 아래에 있으므로 그 경로를 document root 로 지정한다.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$ROOT/outputs/images"
# 데이터(프로젝트/계정) 저장 위치 — 프로젝트 폴더 안에 보관
export LABEL_STUDIO_BASE_DATA_DIR="$ROOT/.label_studio_data"
mkdir -p "$LABEL_STUDIO_BASE_DATA_DIR"

echo "이미지 루트 : $LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT"
echo "LS 데이터   : $LABEL_STUDIO_BASE_DATA_DIR"
echo "브라우저에서 http://localhost:8080 접속"
exec "$ROOT/.ls_venv/bin/label-studio" start --port 8080
