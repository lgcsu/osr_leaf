#!/usr/bin/env bash
# Label Studio in Docker, for drawing boxes on local images. Nothing here is specific to this project:
# point LS_HOME somewhere else to reuse it.
#
#   scripts/labelstudio.sh up                     start the container (pulls the image the first time), wait until it answers
#   scripts/labelstudio.sh status                 container state, URL, login, projects
#   scripts/labelstudio.sh project TITLE CONFIG.xml TASKS.json SUBDIR
#                                              create a project: labeling config + tasks + a Local Files storage for
#                                              LS_HOME/files/SUBDIR (the images the tasks point at)
#   scripts/labelstudio.sh export ID [FORMAT] [OUT]
#                                              save a project's annotations. FORMAT: JSON_MIN (default), JSON, COCO, ...
#   scripts/labelstudio.sh logs                   follow the container log
#   scripts/labelstudio.sh down                   stop and remove the container (annotations stay in LS_HOME/data)
#
# Layout:
#   LS_HOME/data/            Label Studio's own state: sqlite database, exports. Keep it: it holds the annotations.
#   LS_HOME/files/SUBDIR/    images to annotate, mounted read-only. A task refers to one as
#                            /data/local-files/?d=SUBDIR/path/in/there.jpg
#
# Checked against Label Studio 1.23.0 (2026-12-11):
#   - a /data/local-files/ URL returns 404 until the project has a Local Files storage covering that folder,
#     which is why `project` creates one
#   - <RectangleLabels value="$field"/> takes its label list from each task's data ("dynamic labels")
#   - JSON_MIN export gives x / y / width / height in PERCENT of the image, plus original_width / original_height,
#     so boxes drawn on a downsized copy map straight back to the full-size photo
#
# Knobs (environment variables):
#   LS_HOME      default <project>/img_processing/label-studio
#   LS_PORT      default 8080. Published on 127.0.0.1 only: not reachable from other machines
#   LS_NAME      container name, default label-studio
#   LS_IMAGE     default heartexlabs/label-studio:latest
#   LS_USER / LS_PASSWORD / LS_TOKEN    the login created on first start, and its API token.
#                The defaults are fine for a localhost-only instance; change them before exposing the port.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LS_HOME="${LS_HOME:-$ROOT/img_processing/label-studio}"
LS_PORT="${LS_PORT:-8080}"
LS_NAME="${LS_NAME:-label-studio}"
LS_IMAGE="${LS_IMAGE:-heartexlabs/label-studio:latest}"
LS_USER="${LS_USER:-annotator@localhost}"
LS_PASSWORD="${LS_PASSWORD:-local-annotator}"
LS_TOKEN="${LS_TOKEN:-localannotatortoken00000000000000000000}"

URL="http://127.0.0.1:${LS_PORT}"
FILES_IN_CONTAINER=/label-studio/files

say() { echo "==> $*"; }

# api METHOD PATH [curl args...]: call the API with the token; prints the body, fails on an HTTP error
api() {
    local method="$1" path="$2"
    shift 2
    curl --silent --show-error --fail-with-body -X "$method" \
        -H "Authorization: Token ${LS_TOKEN}" "$@" "${URL}${path}"
}

running() { [ "$(docker inspect -f '{{.State.Running}}' "$LS_NAME" 2>/dev/null)" = "true" ]; }

need_running() {
    running || { echo "Label Studio is not running: scripts/labelstudio.sh up" >&2; exit 1; }
}

cmd_up() {
    if running; then
        say "already running: $URL"
        return 0
    fi
    say "folders"
    mkdir -pv "$LS_HOME/data" "$LS_HOME/files"
    # a stopped container of the same name would block `docker run`
    if docker inspect "$LS_NAME" >/dev/null 2>&1; then
        say "removing the stopped container $LS_NAME"
        docker rm "$LS_NAME"
    fi
    say "starting $LS_IMAGE as $LS_NAME on $URL"
    echo "    data:  $LS_HOME/data"
    echo "    files: $LS_HOME/files  (read-only in the container)"
    # --user: run as me, so everything written to data/ is mine and not owned by the image's own user
    # LOCAL_FILES_*: let Label Studio serve the mounted images
    # ENABLE_LEGACY_API_TOKEN: the fixed token above is a "legacy" token, off by default in recent versions
    docker run --detach --name "$LS_NAME" \
        --user "$(id -u):$(id -g)" \
        --publish "127.0.0.1:${LS_PORT}:8080" \
        --volume "$LS_HOME/data:/label-studio/data" \
        --volume "$LS_HOME/files:${FILES_IN_CONTAINER}:ro" \
        --env LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \
        --env LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$FILES_IN_CONTAINER" \
        --env LABEL_STUDIO_USERNAME="$LS_USER" \
        --env LABEL_STUDIO_PASSWORD="$LS_PASSWORD" \
        --env LABEL_STUDIO_USER_TOKEN="$LS_TOKEN" \
        --env LABEL_STUDIO_ENABLE_LEGACY_API_TOKEN=true \
        "$LS_IMAGE"
    say "waiting for it to answer (first start runs database migrations, about a minute)"
    if ! curl --silent --output /dev/null --retry 60 --retry-delay 3 --retry-all-errors --retry-connrefused "$URL/health"; then
        echo "it did not come up. Last log lines:" >&2
        docker logs --tail 30 "$LS_NAME" >&2
        exit 1
    fi
    say "up: $(api GET /api/version | python3 -c 'import json, sys; print("Label Studio", json.load(sys.stdin)["release"])')"
    echo "    open:     $URL"
    echo "    login:    $LS_USER"
    echo "    password: $LS_PASSWORD"
}

cmd_down() {
    if docker inspect "$LS_NAME" >/dev/null 2>&1; then
        say "stopping and removing $LS_NAME"
        docker rm --force "$LS_NAME"
        echo "    annotations are still in $LS_HOME/data"
    else
        say "no container named $LS_NAME"
    fi
}

cmd_status() {
    say "container"
    docker ps --all --filter "name=^${LS_NAME}$" --format '    {{.Names}}  {{.Image}}  {{.Status}}  {{.Ports}}'
    if ! running; then
        echo "    not running"
        return 0
    fi
    echo "    open:  $URL    login: $LS_USER / $LS_PASSWORD"
    echo "    data:  $LS_HOME/data  ($(du -sh "$LS_HOME/data" 2>/dev/null | cut -f1))"
    echo "    files: $LS_HOME/files  ($(du -sh "$LS_HOME/files" 2>/dev/null | cut -f1))"
    say "projects"
    api GET "/api/projects?page_size=100" | python3 -c '
import json, sys
rows = json.load(sys.stdin)["results"]
if not rows:
    print("    none")
for p in rows:
    print("    id {id}: {title}   tasks {task_number}, with annotations {num_tasks_with_annotations}".format(**p))
'
}

cmd_project() {
    [ $# -eq 4 ] || { echo "usage: scripts/labelstudio.sh project TITLE CONFIG.xml TASKS.json SUBDIR" >&2; exit 1; }
    local title="$1" config="$2" tasks="$3" subdir="$4"
    need_running
    [ -f "$config" ] || { echo "no labeling config at $config" >&2; exit 1; }
    [ -f "$tasks" ] || { echo "no tasks file at $tasks" >&2; exit 1; }
    [ -d "$LS_HOME/files/$subdir" ] || { echo "no image folder at $LS_HOME/files/$subdir" >&2; exit 1; }

    say "creating project \"$title\" with the labeling config $config"
    local body id
    body=$(python3 -c 'import json, sys; print(json.dumps({"title": sys.argv[1], "label_config": open(sys.argv[2]).read()}))' "$title" "$config")
    id=$(api POST /api/projects/ -H 'Content-Type: application/json' --data "$body" \
        | python3 -c 'import json, sys; print(json.load(sys.stdin)["id"])')
    echo "    project id: $id"

    say "adding a Local Files storage for $LS_HOME/files/$subdir (without it the image URLs return 404)"
    body=$(python3 -c 'import json, sys; print(json.dumps({"project": int(sys.argv[1]), "title": sys.argv[2], "path": sys.argv[3], "use_blob_urls": False}))' \
        "$id" "$subdir" "$FILES_IN_CONTAINER/$subdir")
    api POST /api/storages/localfiles/ -H 'Content-Type: application/json' --data "$body" \
        | python3 -c 'import json, sys; s = json.load(sys.stdin); print("    storage id:", s["id"], " path:", s["path"])'

    say "importing tasks from $tasks ($(du -h "$tasks" | cut -f1))"
    api POST "/api/projects/$id/import" -H 'Content-Type: application/json' --data-binary "@$tasks" \
        | python3 -c 'import json, sys; r = json.load(sys.stdin); print("    tasks imported:", r["task_count"])'

    say "checking that the image of the first task loads"
    local first
    first=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))[0]["data"]["image"])' "$tasks")
    curl --silent --output /dev/null --write-out "    $first -> HTTP %{http_code}, %{size_download} bytes\n" \
        -H "Authorization: Token ${LS_TOKEN}" "${URL}${first}"

    say "done: $URL/projects/$id/data"
}

cmd_export() {
    [ $# -ge 1 ] || { echo "usage: scripts/labelstudio.sh export ID [FORMAT] [OUT]" >&2; exit 1; }
    local id="$1" format="${2:-JSON_MIN}"
    local ext=json
    [ "$format" = "JSON" ] || [ "$format" = "JSON_MIN" ] || ext=zip
    local out="${3:-$LS_HOME/export_project${id}_${format}.${ext}}"
    need_running
    say "exporting project $id as $format"
    api GET "/api/projects/$id/export?exportType=$format" --output "$out"
    echo "    wrote $out ($(du -h "$out" | cut -f1))"
    if [ "$ext" = json ]; then
        python3 -c '
import json, sys
tasks = json.load(open(sys.argv[1]))
boxes = sum(len(v) for t in tasks for v in t.values() if isinstance(v, list) and v and isinstance(v[0], dict) and "x" in v[0])
print(f"    annotated tasks: {len(tasks)}   boxes: {boxes}")
' "$out"
    fi
}

case "${1:-}" in
    up)      cmd_up ;;
    down)    cmd_down ;;
    status)  cmd_status ;;
    logs)    docker logs --follow --tail 50 "$LS_NAME" ;;
    project) shift; cmd_project "$@" ;;
    export)  shift; cmd_export "$@" ;;
    *)       sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
