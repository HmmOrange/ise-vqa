#!/usr/bin/env bash
# Back up this repo (code, input data, run results) to Google Drive.
#
#   bash scripts/drive_export.sh                 # upload everything that changed
#   bash scripts/drive_export.sh --dry-run       # show what would be uploaded
#   bash scripts/drive_export.sh --with-config   # also upload configs/config.yaml (API keys!)
#   bash scripts/drive_export.sh --force         # export although a run is active
#
# Not saved: model weights, virtual environments, LVNet's extracted frames, and
# (without --with-config) configs/config.yaml.
# Each part is one tar archive. A part whose files did not change is skipped.
# Restore with drive_import.sh, which is uploaded next to the archives.
#
# The Drive folder is `drive:` in configs/config.yaml.
# Settings (environment): DRIVE_DEST  any rclone path, used instead of that folder
#                         STAGING     where archives are built, default tmp/drive_export
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGING="${STAGING:-$REPO/tmp/drive_export}"

DRY=0 FORCE=0 WITH_CONFIG=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY=1 ;;
        --force) FORCE=1 ;;
        --with-config) WITH_CONFIG=1 ;;
        -h|--help) sed -n '2,18s/^# \{0,1\}//p' "$0"; exit 0 ;;
        *) echo "Unknown option: $arg" >&2; exit 2 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }
remote() { case "$DRIVE_DEST" in *:|*/) echo "$DRIVE_DEST$1" ;; *) echo "$DRIVE_DEST/$1" ;; esac; }

command -v rclone >/dev/null || die "rclone is not installed"
cd "$REPO"

if [[ -z "${DRIVE_DEST:-}" ]]; then
    python=.venv/bin/python
    [[ -x "$python" ]] || python=python3
    DRIVE_DEST="$("$python" - <<'PY'
import re
import sys

import yaml

with open("configs/config.yaml", encoding="utf-8") as f:
    drive = (yaml.safe_load(f) or {}).get("drive") or {}
match = re.search(r"(?:folders/|[?&]id=|^)([A-Za-z0-9_-]{15,})", str(drive.get("folder") or ""))
if not match:
    sys.exit("drive.folder is not a Drive folder link")
print(f"{drive.get('remote') or 'gdrive'},root_folder_id={match.group(1)}:")
PY
)" || die "could not read the Drive folder from configs/config.yaml (drive.folder)"
fi

if pgrep -f 'ise-vqa run' >/dev/null; then
    if (( DRY )); then
        echo "Note: an 'ise-vqa run' is active; a real export will stop here without --force."
    elif (( ! FORCE )); then
        die "an 'ise-vqa run' is active, so its results would be incomplete. Wait for it, or pass --force."
    fi
fi

existing="$(rclone lsf "$DRIVE_DEST")" || die "cannot open $DRIVE_DEST (is the rclone remote set up?)"
mkdir -p "$STAGING"
trap 'rm -f "$STAGING"/*.tar "$STAGING"/*.tar.gz "$STAGING"/*.list "$STAGING"/*.fingerprint' EXIT

# save <archive> <find arguments...>: archive the matching files and upload them.
save() {
    local archive="$1"; shift
    local list="$STAGING/$archive.list" old new size
    find "$@" \( -type f -o -type l -o -type d -empty \) -print0 | sort -z > "$list"
    [[ -s "$list" ]] || { echo "$archive: nothing to save"; return; }
    # Path, size, mtime and mode of every file: changes whenever the content does.
    new="$(xargs -0 stat --printf '%n\t%s\t%Y\t%a\n' < "$list" | sha256sum | cut -d' ' -f1)"
    size="$(xargs -0 stat --printf '%s\n' < "$list" | awk '{s+=$1} END {printf "%.2f GB", s/1e9}')"
    old=""
    if grep -qxF "$archive" <<< "$existing" && grep -qxF "$archive.fingerprint" <<< "$existing"; then
        old="$(rclone cat "$(remote "$archive.fingerprint")")"
    fi
    if [[ "$new" == "$old" ]]; then echo "$archive: unchanged, skipped"; return; fi
    echo "$archive: $(tr -cd '\0' < "$list" | wc -c) files, $size before compression"
    (( DRY )) && return

    local compress=()
    [[ "$archive" == *.gz ]] && compress=(-z)
    tar --null --no-recursion -T "$list" "${compress[@]}" -cf "$STAGING/$archive"
    # rclone compares checksums after the transfer and fails on a mismatch.
    rclone copyto --progress --stats-one-line --drive-chunk-size 128M \
        "$STAGING/$archive" "$(remote "$archive")"
    echo "$new" > "$STAGING/$archive.fingerprint"
    rclone copyto "$STAGING/$archive.fingerprint" "$(remote "$archive.fingerprint")"
    rm -f "$STAGING/$archive"
}

config_filter=(-not -path ./configs/config.yaml)
(( WITH_CONFIG )) && config_filter=()

save code.tar.gz . \
    \( -path ./data -o -path ./outputs -o -path "./${STAGING#"$REPO"/}" -o -path ./tmp/miniforge.sh \
       -o -name .venv -o -name node_modules -o -name .pytest_cache \
       -o -path ./pipelines/videoagent/cache_dir -o -path ./pipelines/videoagent/tool_models \
       -o -path ./pipelines/videoagent/preprocess \
       -o -path './pipelines/*/checkpoints' -o -path './pipelines/lvnet*/cache' \) -prune -o \
    "${config_filter[@]}"
save outputs.tar.gz ./outputs
save preprocess.tar ./pipelines/videoagent/preprocess
save data-other.tar.gz ./data -path './data/videos/*' -type d -prune -o
for dir in ./data/videos/*/; do
    dir="${dir%/}"
    save "videos-$(basename "$dir").tar" "$dir"
done

if (( DRY )); then echo "Dry run: nothing uploaded."; exit 0; fi
# The uploaded copy knows where it came from: a new machine has no config.yaml yet.
sed "s|^DEFAULT_DEST=.*|DEFAULT_DEST=\"$DRIVE_DEST\"|" scripts/drive_import.sh > "$STAGING/drive_import.sh"
rclone copyto "$STAGING/drive_import.sh" "$(remote drive_import.sh)"
rm -f "$STAGING/drive_import.sh"
echo
echo "Export complete. Now in Drive:"
rclone lsl "$DRIVE_DEST" --max-depth 1 --include '*.tar' --include '*.tar.gz'
(( WITH_CONFIG )) || echo "NOT saved: configs/config.yaml (API keys). Keep your own copy, or use --with-config."
