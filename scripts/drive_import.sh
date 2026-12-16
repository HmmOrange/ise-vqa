#!/usr/bin/env bash
# Restore the repo, input data and run results saved by drive_export.sh.
#
#   bash drive_import.sh                  # restore into /root/ise-vqa
#   bash drive_import.sh /other/path      # restore somewhere else
#   bash drive_import.sh --force          # overwrite files in an existing folder
#
# Archives are downloaded one at a time and deleted after unpacking, so the disk
# needs room for the data plus the largest archive.
#
# Use the copy in the Drive folder: it knows that folder. For the copy in the repo,
# set DRIVE_DEST to an rclone path, e.g. 'gdrive,root_folder_id=<id>:'.
set -euo pipefail

DEFAULT_DEST=""  # filled in by drive_export.sh in the copy it uploads
DRIVE_DEST="${DRIVE_DEST:-$DEFAULT_DEST}"
TARGET=/root/ise-vqa FORCE=0
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=1 ;;
        -h|--help) sed -n '2,12s/^# \{0,1\}//p' "$0"; exit 0 ;;
        -*) echo "Unknown option: $arg" >&2; exit 2 ;;
        *) TARGET="$arg" ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }
remote() { case "$DRIVE_DEST" in *:|*/) echo "$DRIVE_DEST$1" ;; *) echo "$DRIVE_DEST/$1" ;; esac; }

[[ -n "$DRIVE_DEST" ]] || die "set DRIVE_DEST, or use the drive_import.sh from the Drive folder"
command -v rclone >/dev/null || die "rclone is not installed"
if [[ -d "$TARGET" && -n "$(ls -A "$TARGET")" ]] && (( ! FORCE )); then
    die "$TARGET is not empty. Pass --force to overwrite files in it."
fi

listing="$(rclone lsf "$DRIVE_DEST")" || die "cannot open $DRIVE_DEST (is the rclone remote set up?)"
mapfile -t archives < <(grep -E '\.tar(\.gz)?$' <<< "$listing" || true)
grep -qxF code.tar.gz <<< "$listing" || die "no code.tar.gz in $DRIVE_DEST"
for archive in "${archives[@]}"; do
    grep -qxF "$archive.fingerprint" <<< "$listing" || die "$archive has no fingerprint: its export did not finish"
done

mkdir -p "$TARGET"
TARGET="$(cd "$TARGET" && pwd)"
download="$(mktemp -d "$TARGET/.drive_import.XXXXXX")"
trap 'rm -rf "$download"' EXIT

for archive in "${archives[@]}"; do
    echo "== $archive"
    rclone copyto --progress --stats-one-line --multi-thread-streams 8 \
        "$(remote "$archive")" "$download/$archive"
    tar --no-same-owner -xf "$download/$archive" -C "$TARGET"
    rm -f "$download/$archive"
done

echo
echo "Restored to $TARGET. Still to do (not in the backup):"
[[ -f "$TARGET/configs/config.yaml" ]] || echo "  - configs/config.yaml: copy configs/config.example.yaml and fill in the API keys"
echo "  - environments: 'uv sync' here; each pipeline's own is described in adapters/<pipeline>/README.md"
echo "  - model weights: see the same READMEs"
