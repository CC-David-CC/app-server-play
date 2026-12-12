#!/bin/sh
# Run from a checked-out or staged copy. Keep older releases for rollback.
set -eu
umask 077
cd "$(dirname "$0")"
bin="$HOME/.local/bin/qtree"
mkdir -p "$HOME/.local/bin" "$HOME/.local/share/qtree"
if [ -e "$bin" ] || [ -L "$bin" ]; then
    case "$(readlink "$bin" || true)" in
        "$HOME"/.local/share/qtree/*/qtree) ;;
        *) echo "Existing $bin belongs to a different installer" >&2; exit 1 ;;
    esac
fi
target=$(mktemp -d "$HOME/.local/share/qtree/release-XXXXXXXX")
cp cache_status.py fleet_config.py fleet.example.toml move_quote.py storage_quote.py location.py fleet.py transport.py journal.py workspace.py assignments.py portable.py warm.py lesson.py review.py qtree side_items.json "$target/"
chmod 700 "$target/qtree"
"$target/qtree" --help >/dev/null
ln -s "$target/qtree" "$target/new"
mv -Tf "$target/new" "$bin"
echo "Installed $bin from $target"
