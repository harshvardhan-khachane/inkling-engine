#!/usr/bin/env bash
# Parallel range downloader: pdl.sh URL OUT [CONNECTIONS]
# GitHub's release CDN throttles each connection to ~20 KB/s on this network, so split the
# file into ranges and fetch them concurrently, each with retries and resume.
set -u
url="$1"; out="$2"; n="${3:-24}"
final=$(curl -sIL -o /dev/null -w '%{url_effective}' "$url")
size=$(curl -sI "$final" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}' | tail -1)
[ -z "$size" ] && { echo "no content-length for $url" >&2; exit 1; }
tmp="$out.parts"; mkdir -p "$tmp"
chunk=$(( (size + n - 1) / n ))
for i in $(seq 0 $((n-1))); do
  s=$((i*chunk)); e=$((s+chunk-1)); [ $e -ge $size ] && e=$((size-1)); [ $s -gt $e ] && continue
  want=$((e-s+1))
  (
    for try in $(seq 1 60); do
      have=$(stat -c %s "$tmp/$i" 2>/dev/null || echo 0)
      [ "$have" -ge "$want" ] && exit 0
      curl -s --max-time 120 --speed-limit 2000 --speed-time 20 -r $((s+have))-$e "$final" >> "$tmp/$i"
    done
    exit 1
  ) &
done
wait
cat $(for i in $(seq 0 $((n-1))); do [ -f "$tmp/$i" ] && echo "$tmp/$i"; done) > "$out"
got=$(stat -c %s "$out")
[ "$got" -eq "$size" ] && { rm -rf "$tmp"; echo "ok $out ($size bytes)"; } || { echo "size mismatch $got != $size" >&2; exit 1; }
