#!/usr/bin/env bash
set -euo pipefail

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

go build -o "$TMP_DIR/vllmknit" ./cmd/vllmknit

"$TMP_DIR/vllmknit" version | grep -q "vllmknit v"

"$TMP_DIR/vllmknit" demo > "$TMP_DIR/demo.txt"
grep -q "VM001" "$TMP_DIR/demo.txt"
grep -q "100/100 (Grade A)" "$TMP_DIR/demo.txt"

"$TMP_DIR/vllmknit" tune --gpu h100-80 --gpus 2 --workload agent > "$TMP_DIR/tuned.sh"
"$TMP_DIR/vllmknit" lint "$TMP_DIR/tuned.sh" --fail-on low | grep -q "100/100 (Grade A)"

echo "smoke test passed"
