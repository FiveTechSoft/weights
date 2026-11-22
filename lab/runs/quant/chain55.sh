#!/usr/bin/env bash
# Row 54 remainder (q2k_imx rank, resumes from its .partial.jsonl, then the full row 54 compare) and row 55
# (lab/probes/quantize/PLAN55.md): mix_ink dist-shift, mix_ink / uni3 / compiled_mix rank-2048, compare.
# One GPU job at a time; waits while any llama-server runs (including ones that are not ours); sha logs; smoke per
# server; resumable (bench_run resumes from .partial.jsonl, finished outputs are skipped).
set -eu
cd /c/weights
export PYTHONUTF8=1
P="$HOME/.venvs/weights-cuda/Scripts/python.exe"
R=lab/runs/quant; LOG=$R/chain55.log
S=/c/Users/Anto/llamacpp/bin/llama-server.exe
PORT=8095
SP=""
Q=hf_cache/quant
A0=hf_cache/h4/A0-Q6_K.gguf
log() { echo "[55] $* ($(date +%H:%M:%S))" >> $LOG; }
trap 'log "FAILED at line $LINENO (exit $?)"; stop' ERR
up() { ok=0; for k in $(seq 1 100); do curl -s http://127.0.0.1:$PORT/health | grep -q ok && { ok=1; break; }; sleep 3; done; [ $ok = 1 ]; }
stop() { [ -n "${SP:-}" ] && kill $SP 2>/dev/null || true; sleep 3
  for w in $(netstat -ano | grep ":$PORT " | grep LISTENING | awk '{print $5}' | sort -u); do taskkill //F //PID $w > /dev/null 2>&1 || true; done
  sleep 3; SP=""; }
no_server() { until ! tasklist 2>/dev/null | grep -qi "llama-server\|llama-perplexity"; do log "GPU job alive, waiting"; sleep 120; done; }
smoke() {
  local code
  code=$(curl -s -o $R/smoke55.json -w "%{http_code}" -H "Content-Type: application/json" \
         -d '{"messages":[{"role":"user","content":"Say OK."}],"max_tokens":16,"temperature":0}' \
         http://127.0.0.1:$PORT/v1/chat/completions)
  if [ "$code" = "200" ] && grep -q '"choices"' $R/smoke55.json; then log "smoke ok"; return 0; fi
  log "SMOKE FAILED (http $code)"; return 1; }
arm() {  # row name model.gguf [server extras...]
  local row=$1 name=$2 m=$3; shift 3
  local out=$R/rank_$name.json prog=programs/quant${row}_rank_$name.wspl
  if [ -f "$out" ]; then log "$name exists, skipped"; return 0; fi
  no_server
  if netstat -ano | grep ":$PORT " | grep -q LISTENING; then log "port $PORT busy: not started"; exit 1; fi
  log "arm $name: serving $m ${*:-} sha256 $(sha256sum "$m" | cut -c1-16)"
  nohup $S -m "$m" "$@" -ngl 99 -c 16384 -np 2 -fa on --jinja --port $PORT > $R/server${row}_$name.log 2>&1 & SP=$!
  up || { log "SERVER FAILED ($name)"; stop; exit 1; }
  smoke || { stop; exit 1; }
  "$P" -m engine.wsplang "$prog" --run >> $LOG 2>&1
  stop
  [ -f "$out" ] || { log "FAILED: $out missing after $name"; exit 1; }
  log "arm $name done"
}
log "start (rows 54 remainder + 55; HEAD $(git rev-parse --short HEAD))"
for f in $Q/qwen9b-mix_ink.gguf $Q/qwen9b-IQ3_S.gguf $Q/compiled-mix_ink.gguf; do [ -f $f ] || { log "FAILED: $f not built"; exit 1; }; done
arm 54 q2k_imx $Q/qwen9b-Q2_K-imx.gguf
"$P" -m engine.wsplang programs/quant54_compare.wspl --run >> $LOG 2>&1
log "row 54 compare done"
no_server
if [ -f $R/dist_uni3.json ]; then log "row 55 dist exists, skipped"; else log "row 55 dist"; "$P" -m engine.wsplang programs/quant55_dist.wspl --run >> $LOG 2>&1; fi
arm 55 mix_ink      $Q/qwen9b-mix_ink.gguf
arm 55 uni3         $Q/qwen9b-IQ3_S.gguf
arm 55 compiled_mix $Q/compiled-mix_ink.gguf
"$P" -m engine.wsplang programs/quant55_compare.wspl --run >> $LOG 2>&1
log "CHAIN DONE"
