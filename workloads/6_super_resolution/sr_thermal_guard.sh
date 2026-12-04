#!/system/bin/sh
worker="$1"; limit="$2"; log="$3"; shift 3
while kill -0 "$worker" 2>/dev/null; do
  values=$(cat "$@" 2>/dev/null)
  maximum=-40000; valid=0
  for v in $values; do
    case "$v" in ""|*[!0-9-]*) continue;; esac
    if [ "$v" -gt -40000 ] && [ "$v" -lt 200000 ]; then
      valid=$((valid+1)); [ "$v" -gt "$maximum" ] && maximum="$v"
    fi
  done
  if [ "$valid" -eq 0 ] || [ "$maximum" -ge "$limit" ]; then
    echo "STOP pid=$worker max_millic=$maximum valid_sensors=$valid limit_millic=$limit" > "$log"
    kill -KILL -"$worker" 2>/dev/null
    kill -KILL "$worker" 2>/dev/null
    exit 65
  fi
  sleep 0.2
done
