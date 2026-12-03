#!/system/bin/sh
# Run as root. Guard one owned worker PID using millidegree sensor files.
worker="$1"
limit="$2"
log="$3"
shift 3

while kill -0 "$worker" 2>/dev/null; do
    readings=$(cat "$@" 2>/dev/null)
    maximum=-40000
    valid=0
    for value in $readings; do
        case "$value" in
            ""|*[!0-9-]*) continue ;;
        esac
        if [ "$value" -gt -40000 ] && [ "$value" -lt 200000 ]; then
            valid=$((valid + 1))
            [ "$value" -gt "$maximum" ] && maximum="$value"
        fi
    done
    if [ "$valid" -eq 0 ] || [ "$maximum" -ge "$limit" ]; then
        echo "STOP pid=$worker max_millic=$maximum valid_sensors=$valid limit_millic=$limit" > "$log"
        kill -KILL "$worker" 2>/dev/null
        exit 65
    fi
    sleep 0.2
done
