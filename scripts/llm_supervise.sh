#!/system/bin/sh
# The benchmark runs as shell. Only the independent thermal watchdog uses root.
log="$1"
limit="$2"
sensors="$3"
command="$4"

sh -c "$command" &
worker="$!"
(su 0 sh /data/local/tmp/llm_thermal_guard.sh "$worker" "$limit" "$log" $sensors
 guard_result="$?"
 if [ "$guard_result" -ne 0 ]; then
     kill -KILL "$worker" 2>/dev/null
 fi) &
watchdog="$!"
wait "$worker"
result="$?"
wait "$watchdog"
exit "$result"
