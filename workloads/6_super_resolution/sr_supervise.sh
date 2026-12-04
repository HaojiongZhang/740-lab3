#!/system/bin/sh
log="$1"; limit="$2"; sensors="$3"; command="$4"
sh -c "$command" &
worker="$!"
(su 0 sh /data/local/tmp/sr_thermal_guard.sh "$worker" "$limit" "$log" $sensors) &
watchdog="$!"
wait "$worker"; result="$?"
wait "$watchdog"
exit "$result"
