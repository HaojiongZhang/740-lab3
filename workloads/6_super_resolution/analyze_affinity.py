"""Identify active backend threads whose affinity expands beyond core7."""
import json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
folder=ROOT/'results/lab4_confirmation/supplemental/affinity'
r=json.loads((folder/'diagnostic.json').read_text());threads={}
for sample in r['placement_samples']:
    for block in sample['raw'].split('THREAD=')[1:]:
        lines=block.splitlines()
        if len(lines)<3:continue
        tid=int(lines[0]);stat=lines[1].rsplit(') ',1)[1].split();match=re.search(r'Cpus_allowed_list:\s*(\S+)',block)
        if not match:continue
        ticks=int(stat[11])+int(stat[12]);entry=threads.setdefault(tid,dict(tid=tid,first_ticks=ticks,last_ticks=ticks,masks=[]));entry['last_ticks']=ticks
        if match.group(1) not in entry['masks']:entry['masks'].append(match.group(1))
for entry in threads.values():entry['cpu_tick_delta']=entry['last_ticks']-entry['first_ticks']
active=[t for t in threads.values() if t['cpu_tick_delta']>0]
summary=dict(requested_main_core=7,snapshot_count=len(r['placement_samples']),active_threads=len(active),expanded_active_helpers=sum('0-7' in t['masks'] for t in active),threads=list(threads.values()),conclusion='CPU1 is one QNN worker process with backend-managed multithreading, not one confined CPU core',performance_data_included=False)
(folder/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k!='threads'}))
