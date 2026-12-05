"""Compatibility entry point; implementation is stored with the workload."""
import runpy
from pathlib import Path
if __name__=='__main__':
    runpy.run_path(str(Path(__file__).resolve().parents[1]/'workloads/6_super_resolution/analyze_affinity.py'),run_name='__main__')
