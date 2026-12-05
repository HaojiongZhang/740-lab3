"""Compatibility entry point for the shared workload follow-up implementation."""
import importlib.util
from pathlib import Path
_path=Path(__file__).resolve().parents[1]/'workloads/6_super_resolution/followups.py'
_spec=importlib.util.spec_from_file_location('_lab4_followups',_path)
_module=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
BASE,ROOT,guarded,llm,sr=(_module.BASE,_module.ROOT,_module.guarded,_module.llm,_module.sr)
if __name__=='__main__':_module.main()
