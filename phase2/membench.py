"""Run a `python -m lab ...` command in-process from a given checkout and record peak memory.

Usage: python phase2/membench.py <checkout-root> <lab arguments...>
Example: python phase2/membench.py C:/x/ncm-base bench --device cpu --cap 33 --out runs/p2-cpu33

Writes <out>/memory.json next to the benchmark output. Windows peak working set is the whole
process (Python, torch, model, data). CUDA numbers come from torch's allocator in the same
process. This wrapper only adds measurement; it does not change the benchmark code path.
"""
import ctypes, json, os, runpy, sys, time
from pathlib import Path
from ctypes import wintypes

root = os.path.abspath(sys.argv[1])
args = sys.argv[2:]
os.chdir(root)
sys.path.insert(0, root)
sys.argv = ['lab', *args]
out = None
if '--out' in args:
    out = Path(os.path.abspath(args[args.index('--out') + 1]))


def peak_rss():
    class PMC(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    p = ctypes.WinDLL('psapi', use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    p.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    pmc = PMC(); pmc.cb = ctypes.sizeof(pmc)
    p.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.PeakWorkingSetSize, pmc.PeakPagefileUsage


t0 = time.time()
status = 0
try:
    runpy.run_module('lab', run_name='__main__')
except SystemExit as e:
    status = e.code or 0
finally:
    ws, pf = peak_rss()
    mem = dict(args=args, checkout=root, peak_working_set_bytes=ws, peak_pagefile_bytes=pf,
               wall_seconds=round(time.time() - t0, 1))
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.max_memory_reserved() > 0:
            mem.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception:
        pass
    if out and out.exists():
        (out / 'memory.json').write_text(json.dumps(mem, indent=2))
    print(json.dumps(mem), file=sys.stderr)
sys.exit(status)
