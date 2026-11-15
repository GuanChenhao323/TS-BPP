"""Execute a screening process with legacy JSON metadata paths mapped to NAS.

Historical files stay byte-identical for SHA verification. Only parsed path
values are mapped; both reference and candidate receive the same mapping.
"""
import json
import runpy
import sys
from nas_paths import normalize

loads = json.loads

def nas_loads(*args, **kwargs):
    return normalize(loads(*args, **kwargs))

json.loads = nas_loads
script = sys.argv.pop(1)
sys.argv[0] = script
runpy.run_path(script, run_name='__main__')
