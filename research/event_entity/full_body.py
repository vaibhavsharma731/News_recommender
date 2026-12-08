"""Stream a small additional benchmark to the isolated model worker over stdin."""
import json
import subprocess
import sys
from pathlib import Path

from sqlalchemy import text
from collect import ROOT, WORK, engine

keys = json.loads((WORK / "sample.json").read_text())[:12]
assert engine.url.host in {"localhost","127.0.0.1","::1"}
with engine.connect() as conn:
    conn.execute(text("SET TRANSACTION READ ONLY"))
    rows = dict(conn.execute(text("""
        SELECT id,concat_ws(' ',title,description,body)
        FROM ds_live_render_demo_120k_d45470.articles WHERE id=ANY(:ids)
    """), {"ids":keys}).all())
for name in sys.argv[1:]:
    subprocess.run([str(ROOT/"scratch/entity_env/Scripts/python.exe"),
                    str(Path(__file__).with_name("infer.py")),name,"full"],
                   input=json.dumps([rows[i] for i in keys]).encode(),check=True)
