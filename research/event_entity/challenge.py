"""Focused positive anchors to probe coverage in editorially rare categories."""
import json
import subprocess
from pathlib import Path
from sqlalchemy import text
from collect import ROOT, WORK, engine, save, extract_story_signals

gold={
    "3584544":[("Kolkata rape-murder case","legal case"),("Central Protection Act","legislation")],
    "3578800":[("Bhartiya Vayuyan Vidheyak Bill 2024","legislation"),("Aircraft Act","legislation")],
    "3578307":[("Banking Laws (Amendment) Bill","legislation"),("Lok Sabha","organization")],
    "3573160":[("Bokaro","location"),("Giridih","location")],
    "3572972":[("Chandigarh","location")],
    "3584292":[("Mamata Banerjee","person")],
    "3584182":[("RG Kar Medical College and Hospital","organization")],
    "3584135":[("IMA","organization"),("August 17","date")],
}
assert engine.url.host in {"localhost","::1","127.0.0.1"}
with engine.connect() as c:
    c.execute(text("SET TRANSACTION READ ONLY"))
    rows=dict(c.execute(text("SELECT id,title FROM ds_live_render_demo_120k_d45470.articles WHERE id=ANY(:ids)"),
                        {"ids":list(gold)}).all())
save("challenge", {k:dict(title=rows[k],reference=v,baseline=extract_story_signals(rows[k])) for k,v in gold.items()})
for model in ["en_core_web_sm","en_core_web_md","gliner"]:
    subprocess.run([str(ROOT/"scratch/entity_env/Scripts/python.exe"),str(Path(__file__).with_name("infer.py")),
                    model,"challenge"],input=json.dumps(rows).encode(),check=True)
