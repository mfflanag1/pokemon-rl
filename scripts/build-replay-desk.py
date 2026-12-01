"""Embed verified spectator replays and the Showdown sprite atlas into an offline viewer."""
import base64
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"artifacts/reviews/f74-replay-policy-v1"
sources=[("F73 · Original panel","f73-public.json"),
         ("F74 · Tera value","challenger-public.json"),
         ("F74 · Current bot","current-public.json")]
panels=[]
for label,name in sources:
    if (OUT/name).exists():
        games=json.loads((OUT/name).read_bytes())
        assert len(games)==256 and len({g["id"] for g in games})==256
        panels.append(dict(name=label,games=games))
atlas="data:image/png;base64,"+base64.b64encode((OUT/"pokemonicons-sheet.png").read_bytes()).decode()
data=dict(panels=panels,icons=json.loads((OUT/"icon-index.json").read_bytes()))
scorecard=OUT/"scorecard.json"
if scorecard.is_file():
    data["examples"]=json.loads(scorecard.read_bytes())["illustrative_later_tera_games"]
html=(ROOT/"packages/replay-viewer/viewer.html").read_text().replace("__ATLAS__",atlas).replace("__DATA__",json.dumps(data,separators=(",",":")).replace("<","\\u003c"))
temp=OUT/"replay-desk.tmp.html"
temp.write_text(html)
temp.replace(OUT/"replay-desk.html")
print(sum(len(p["games"]) for p in panels),"replays")
