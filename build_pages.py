"""Create a standalone GitHub Pages demo from the trained PyTorch model."""
from pathlib import Path
import torch, json

root = Path(__file__).resolve().parent
web = root / 'web'
out = root / 'docs'
out.mkdir(exist_ok=True)
state = torch.load(root/'phase9/selected.pt', map_location='cpu', weights_only=True)
weights = {name:t.tolist() for name,t in state.items()}
html = (web/'index.html').read_text()
html = html.replace('/assets/style.css','./style.css').replace('/assets/app.js','./app.js')
html = html.replace('href="/docs"', 'href="https://github.com/Danishiyan/signal-forecast"').replace('API docs ↗','GitHub ↗')
html = html.replace('Connecting…','Loading…').replace('WIRELESS RESEARCH', 'DANISHIYAN G.J · WIRELESS RESEARCH')
html = html.replace('<footer>', '''<footer><b>How it works</b> · A PyTorch LSTM trained on NVIDIA Sionna simulations runs locally in your browser. Your readings stay on this device.
At 22.5 m/s, the LSTM reduced mean absolute error from 3.79 to 1.72 dB compared with repeating the last reading across five runs.
<a href="https://github.com/Danishiyan/signal-forecast/blob/main/Phase_09.md">View experiment ↗</a><br><br>''')
js = (web/'app.js').read_text()
start = js.index("    const response=await fetch('/predict'")
end = js.index('    if(!Number.isFinite(prediction))',start)
js = js[:start]+'    const prediction=forecastBrowser(readings(),weights);\n'+js[end:]
start = js.index("    const response=await fetch('/assets")
end = js.index('    Object.keys(examples)', start)
js = js[:start]+'    examples=traces;\n'+js[end:]
js = js.replace('API online','On device').replace('API error','Model error').replace('Check the local server and retry.', 'Refresh and retry.').replace('Restart the server and refresh.', 'Refresh and retry.').replace('Phase 9 LSTM','Local LSTM')
(out/'app.js').write_text("'use strict';\n"+(root/'browser_model.js').read_text()+'\nconst weights='+json.dumps(weights)+ ';\nconst traces='+(web/'examples.json').read_text()+';\n'+js)
(out/'style.css').write_text((web/'style.css').read_text())
(out/'index.html').write_text(html)
(out/'.nojekyll').touch()
