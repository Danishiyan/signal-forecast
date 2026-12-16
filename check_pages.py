"""Check the exported JavaScript against all seed-200 PyTorch test predictions."""
import numpy as np
import subprocess, json

rows = np.vstack([np.load(f'phase9/200_{s}.npz')['data'] for s in [5,15,22.5,30,40]])
script = """
const fs=require('fs'), predict=require('./browser_model');
const weights=JSON.parse(fs.readFileSync('docs/app.js','utf8').split('const weights=')[1].split(';')[0]);
console.log(JSON.stringify(JSON.parse(fs.readFileSync(0,'utf8')).map(row=>predict(row,weights))));
"""
out = subprocess.check_output(['node','-e',script], input=json.dumps(rows[:,:8].tolist()), text=True)
delta = np.abs(np.array(json.loads(out))-rows[:,12])
assert len(delta)==7500 and delta.max()<0.001
print('Maximum absolute difference across 7,500 forecasts (dB)', delta.max())
