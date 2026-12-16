"""Build the standalone exercise from the saved forecast tables."""
from pathlib import Path
import csv
import json

data = {}
for speed in ('15','22.5','30'):
    with open(f'results/test_{speed}.csv') as file:
        rows = csv.reader(file)
        next(rows)
        data[speed] = [[float(n) for n in row] for row in rows]
html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Forecast the next signal</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f5;color:#102d40;font:16px/1.5 system-ui}main{max-width:960px;margin:auto;padding:4vw 3vw}
article{background:white;padding:clamp(14px,3vw,32px);border-radius:20px;margin:18px 0}
small{color:#00695f;font-weight:750;letter-spacing:.12em}h1{font-size:clamp(29px,5vw,48px);line-height:1.1;margin:12px 0}h2{font-size:21px;margin:0}
p{max-width:76ch}button,input,select{font:inherit;padding:9px;border:1px solid #afc5cd;border-radius:9px;background:white;color:inherit}
button{cursor:pointer;font-weight:600}button:hover{background:#def3f0}button:disabled{opacity:.6;cursor:auto}#reveal{background:#00695f;color:white}
.row{display:flex;align-items:center;flex-wrap:wrap;gap:12px}svg{width:100%;display:block}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:clamp(12px,2vw,16px)}th,td{text-align:right;padding:10px 3px;border-bottom:1px solid #deeaef}th:first-child,td:first-child{text-align:left}strong{color:#00695f}#msg{min-height:26px}
</style><main><small>WIRELESS LAB &nbsp; / &nbsp; 02 &nbsp; • &nbsp; SIONNA PHY</small>
<h1>Forecast the next signal</h1>
<p>Signal-to-noise ratio (SNR) tells you how strong the signal is compared with noise. Higher is better. Every dot is a simulated reading, taken 0.5 ms after the previous one. What comes next?</p>
<article><div class="row"><label>Speed <select id="speed"><option>15</option><option>22.5</option><option>30</option></select> m/s</label>
<label>Trace <input id="num" type="number" min="1" max="1500" value="1"></label>
<button id="next">Next trace →</button></div>
<svg viewBox="0 0 720 235" role="img" aria-label="Eight SNR readings in dB followed by a hidden ninth reading" id="plot"></svg>
<div class="row"><label>Your forecast (dB) <input type="number" id="guess" step="any" style="width:95px"></label><button id="reveal">Reveal reading</button></div>
<p id="msg" aria-live="polite"></p>
<table><thead><tr><th>Method</th><th>Forecast<br>dB</th><th>Miss<br>dB</th><th>Mean miss<br>1,500 traces</th></tr></thead><tbody id="scores"></tbody></table>
</article>
<article><h2>Why does speed matter?</h2><p>The first LSTM learned from 6,000 traces at 15 m/s. The mixed LSTM learned from 3,000 at 15 m/s and 3,000 at 30 m/s. Neither trained at 22.5 m/s. Select that speed and compare the last column. Smaller errors are better.</p>
<p>Each trace starts a separate simulation. Try several before deciding which model you trust. One good forecast can be luck.</p></article></main>
<script>
const data=DATASET, el=id=>document.getElementById(id), names=['Last reading','Ridge','Extra trees','LSTM','Mixed LSTM'];
const fmt=n=>n.toFixed(2);
function draw(show=false){
 const rows=data[el('speed').value], i=Math.min(1500,Math.max(1,Math.round(+el('num').value)||1));el('num').value=i;
 const r=rows[i-1], a=r[8], obs=r.slice(0,show?9:8), min=Math.min(...obs), max=Math.max(...obs), x=j=>42+j*79, y=v=>174-121*(v-min)/Math.max(1,max-min);
 let svg='<rect x="636" width="76" height="196" rx="10" fill="#e6f5f2"/><g font-family="system-ui" font-size="17" text-anchor="middle" fill="#13344c">';
 svg+='<polyline fill="none" stroke="#14739a" stroke-width="3" points="'+obs.map((v,j)=>x(j)+','+y(v)).join(' ')+'"/>';
 obs.forEach((v,j)=>svg+='<circle cx="'+x(j)+'" cy="'+y(v)+'" r="6" fill="'+(j===8?'#00695f':'#14739a')+'"/><text x="'+x(j)+'" y="'+(y(v)-15)+'">'+fmt(v)+'</text>');
 if(!show)svg+='<text x="674" y="116" font-size="30">?</text>';
 for(let j=0;j<9;j++)svg+='<text y="220" x="'+x(j)+'">'+(j===8?'Next':j===7?'Now':(j-7)*0.5+' ms')+'</text>';
 el('plot').innerHTML=svg+'</g>';el('plot').setAttribute('aria-label','SNR readings in dB '+obs.map(fmt).join(', '));
 const g=el('guess'); if(!show)g.value='';g.disabled=show;el('reveal').disabled=show;
 el('msg').textContent=show?'Actual SNR was '+fmt(a)+' dB.'+(g.value!==''?' Your absolute error was '+fmt(Math.abs(+g.value-a))+' dB.':''):'The last reading was '+fmt(r[7])+' dB. Enter a guess or reveal the answer.';
 const means=names.map((_,j)=>rows.reduce((t,b)=>t+Math.abs(b[9+j]-b[8]),0)/rows.length);
 el('scores').innerHTML=names.map((name,j)=>'<tr><td>'+name+'</td><td>'+(show?fmt(r[9+j]):'—')+'</td><td>'+(show?fmt(Math.abs(a-r[9+j])):'—')+'</td><td>'+(means[j]===Math.min(...means)?'<strong>'+means[j].toFixed(3)+'</strong>':means[j].toFixed(3))+'</td></tr>').join('');
}
el('reveal').onclick=()=>draw(true);el('next').onclick=()=>{el('num').value=+el('num').value%1500+1;draw()};
el('speed').onchange=el('num').onchange=()=>draw();draw();
</script></html>"""
Path('Signal_Lab.html').write_text(html.replace('DATASET',json.dumps(data,separators=(',',':'))))
