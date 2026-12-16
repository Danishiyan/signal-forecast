'use strict';
const $=id=>document.getElementById(id), fmt=x=>x.toFixed(2)+' dB';
const times=['−3.5','−3','−2.5','−2','−1.5','−1','−0.5','Now','+0.5'];
const inputs=times.slice(0,8).map(t=>{
  const label=document.createElement('label'), field=document.createElement('input');
  label.textContent=t==='Now'?t:t+' ms';
  field.inputMode='decimal'; field.autocomplete='off';
  label.append(field);$('inputs').append(label);return field;
});
let examples, index=0, result=null, revealed=false, requestId=0;
const sample=()=>examples[$('speed').value][index];
function readings(){
  return inputs.map(field=>{
    const s=field.value.trim(), n=Number(s);
    const valid=/^[+-]?(?:\d+\.?\d*|\.\d+)$/.test(s)&&Number.isFinite(n)&&Math.abs(n)<=3.4e38;
    field.setAttribute('aria-invalid',String(!valid));
    return valid?n:NaN;
  });
}
function notice(message,error=false){
  $('notice').textContent=message;
  $('notice').className=error?'error':'';
}
function plot(){
  const chart=$('plot'), width=chart.clientWidth, height=230;
  if(!examples||width<100)return;
  const data=readings(), actual=revealed?sample()[8]:null;
  const values=[...data,result,actual].filter(Number.isFinite);
  if(!values.length){chart.replaceChildren();return;}
  const low=Math.floor(Math.min(...values))-1, high=Math.ceil(Math.max(...values))+1;
  const x=i=>39+i*(width-65)/8,y=v=>18+177*(high-v)/(high-low);
  chart.setAttribute('viewBox','0 0 '+width+' '+height);
  chart.setAttribute('aria-label','History in dB '+data.join(', ')+(result===null?'':'. Forecast '+fmt(result))+(revealed?'. Actual '+fmt(actual):''));
  let svg='<g font-size="11" fill="#666e88" text-anchor="middle">';
  for(let i=0;i<=4;i++){
    const v=low+(high-low)*i/4;
    svg+='<path d="M35 '+y(v)+' H'+(width-9)+'" stroke="#e3e5ee"/><text x="15" y="'+(y(v)+4)+'">'+Number(v.toFixed(1))+'</text>';
  }
  times.forEach((t,i)=>{
    if(width>=400||i%2===0||i===7)svg+='<text x="'+x(i)+'" y="218">'+t+'</text>';
  });
  data.forEach((v,i)=>{
    if(!Number.isFinite(v))return;
    if(i&&Number.isFinite(data[i-1]))svg+='<path d="M'+x(i-1)+' '+y(data[i-1])+' L'+x(i)+' '+y(v)+'" fill="none" stroke="#4749c6" stroke-width="3"/>';
  });
  if(result!==null){
    svg+='<path d="M'+x(7)+' '+y(data[7])+' L'+x(8)+' '+y(result)+'" stroke="#ce5a12" stroke-width="2.5" stroke-dasharray="5 4"/><path transform="translate('+x(8)+' '+y(result)+')" d="M0 -7 L7 0 0 7 -7 0 Z" fill="#dc681e"><title>Forecast '+fmt(result)+'</title></path>';
  }
  data.forEach((v,i)=>{
    if(Number.isFinite(v))svg+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="5" stroke="white" stroke-width="2" fill="#4749c6"><title>'+times[i]+' · '+fmt(v)+'</title></circle>';
  });
  if(revealed)svg+='<circle cx="'+x(8)+'" cy="'+y(actual)+'" r="9" stroke="#007361" stroke-width="2.5" fill="none"><title>Actual '+fmt(actual)+'</title></circle>';
  chart.innerHTML=svg+'</g>';
}
function render(){
  const data=readings(), valid=data.every(Number.isFinite), ready=result!==null;
  const original=data.every((v,i)=>v===sample()[i]);
  $('latest').textContent=Number.isFinite(data[7])?fmt(data[7]):'—';
  $('value').textContent=ready?result.toFixed(2):'—';
  $('change').textContent=ready?(result>data[7]?'+':'')+fmt(result-data[7]):'—';
  $('trace').textContent=original?'Trace '+(index+1)+' of 12':'Custom sequence';
  $('run').disabled=!valid;
  $('download').disabled=!ready;
  $('reveal').disabled=!ready||!original;
  $('reveal').textContent=!original?'Actual unavailable':revealed?'Hide actual reading':'Reveal actual reading';
  $('answer').textContent=revealed?'Actual '+fmt(sample()[8])+' · Error '+fmt(Math.abs(result-sample()[8])):'';
  $('key').hidden=!revealed;
  plot();
  return valid;
}
function clearResult(){
  requestId++;result=null;revealed=false;
  const valid=render();
  notice(valid?'Run a forecast for these readings.':'Enter a number in each of the eight fields.',!valid);
  return valid;
}
async function run(){
  if(!clearResult())return;
  const id=requestId;
  $('run').disabled=true;notice('Computing forecast…');
  try{
    const response=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({snr_db:readings()}),signal:AbortSignal.timeout(15000)});
    if(!response.ok)throw Error();
    const prediction=(await response.json()).predicted_snr_db;
    if(!Number.isFinite(prediction))throw Error();
    if(id!==requestId)return;
    result=prediction;
    $('status').textContent='API online';$('status').className='ready';
    notice('Forecast updated · Phase 9 LSTM');
  }catch{
    if(id!==requestId)return;
    $('status').textContent='API error';$('status').className='';
    notice('Forecast failed. Check the local server and retry.',true);
  }
  render();
}
function load(){
  const row=sample();
  inputs.forEach((field,i)=>field.value=row[i]);
  run();
}
$('speed').onchange=()=>{index=0;load()};
$('next').onclick=()=>{index=(index+1)%12;load()};
$('reset').onclick=load;
$('inputs').oninput=clearResult;
$('form').onsubmit=e=>{e.preventDefault();if(examples)run()};
$('reveal').onclick=()=>{revealed=!revealed;render()};
$('download').onclick=()=>{
  const rows=[['time_ms','observed_db','predicted_db'],...readings().map((v,i)=>[(i-7)*0.5,v,'']),[0.5,revealed?sample()[8]:'',result]];
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\r\n')],{type:'text/csv'}));
  a.download='signal-forecast.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
new ResizeObserver(plot).observe($('plot'));
async function init(){
  inputs.forEach(f=>f.disabled=true);
  try{
    const response=await fetch('/assets/examples.json');
    if(!response.ok)throw Error();
    examples=await response.json();
    Object.keys(examples).sort((a,b)=>a-b).forEach(s=>$('speed').add(new Option(s+' m/s',s)));
    $('speed').value='15';
    [...inputs,$('next'),$('speed'),$('reset')].forEach(f=>f.disabled=false);
    load();
  }catch{notice('Examples could not load. Restart the server and refresh.',true);$('status').textContent='Unavailable'}
}
init();
