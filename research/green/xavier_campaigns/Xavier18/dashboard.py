from pathlib import Path
import json
root=Path(__file__).parent
data=json.loads((root/"results/main/SUMMARY.json").read_text(encoding="utf8"))
page="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Xavier 18 · Evidence under change</title>
<style>
*{box-sizing:border-box}body{background:#f1f3ed;color:#132c2d;font:16px/1.5 system-ui,sans-serif;margin:auto;max-width:1050px;padding:4vw}
header{display:flex;justify-content:space-between;font-size:13px;letter-spacing:.12em;border-bottom:2px solid;padding-bottom:12px}
h1{font-size:clamp(32px,5vw,55px);font-weight:650;letter-spacing:-.045em;line-height:1.07;margin:32px 0 14px}
p{max-width:76ch;color:#43585b}section{background:white;border-radius:16px;padding:clamp(16px,3vw,30px);margin:24px 0}
label{display:inline-block;margin-right:22px;font-size:14px;font-weight:600}select{display:block;padding:8px 12px;margin:6px 0 14px;background:#f8f9f6;border:1px solid #90a39c;border-radius:6px;font:inherit}
.bar{display:grid;grid-template-columns:minmax(105px,27%) auto 70px;gap:10px;align-items:center;margin:15px 0;font-size:15px}
i{background:#e8ede9;height:22px;border-radius:4px}b{display:block;background:#75968d;height:100%;border-radius:4px}
strong{text-align:right;font-variant-numeric:tabular-nums}.bar:nth-child(3) b{background:#006d65}h2{margin:0;font-size:22px}
small{color:#4d6665}.highlight{border-left:3px solid #ad6e23;padding-left:12px;font-weight:520}
</style>
<header><span>XAVIER 18</span><span>LOCAL CUDA / 03 SEEDS</span></header>
<h1>Can a learner recover<br>when the rules change?</h1>
<p>Each trial starts with older demonstrations. The learner can buy three more examples. A prediction earns credit only if all eight bits are correct.</p>
<section><h2>Transfer to unfamiliar histories</h2><p>6,144 predictions across 768 histories per setting. Each model gets the same questions.</p>
<label>Reply error rate<select id="noise"><option>0%</option><option selected>15%</option><option>30%</option></select></label>
<label>Questions<select id="policy"><option value="fixed">First three</option><option value="random">Random</option><option value="active">Active disagreement</option></select></label>
<div id="plot"></div><p class="highlight" id="insight"></p>
<small>The interval resamples whole histories and averages model seeds. It describes test-case variability only.</small></section>
<section><h2>Changing rules and noise</h2><p>One continuous stream, eight blocks. Each method uses the same three fixed questions per history. The adaptive method forgets some old evidence after each episode.</p>
<div id="stream"></div><small>Stream accuracy includes stable histories. Compare methods within this section.</small></section>
<p>This study uses a known set of bit permutations. It does not test general intelligence. See REPORT.md for assumptions, stress tests and limitations.</p>
<script>
const raw=DATA;
const byId=id=>document.getElementById(id);
function bars(id,values){
byId(id).innerHTML=values.map(([name,v])=>'<div class="bar"><span>'+name+'</span><i><b style="width:'+100*v+'%"></b></i><strong>'+(100*v).toFixed(2)+'%</strong></div>').join('');
}
function render(){
 const t=raw.transfer[parseInt(byId('noise').value)+'/'+byId('policy').value];
 bars('plot',[['Xavier 17',t.exact.reference],['Solver alone',t.exact.context],['Xavier 18 shared',t.exact.shared],['Features only',t.exact.features]]);
 const r=t.vs_context;
 byId('insight').textContent='Xavier 18 minus solver alone is '+r.delta_pp.toFixed(2)+' percentage points. The paired 95% interval runs from '+r.interval_pp.map(x=>x.toFixed(2)).join(' to ')+'.';
}
for(const id of ['noise','policy'])byId(id).onchange=render;
render();
const streams=Object.values(raw.changing_stream);
bars('stream',[['Reset each time','static'],['Cumulative','cumulative'],['Adaptive','adaptive'],['Shared alone','learned']].map(([name,k])=>[name,streams.reduce((a,s)=>a+s[k],0)/streams.length]));
</script></html>"""
(root/"RESULTS.html").write_text(page.replace("DATA;",json.dumps({k:data[k] for k in ["transfer","changing_stream"]})+";"),encoding="utf8")
