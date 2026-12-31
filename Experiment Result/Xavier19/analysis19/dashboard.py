from pathlib import Path
import csv,json
d=Path(__file__).resolve().parent
def read(name):
    with (d/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
rows=read("means.csv")+read("runs.csv")
assert len(rows)==24
html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Xavier 19 · Results explorer</title>
<style>
*{box-sizing:border-box}body{margin:auto;background:#f3f5f4;color:#12283b;max-width:1140px;padding:3.5vw;font:16px/1.5 system-ui,sans-serif}h1{font-size:clamp(32px,5vw,60px);letter-spacing:-.045em;line-height:1.1;margin:.35em 0}h2{font-size:22px;letter-spacing:-.02em;margin:0}small,header{font-weight:650;color:#206e63;letter-spacing:.08em}header{font-size:13px;border-bottom:1px solid #afc4be;padding-bottom:12px}p{max-width:84ch;margin:.7em 0;color:#3c5466}
section{background:white;margin:20px 0;padding:clamp(13px,2.4vw,30px);border-radius:14px;border:1px solid #dbe4e0}
.flex{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px}
select{font:inherit;padding:6px;border:1px solid #b1c4c6;background:#fafdfc;border-radius:6px;color:#11384b}label{font-size:14px}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}
th,td{padding:10px 8px;border-bottom:1px solid #e1e9e7}th:first-child,td:first-child{text-align:left}th{font-size:13px;color:#496173}tr.selected{background:#e5f6ed;font-weight:650}div.scroll{overflow:auto}td.bar{min-width:98px;background:linear-gradient(90deg,#bde7d9 var(--v),transparent var(--v))}td.change{color:#a4442c;font-weight:600}a{color:#00665c}.note{border-left:4px solid #ba5529;padding:0 14px;color:#7f3a24;font-size:15px}.sub{font-size:14px}
</style>
<header class="flex"><span>HEXCORE &nbsp; / &nbsp; XAVIER 19</span><span>18 FINAL MODELS &nbsp; · &nbsp; 2 × T4</span></header>
<h1>How much did Xavier retain?</h1>
<p>20M uniform replay won on the ten standard tasks across all three seeds. The largest gaps appear when familiar operations must be combined.</p>
<section><div class="flex"><h2>Retention and acquisition</h2><label>Training seed &nbsp;<select id="seed"><option value="">All three</option><option>1901</option><option>1913</option><option>1931</option></select></label></div>
<p class="sub">Exact accuracy in percent. Balanced averages five old and five new tasks. Lost counts previously correct cases that failed after the split.</p>
<div class="scroll"><table><thead><tr><th>Model</th><th>Old before</th><th>Old after</th><th>New after</th><th>Balanced</th><th>Lost / 640</th></tr></thead><tbody id="compare"></tbody></table></div>
<p class="note">Adaptive replay generated no fresh two-hop graph batches after the split. That depth accounts for the entire standard graph test. At 20M, removing graph narrows the old-task gap from 22.71 to 5.60 points.</p></section>
<section><div class="flex"><h2>Where performance breaks down</h2><label>Model &nbsp;<select id="model"></select></label></div>
<p class="sub" id="context"></p>
<div class="scroll"><table><thead><tr><th>Skill</th><th>Standard %</th><th>Harder probe %</th><th>Change (pp)</th><th>Probe</th></tr></thead><tbody id="probes"></tbody></table></div>
<p class="sub" id="goals"></p><p class="sub" id="loop"></p></section>
<section><h2>Noisy transfer</h2><p class="sub">All seeds, fixed questions, three unfamiliar types of history. Each panel includes 128 histories with eight exact answers each. The final column uses active questions.</p>
<div class="scroll"><table><thead><tr><th>Noise</th><th>X17 rehearsal</th><th>X18 shared</th><th>X19 20M uniform</th><th>X19 active</th></tr></thead><tbody id="transfer"></tbody></table></div>
<p>At 15% noise, active questioning improved on random by 0.62 points. The paired 95% interval spans −0.58 to +1.82 points.</p></section>
<p class="sub">Open synthetic evaluation · <a href="REPORT.md">Full review and recommended experiments</a> · <a href="runs.csv">Scores for every run</a></p>
<script>
const rows=DATA_ROWS, audit=DATA_AUDIT, el=id=>document.getElementById(id), name=r=>r.size+'M '+r.arm, pct=x=>(100*x).toFixed(2),bar=x=>'<td class="bar" style="--v:'+pct(x)+'%">'+pct(x)+'</td>';
const probes=[['Commands','language','Three operations'],['Tools','tools','First action only'],['Graph','direct_1','Direct, 12 hops','direct_12'],['Binding','binding','Overwrite and chain'],['Strings','strings','Unseen transformation'],['Logic','logic','Wider and composed'],['Shift','shift','Wider and conditional'],['Trust','trust','Source reversal'],['Causal','causal','Interventions hidden']];
el('model').innerHTML=rows.slice(0,6).map(r=>'<option>'+name(r)+'</option>').join('');
el('model').value='20M uniform';
function show(){
const group=rows.filter(r=>(r.seed||'')===el('seed').value), pick=el('model').value, r=group.find(x=>name(x)===pick);
el('compare').innerHTML=group.map(q=>'<tr class="'+(q===r?'selected':'')+'"><td>'+name(q)+'</td><td>'+pct(q.old_before)+'</td>'+bar(q.old_after)+bar(q.new_after)+bar(q.balanced)+'<td>'+Number(q.lost).toFixed(1)+'</td></tr>').join('');
el('context').textContent=pick+' · '+(r.seed?'Seed '+r.seed:'Three-seed mean')+' · 128 cases per panel shared across seeds. Graph compares one hop with twelve.';
el('probes').innerHTML=probes.map(([label,k,test,alt])=>{let a=r['task_'+k],b=r['task_'+(alt||k+'_stress')];return '<tr><td>'+label+'</td>'+bar(a)+bar(b)+'<td class="'+(b<a?'change':'')+'">'+pct(b-a)+'</td><td>'+test+'</td></tr>'}).join('');
el('goals').textContent='Actual tool goals reached in three actions or fewer were '+pct(r.task_tools_reach)+'%. Uniform random actions average 9.89%. Random distinct actions average 25.46%.';
el('loop').textContent='With a supplied loop count, graph performance at 12 hops was '+pct(r.task_loop_12)+'%. The evaluator managed the loop.';
}
el('seed').onchange=el('model').onchange=show;
el('transfer').innerHTML=Object.entries(audit.matched_percent).map(([k,r])=>'<tr><td>'+k+'%</td>'+[r.x17_rehearsal,r.x18_shared,r.fixed,r.active].map(v=>bar(v/100)).join('')+'</tr>').join('');
show();
</script></html>"""
(d/'XAVIER19.html').write_text(html.replace('DATA_ROWS',json.dumps(rows)).replace('DATA_AUDIT',(d/'audit.json').read_text()),encoding='utf8')
