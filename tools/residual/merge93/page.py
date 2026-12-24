"""Write a self-contained local review of the per-frame V1 results."""
from .inventory import A,read,json

html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>InkPlane · 长尾 93 分实测</title>
<style>
*{box-sizing:border-box}body{max-width:1480px;margin:0 auto;padding:26px;background:#10171f;color:#e4edf6;font:15px/1.55 system-ui,"Microsoft YaHei";font-variant-numeric:tabular-nums}
h1{font-size:27px;margin:8px 0}header,nav,.flex{display:flex;flex-wrap:wrap;gap:12px;align-items:center}header{justify-content:space-between}a{color:#66ddd1}p,small{color:#a2b6c9}
button,select,input{font:inherit;color:inherit;border:1px solid #3a526a;background:#1c2938;border-radius:6px;padding:7px 12px}
button{cursor:pointer}button.on{border-color:#58d5ca;background:#163c43;color:#84f7de}
main{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));margin:17px 0}article{background:#1a2735;padding:17px;border-radius:8px}b{font-weight:600}article b{display:block;font-size:24px}
section{overflow:auto;max-height:63vh;margin:16px 0}table{width:100%;border-collapse:separate;border-spacing:0;white-space:nowrap;text-align:right;font-size:14px}
th{position:sticky;top:0;background:#253345;z-index:1;cursor:pointer}th,td{padding:9px;border-bottom:1px solid #2a3848}td:first-child,td:nth-child(2){text-align:left}
tr:hover{background:#1b2e3e}.bar{background:linear-gradient(90deg,#284553 var(--n),transparent var(--n))}.ok{color:#6fe8be}.hot{color:#ffb185}small{display:block}input{width:165px}
</style>
<header><h1>InkPlane　长尾图的 93 分体积</h1><nav><a href="README.md">口径与结论</a><a href="frames.csv">逐图表</a><a href="candidates.csv">候选与保护项</a><a href="packets.csv">实包校验</a><a href="../p2-r8-1220/teacher21/rd23/split4/review.html">H4 双图</a></nav></header>
<p>原生 4K · VMAF V1 91–95 范围内插值到 93 · 分母为同图 AOM P4 · 按总字节相除。下方实包链接供研究解码器使用。</p>
<nav id="tabs"></nav><main id="cards"></main>
<div class="flex"><input id="search" placeholder="图号、ID 或方法"><select id="status"><option value="all">全部结果</option><option value="under">已达 0.44×</option><option value="over">仍超 0.44×</option><option value="changed">切换了方法</option><option value="high">高于 0.70×</option></select><span id="count"></span><small>点击表头排序。默认按超出预算的字节降序。</small></div>
<section><table><thead id="head"></thead><tbody id="rows"></tbody></table></section>
<p>“参考”按每张图可用的旧配方确定，补齐曲线的来源见逐图表。实包列取与 93 分插值相同的配方，高侧实包分数至少为 93。独立筛选的最小过线包见逐图表的 actual 列。</p>
<script>
const data=__DATA__, el=k=>document.getElementById(k), num=x=>Math.round(x).toLocaleString("zh-CN");
const groups={actual:"原实包超线",old95:"原插值超线",union:"两组并集",check:"按作品留出",fit:"开发集"};
let group="actual", key="delta44", dir=-1;
const columns=[["frame","图号"],["method","选用方法"],["aom","P4 估计 B"],["prior","参考 B"],["bytes93","93 分估计 B"],["ratio","相对 P4"],["saved","节省 B"],["delta44","超预算 B"],["low","低侧实包"],["high","高侧实包"],["high_file","高侧 B"]];
function cohort(x,g){return g==="union"||g==="old95"&&+x.over95||g==="actual"&&+x.over_actual||x.split===g}
function show(){
el("tabs").innerHTML=Object.keys(groups).map(g=>'<button class="'+(g===group?'on':'')+'" data-g="'+g+'">'+groups[g]+' · '+data.filter(x=>cohort(x,g)).length+'</button>').join("");
let q=el("search").value.toLowerCase().trim(),s=el("status").value;
const list=data.filter(x=>cohort(x,group)&&[x.frame,x.id,x.method].some(v=>v.toLowerCase().includes(q))&&(s==="all"||s==="under"&&+x.delta44<=0||s==="over"&&+x.delta44>0||s==="changed"&&x.method!==x.baseline||s==="high"&&+x.ratio>.70));
const sum=k=>list.reduce((a,x)=>a+Number(x[k]),0);
el("cards").innerHTML=[["总字节比",list.length?(sum("bytes93")/sum("aom")).toFixed(6)+"×":"—"],["93 分估计 B",num(sum("bytes93"))],["同分节省 B",num(sum("saved"))],["达到 0.44×",list.filter(x=>+x.delta44<=0).length+' / '+list.length],["距总预算 B",num(sum("delta44"))]].map(([k,v])=>'<article><small>'+k+'</small><b>'+v+'</b></article>').join("");
el("count").textContent=list.length+" 张";
el("head").innerHTML="<tr>"+columns.map(([k,v])=>'<th data-k="'+k+'">'+v+(k===key?(dir<0?" ↓":" ↑"):"")+'</th>').join("")+"</tr>";
list.sort((x,y)=>dir*(["frame","method"].includes(key)?x[key].localeCompare(y[key],"en",{numeric:true}):x[key]-y[key]));
el("rows").innerHTML=list.map(x=>'<tr><td title="'+x.id+'">'+x.frame+'<small>'+x.split+' · '+x.id.slice(0,4)+'</small></td><td>'+x.method+'<small>参考 '+x.baseline+'</small></td><td>'+num(x.aom)+'</td><td>'+num(x.prior)+'</td><td>'+num(x.bytes93)+'</td><td class="bar '+(+x.delta44<=0?"ok":+x.ratio>.7?"hot":"")+'" style="--n:'+Math.min(100,100*x.ratio)+'%">'+Number(x.ratio).toFixed(4)+'×</td><td>'+num(x.saved)+'</td><td>'+num(x.delta44)+'</td>'+["lo","hi"].map((side,i)=>'<td><a href="selected/'+x.frame+'-'+side+'.pkt">'+Number(i?x.high:x.low).toFixed(4)+'</a></td>').join("")+'<td>'+num(x.high_file)+'</td></tr>').join("");
}
el("tabs").onclick=e=>{if(e.target.dataset.g){group=e.target.dataset.g;show()}};
el("head").onclick=e=>{let k=e.target.dataset.k;if(k){dir=k===key?-dir:-1;key=k;show()}};
el("search").oninput=el("status").onchange=show;show()
</script></html>"""
if __name__=='__main__':
    (A/'index.html').write_text(html.replace('__DATA__',json.dumps(read(A/'frames.csv'),ensure_ascii=False)),encoding='utf8')
