// Fixed Khan original train/test evaluation; no Osimertinib model fitting.
// Node: node khan_benchmark.mjs Khan_xtrain.csv Khan_xtest.csv Khan_ytrain.csv Khan_ytest.csv NEW_RESULTS.json
import fs from 'node:fs';
function benchmark(raw){
const assert=(v,m)=>{if(!v)throw Error(m||"assertion")};
const matrix=s=>s.trim().split(/\r?\n/).slice(1).map(r=>r.split(",").map(Number));
const [X,T,yt,ys]=raw.map(matrix),y=yt.flat(),z=ys.flat();
assert(X.length===63&&T.length===20&&y.length===63&&z.length===20&&[...X,...T].every(x=>x.length===2308&&x.every(Number.isFinite)),"data shape");
const sum=a=>a.reduce((s,x)=>s+x,0),mean=a=>sum(a)/a.length,dot=(a,b)=>sum(a.map((x,i)=>x*b[i]));
function ranks(x){const ix=x.map((_,i)=>i).sort((a,b)=>x[a]-x[b]||a-b);let r=Array(x.length);for(let i=0;i<ix.length;){let j=i+1;while(j<ix.length&&x[ix[j]]===x[ix[i]])j++;for(let k=i;k<j;k++)r[ix[k]]=(i+j+1)/2/x.length;i=j}return r}
function blocks(w,x){const ix=x.map((_,i)=>i).filter(i=>Number.isFinite(x[i])).sort((a,b)=>x[a]-x[b]||a-b);const obs=[];for(const i of ix){const q=obs.at(-1);if(q&&q.v===x[i]){q.a++;q.c+=w[i]}else obs.push({v:x[i],a:1,c:w[i]})}return [obs,w.filter((_,i)=>!Number.isFinite(x[i])).sort((a,b)=>b-a)]}
function lower(w,x,mode){const [o,m]=blocks(w,x);if(mode==="dp"){let d=[0];for(let j=0;j<m.length;j++)d.push(d[j]+m[j]*(j+1));let s=0;for(const {a,c} of o){let nxt=d.map((v,j)=>v+c*(s+j+(a+1)/2));s+=a;for(let j=1;j<=m.length;j++)nxt[j]=Math.min(nxt[j],nxt[j-1]+m[j-1]*(s+j));d=nxt}return d.at(-1)/w.length}
let base=sum(m.map((t,i)=>t*(i+1))),a=0,c=0,h=[[0,0]];for(const q of o){base+=q.c*(a+m.length+(q.a+1)/2);a+=q.a;c-=q.c;while(h.length>=2){const [u,v]=h.at(-2),[s,t]=h.at(-1);if((t-v)*(a-s)<(c-t)*(s-u))break;h.pop()}h.push([a,c])}
let j=0;for(const t of m){while(j+1<h.length&&(h[j+1][0]-h[j][0])*t+h[j+1][1]-h[j][1]<=0)j++;base+=h[j][0]*t+h[j][1]}return base/w.length}
const bounds=(w,x,b,mode)=>[b+lower(w,x,mode),b-lower(w.map(v=>-v),x,mode)];
function box(w,x,b){let c=b+sum(w)*(w.length+1)/(2*w.length),r=0;for(let i=0;i<w.length;i++)for(let j=i+1;j<w.length;j++){let a=(w[i]-w[j])/(2*w.length);if(Number.isFinite(x[i])&&Number.isFinite(x[j]))c+=a*Math.sign(x[i]-x[j]);else r+=Math.abs(a)}return[c-r,c+r]}
function gap(w,x){const [o,m]=blocks(w,x);if(!m.length)return 0;return Math.max(m[0]-m.at(-1),...o.flatMap(q=>[Math.abs(q.a*m[0]-q.c),Math.abs(q.a*m.at(-1)-q.c)]))/w.length}
const ba=(y,s)=>.5*(sum(y.map((v,i)=>v&&s[i]?1:0))/sum(y.map(Number))+sum(y.map((v,i)=>!v&&!s[i]?1:0))/sum(y.map(v=>Number(!v))));
const auc=(y,s)=>mean(y.flatMap((v,i)=>v?y.flatMap((u,j)=>!u?[s[i]>s[j]?1:s[i]===s[j]?.5:0]:[]):[]));
function baBound(y,Z,cut){const [a,b]=cut;const ts=[a,...Z.flat().filter(t=>a<t&&t<=b)];const lo=ts.map(t=>ba(y,Z.map(([l,u],i)=>y[i]?l>t:u>t)));const hi=ts.map(t=>ba(y,Z.map(([l,u],i)=>y[i]?u>t:l>t)));return [[Math.min(...lo),Math.max(...hi)],[ba(y,Z.map(([l,u],i)=>y[i]?l>b:u>a)),ba(y,Z.map(([l,u],i)=>y[i]?u>a:l>b))]]}
let seed=20261128;const rng=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
function mask(n,k){const ix=Array.from({length:n},(_,i)=>i);for(let i=0;i<k;i++){const j=i+Math.floor(rng()*(n-i));[ix[i],ix[j]]=[ix[j],ix[i]]}return ix.slice(0,k)}
let maxErr=0,maxContainmentViolation=0;const trainRank=X.map(ranks),result=[],clean=[];
for(const cls of [1,2,3,4]){
const trainY=y.map(v=>v===cls),testY=z.map(v=>v===cls);const pos=trainRank.filter((_,i)=>trainY[i]),neg=trainRank.filter((_,i)=>!trainY[i]);const scores=Array.from({length:2308},(_,j)=>Math.abs(mean(pos.map(x=>x[j]))-mean(neg.map(x=>x[j]))));const panel=scores.map((_,i)=>i).sort((a,b)=>scores[b]-scores[a]||a-b).slice(0,100);
const rtr=X.map(x=>ranks(panel.map(j=>x[j]))),p=rtr.filter((_,i)=>trainY[i]),n=rtr.filter((_,i)=>!trainY[i]);const m1=panel.map((_,j)=>mean(p.map(x=>x[j]))),m0=panel.map((_,j)=>mean(n.map(x=>x[j])));const w=m1.map((v,j)=>v-m0[j]);const bias=-dot(w,m1.map((v,j)=>(v+m0[j])/2));
const st=T.map(x=>panel.map(j=>x[j])),s=st.map(x=>dot(w,ranks(x))+bias),env=n.map(x=>dot(w,x)+bias);const a=Math.min(...env),b=Math.max(...env);const refs=testY.map((v,i)=>v?-1:i).filter(i=>i>=0).slice(0,2);const ev=st.map((_,i)=>i).filter(i=>!refs.includes(i));
clean.push({class:cls,train_pos:sum(trainY.map(Number)),test_pos:sum(testY.map(Number)),ba:ba(testY,s.map(v=>v>0)),auc:auc(testY,s),source_negative_envelope:[a,b],refs:refs.map(i=>i+1),panel:panel.map(j=>j+1)});
for(const k of [7,10,20,30]){let rec={class:cls,k,n:0,exact_accepted:0,box_accepted:0,exact_wrong:0,box_wrong:0,exact_flip:0,box_flip:0,exact_width:0,box_width:0,cohorts:0,feasible:0,gap_pass:0,shared_tighter:0,shared_lo:0,ind_lo:0,shared_hi:0,ind_hi:0,shared_accepted:0,shared_wrong:0,shared_eval_n:0};
for(let rep=0;rep<30;rep++){const m=mask(100,k),Z=[],G=[];for(let i=0;i<st.length;i++){const x=st[i].slice();m.forEach(j=>x[j]=NaN);const ex=bounds(w,x,bias,"hull"),dp=bounds(w,x,bias,"dp"),bx=box(w,x,bias);const e=Math.max(Math.abs(ex[0]-dp[0]),Math.abs(ex[1]-dp[1]));maxErr=Math.max(maxErr,e);assert(e<1e-9,"DP mismatch");maxContainmentViolation=Math.max(maxContainmentViolation,bx[0]-ex[0],ex[1]-bx[1],ex[0]-s[i],s[i]-ex[1]);assert(bx[0]<=ex[0]+1e-9&&ex[1]<=bx[1]+1e-9&&ex[0]<=s[i]+1e-9&&s[i]<=ex[1]+1e-9,"containment");
Z.push(ex);G.push(gap(w,x));rec.n++;for(const [name,[l,u]] of [["exact",ex],["box",bx]]){rec[name+"_width"]+=u-l;const call=l>1e-9?1:u< -1e-9?-1:0;if(call){rec[name+"_accepted"]++;rec[name+"_wrong"]+=Number((call===1)!==testY[i]);rec[name+"_flip"]+=Number((call===1)!==(s[i]>0))}}}
if(process.env.RANKCERT_AUDIT_EXPORT)fs.appendFileSync(process.env.RANKCERT_AUDIT_EXPORT,JSON.stringify({cls,k,rep,mask:m,x:st,w,bias,labels:testY.map(Number),refs,ev,env:[a,b],Z})+'\n');
rec.cohorts++;const cut=[Math.max(...refs.map(i=>Z[i][0]-b)),Math.min(...refs.map(i=>Z[i][1]-a))];const pass=refs.every(i=>b-a>=G[i]);rec.gap_pass+=Number(pass);
if(cut[0]<=cut[1]&&pass){rec.feasible++;const ez=ev.map(i=>Z[i]),ey=ev.map(i=>testY[i]);const [ex,ind]=baBound(ey,ez,cut);assert(ind[0]<=ex[0]+1e-12&&ex[1]<=ind[1]+1e-12);rec.shared_tighter+=Number(ex[0]>ind[0]+1e-12||ex[1]<ind[1]-1e-12);rec.shared_lo+=ex[0];rec.ind_lo+=ind[0];rec.shared_hi+=ex[1];rec.ind_hi+=ind[1];rec.shared_eval_n+=ev.length;for(const i of ev){const c=Z[i][0]>cut[1]+1e-9?1:Z[i][1]<cut[0]-1e-9?-1:0;if(c){rec.shared_accepted++;rec.shared_wrong+=Number((c===1)!==testY[i])}}}
}
result.push(rec)}}
const agg=[7,10,20,30].map(k=>{const rr=result.filter(r=>r.k===k);const a={k};for(const f of Object.keys(rr[0]))if(f!=="class"&&f!=="k")a[f]=sum(rr.map(r=>r[f]));return {...a,exact_width:a.exact_width/a.n,box_width:a.box_width/a.n,exact_coverage:a.exact_accepted/a.n,box_coverage:a.box_accepted/a.n,shared_lo:a.shared_lo/a.feasible,ind_lo:a.ind_lo/a.feasible,shared_hi:a.shared_hi/a.feasible,ind_hi:a.ind_hi/a.feasible}});
return {dataset:"Khan ISLP original train/test",source_train:63,source_test:20,features:2308,clean,aggregate:agg,per_class:result,maxErr,maxContainmentViolation}
}
const args=process.argv.slice(2);if(args.length!==5)throw Error('need four CSV inputs and output');
const r=benchmark(args.slice(0,4).map(p=>fs.readFileSync(p,'utf8')));
fs.writeFileSync(args[4],JSON.stringify(r,null,2)+'\n',{flag:'wx'});
