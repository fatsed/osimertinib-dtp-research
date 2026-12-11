import fs from 'node:fs';
function render(raw){
const models=['linear_svm','logistic','nearest_centroid'];
const families=['random','weight','low_expression','high_expression'];
const rows=models.flatMap(m=>families.map(f=>[m,f,[7,10,20,30].map(k=>{const a=Object.values(raw.jobs).find(v=>v.result?.model===m).result.aggregate.find(v=>v.family===f&&v.k===k);return [a.score_cases,a.exact.accepted,a.box.accepted,a.exact.wrong,a.box.wrong,a.shared_mean_width,a.independent_mean_width]})]));
const W=496.063,H=354.331,ink='#20282e',muted='#56636e',grid='#d9e0e4',teal='#087f83',orange='#c16b36';
let s=[]; const add=x=>s.push(x), esc=x=>String(x).replace(/&/g,'&amp;').replace(/</g,'&lt;');
const t=(x,y,a,size=6.5,opts='')=>add(`<text x="${x}" y="${y}" font-size="${size}" ${opts}>${esc(a)}</text>`);
const rect=(x,y,w,h,fill,extra='')=>add(`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" ${extra}/>`);
const line=(x,y,x2,y2,stroke=grid,sw=.55,extra='')=>add(`<line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${sw}" ${extra}/>`);
const circle=(x,y,r,fill,stroke=fill,sw=.55)=>add(`<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}"/>`);
const rgb=(a,b,v)=>'#'+a.map((n,i)=>Math.round(n+(b[i]-n)*v).toString(16).padStart(2,'0')).join('');
const heading=(x,y,l,txt)=>{t(x,y,l,8,'font-weight="700"');t(x+12,y,txt,7,'font-weight="700"')};
add(`<svg xmlns="http://www.w3.org/2000/svg" width="175mm" height="125mm" viewBox="0 0 ${W} ${H}" font-family="Liberation Sans, Arial, sans-serif" fill="${ink}"><title>MILE controlled missingness: archived stratified certification results</title><desc>Three aligned heatmaps and a selective-error versus coverage scatter, from the original 674-profile controlled-mask protocol. Not the separate 672-profile evaluation-only audit.</desc>`);
rect(0,0,W,H,'#ffffff');
const specs=[{x:81,label:'a',title:'Exact coverage (%)',max:100,c:[0,101,111],f:a=>100*a[1]/a[0]}, {x:222,label:'b',title:'Exact − box (pp)',max:35,c:[30,86,155],f:a=>100*(a[1]-a[2])/a[0]}, {x:363,label:'c',title:'BA width reduction (pp)',max:55,c:[159,70,35],f:a=>100*(a[6]-a[5])}];
const top=37,cw=28,rh=12.6,groups=['Linear SVM','Logistic regression','Nearest centroid'],fl=['Random','Weight','Low expr.','High expr.'];
for(let i=0;i<3;i++){let y=top+i*(4*rh+7);t(8,y-2,groups[i],6.5,'font-weight="700"');for(let j=0;j<4;j++)t(76,y+j*rh+9,fl[j],6,'text-anchor="end" fill="'+muted+'"');}
for(const sp of specs){heading(sp.x,12,sp.label,sp.title);t(sp.x+56,23,'Missing genes (of 100)',6,'text-anchor="middle" fill="'+muted+'"');[7,10,20,30].forEach((k,i)=>t(sp.x+(i+.5)*cw,33,k,6.5,'text-anchor="middle"'));
rows.forEach((row,i)=>{let y=top+i*rh+Math.floor(i/4)*7;row[2].forEach((a,j)=>{let v=sp.f(a),q=Math.max(0,Math.min(1,v/sp.max)),fill=rgb([246,248,249],sp.c,q);rect(sp.x+j*cw,y,cw-.65,rh-.65,fill);t(sp.x+(j+.5)*cw,y+8.7,v===0?'0':v<.1?'<0.1':v.toFixed(1),6.1,`text-anchor="middle" fill="${q>.63?'#ffffff':ink}"`);});});
let ly=211;for(let j=0;j<40;j++)rect(sp.x+j*2.8,ly,2.9,4.5,rgb([246,248,249],sp.c,j/39));t(sp.x,ly+12,'0',6);t(sp.x+112,ly+12,sp.max,6,'text-anchor="end"');}
line(8,231,488,231,grid,.7);
heading(8,244,'d','Coverage is not correctness');
const x0=37,x1=299,y0=327,y1=256;const X=v=>x0+(x1-x0)*v/100,Y=v=>y0-(y0-y1)*v/2.6;
for(const v of [0,25,50,75,100]){line(X(v),y1,X(v),y0);t(X(v),y0+9,v,6,'text-anchor="middle"')};for(const v of [0,1,2]){line(x0,Y(v),x1,Y(v));t(x0-5,Y(v)+2,v,6,'text-anchor="end"')};line(x0,y1,x0,y0,ink);line(x0,y0,x1,y0,ink);t((x0+x1)/2,348,'Certified coverage (%)',6.5,'text-anchor="middle"');t(11,292,'Wrong among certified (%)',6.5,'text-anchor="middle" transform="rotate(-90 11 292)"');
let totals=[0,0,0,0,0], omitted=[0,0];for(const row of rows)for(const a of row[2]){for(let j=0;j<5;j++)totals[j]+=a[j];for(const [j,w] of [[1,3],[2,4]]){if(!a[j]){omitted[j-1]++;continue;}let x=X(100*a[j]/a[0]),y=Y(100*a[w]/a[j]);if(j===1)circle(x,y,1.75,teal,'#ffffff',.3);else rect(x-1.55,y-1.55,3.1,3.1,'none',`stroke="${orange}" stroke-width=".7"`);}}
const fmt=n=>n.toLocaleString('en-US');let xx=319;circle(xx+2,258,2,teal);t(xx+9,260,'Exact rank extrema',6.5);rect(xx+.4,267,3.2,3.2,'none',`stroke="${orange}" stroke-width=".8"`);t(xx+9,270,'Pairwise box',6.5);line(xx,278,487,278);t(xx,288,'All controlled-mask cases',7,'font-weight="700"');t(xx,298,`${fmt(totals[0])} repeated cases`,6.5);t(xx,308,`Exact: ${fmt(totals[1])} certified / ${fmt(totals[3])} wrong`,6.2);t(xx,318,`Box: ${fmt(totals[2])} certified / ${fmt(totals[4])} wrong`,6.2);t(xx,329,`Zero-coverage strata omitted: ${omitted[0]} exact, ${omitted[1]} box`,5.8,'fill="'+muted+'"');t(xx,341,'Original 674-profile protocol; includes references',5.8,'fill="'+muted+'"');
add('</svg>');
if (totals.join(',')!=='970560,478746,407351,4798,3747') throw Error('Unexpected aggregate counts');
return s.join('\n');
}
const raw=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
fs.writeFileSync(process.argv[3],render(raw));
