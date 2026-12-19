export function features(text) {
 const tokens=text.toLowerCase().match(/[a-z0-9]+/g)?.slice(0,200)||[], s=tokens.join(' ');
 return [...tokens.map(w=>'w:'+w),...tokens.slice(1).map((b,i)=>'b:'+tokens[i]+' '+b),...[3,4].flatMap(n=>Array.from({length:Math.max(0,s.length-n+1)},(_,i)=>'c:'+s.slice(i,i+n)))];
}
export async function loadModel(base=new URL('./',import.meta.url)){
 const read=async path=>{const r=await fetch(new URL(path,base));if(!r.ok)throw Error('Model artifact unavailable');return r};
 const meta=await(await read('model-meta.json')).json();
 const chunks=await Promise.all(Array.from({length:meta.parts},(_,i)=>read('model-'+i+'.txt').then(r=>r.text())));
 const bytes=Uint8Array.from(atob(chunks.join('')),c=>c.charCodeAt(0));
 const model=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).json();
 return prepareModel(model,meta.metrics);
}
export function prepareModel(model,metrics) {
 const vocab=new Map(model.vocab.map((w,i)=>[w,i]));
 const weights=new Int8Array(Uint8Array.from(atob(model.weights),c=>c.charCodeAt(0)).buffer);
 return {model,metrics,vocab,weights};
}
const risk=/\b(stolen|scam|fraud|unauthori[sz]ed|hacked|not mine|someone else|never authori[sz]ed|lost (my |the )?card|never made|did not authori[sz]e|didn't authori[sz]e|do not recognize|don't recogni[sz]e)\b/i;
export function classify(engine,text,threshold=engine.metrics.threshold) {
 if(typeof text!=='string'||text.length>2000)throw Error('Enter a message of at most 2,000 characters.');
 const {model,vocab,weights}=engine, n=model.vocab.length;
 const counts=new Map();for(const word of features(text)){const i=vocab.get(word);if(i!==undefined)counts.set(i,(counts.get(i)||0)+1)}
 const pairs=[...counts].map(([i,c])=>[i,c*model.idf[i]]);
 const norm=Math.sqrt(pairs.reduce((s,[,v])=>s+v*v,0))||1;
 const logits=model.labels.map((_,j)=>(model.bias[j]+pairs.reduce((s,[i,v])=>s+v*weights[j*n+i]*model.scale/norm,0))/model.temp);
 const max=Math.max(...logits), e=logits.map(x=>Math.exp(x-max)),total=e.reduce((a,b)=>a+b,0);
 const ranked=model.labels.map((label,i)=>({label,confidence:e[i]/total})).sort((a,b)=>b.confidence-a.confidence);
 const urgent=risk.test(text),review=urgent||!pairs.length||ranked[0].confidence<threshold;
 return {ranked:ranked.slice(0,5),route:review?'human_review':ranked[0].label,urgent,reason:urgent?'Potential account-security issue':review?'Low model confidence or no known features':'Confidence passes selected threshold',confidence:ranked[0].confidence};
}
export function replay(windowSec=120,dedupe=true,seed=27) {
 let state=seed>>>0;const rng=()=>((state=(Math.imul(state,1664525)+1013904223)>>>0)/4294967296);
 const events=[],truth=new Set(),kindCount={clean:0,retry:0,double:0,partial:0,late:0};
 for(let i=0;i<1000;i++){
  const amount=10000+Math.floor(rng()*40000),t=Math.floor(rng()*100000),r=rng(),kind=r<.65?'clean':r<.8?'retry':r<.85?'double':r<.95?'partial':'late';
  kindCount[kind]++;
  const base={id:2*i,order:i,amount,ts:t};events.push(base);
  if(kind==='retry')events.push({...base});
  if(['double','late','partial'].includes(kind))events.push({id:2*i+1,order:i,amount:kind==='partial'?Math.floor(amount/2):amount,ts:t+(kind==='late'?900:30)});
  if(['double','late'].includes(kind))truth.add(i);
 }
 const unique=dedupe?[...new Map(events.map(e=>[e.id,e])).values()]:events;
 unique.sort((a,b)=>a.order-b.order||a.amount-b.amount||a.ts-b.ts);
 const flagged=new Map();for(let i=1;i<unique.length;i++){const a=unique[i-1],b=unique[i];if(a.order===b.order&&a.amount===b.amount&&b.ts-a.ts<=windowSec)flagged.set(b.order,{order:b.order,amount:b.amount/100,gap:b.ts-a.ts,sameEvent:a.id===b.id,actual:truth.has(b.order)})}
 const tp=[...flagged.keys()].filter(k=>truth.has(k)).length,fp=flagged.size-tp,fn=truth.size-tp;
 return {tp,fp,fn,orders:1000,events:events.length,truth:truth.size,precision:tp/(tp+fp||1),recall:tp/(tp+fn||1),rows:[...flagged.values()].sort((a,b)=>Number(a.actual)-Number(b.actual)).slice(0,20),kindCount};
}
