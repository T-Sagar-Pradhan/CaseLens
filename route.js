function route(input, cutoff=.45) {
  const text=input.toLowerCase().trim().replace(/\s+/g,' ');
  const counts=new Map();
  for(let n=3;n<=5;n++) for(let i=0;i+n<=text.length;i++){
    const key=text.slice(i,i+n);
    if(Object.hasOwn(model.weights,key)) counts.set(key,(counts.get(key)||0)+1);
  }
  const features=[...counts].map(([k,c])=>[k,c*model.weights[k][0]]);
  const norm=Math.hypot(...features.map(f=>f[1]))||1;
  const logits=model.bias.map((b,j)=>b+features.reduce((a,[k,w])=>a+w*model.weights[k][j+1]/norm,0));
  const denom=logits.reduce((a,l)=>a+Math.exp(l),0);
  const scores=model.labels.map((label,i)=>({label,p:Math.exp(logits[i])/denom})).sort((a,b)=>b.p-a.p);
  const risk=/fraud|stolen|scam|unauthori[sz]ed|not me|didn't make|don't recogni|hacked|lost my card/.test(text);
  const review=risk||!features.length||scores[0].p<cutoff;
  return {scores,queue:review?'Human review':scores[0].label,reason:risk?'Safety keyword':review?'Insufficient evidence':'Above routing threshold'};
}

// Conservative rules, independent of the classifier's score.
function guarded(input, cutoff=.45){
  const result=route(input,cutoff);
  const s=input.toLowerCase().replace(/\s+/g,' ');
  const checks=[
    [/never authori|someone else|not mine|tricked|did not request|was taken|without my permission|unknown merchant/,'Potential account risk'],
    [/\b(and|also|plus|as well as)\b/,'Possible multiple requests'],
    [/\b(fee|fees|interest|limit|policy|schedule|abroad|business|export|statement|subscription)\b/,'Possible unsupported topic']
  ];
  const match=checks.find(([pattern])=>pattern.test(s));
  return match ? {...result,queue:'Human review',reason:match[1]} : result;
}
