const assert=require('node:assert/strict');
for(const msg of ['stolen card payment failed','fraud refund','', '☀','my card was hacked']) assert.equal(route(msg).queue,'Human review');
assert.equal(route('charged twice for dinner').queue,'Duplicate');
let previous=Infinity;
for(const cutoff of [.25,.35,.45,.55,.65,.75]){
 const rows=model.cases.map(([s,y])=>[route(s,cutoff).queue,y]).filter(([q])=>q!=='Human review');
 assert(rows.length<=previous);
 previous=rows.length;
 console.log(cutoff,rows.length,'routed of 30;',rows.filter(([q,y])=>q!==y).length,'wrong');
}
