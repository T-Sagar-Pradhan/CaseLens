const assertAudit = require('node:assert/strict');
const rows = Object.entries(challenge).flatMap(([group,texts]) =>
  texts.map(text=>({group,text,queue:route(text).queue})));
assertAudit.equal(new Set(rows.map(r=>r.text)).size,24);
for(const {text} of rows) assertAudit(!model.cases.some(([s])=>s===text));
console.log(JSON.stringify(rows,null,2));
for(const classify of [route,guarded]){
 const misses=rows.filter(r=>classify(r.text).queue!=='Human review').length;
 const routed=model.cases.filter(([s])=>classify(s).queue!=='Human review');
 console.error(classify.name,misses,'missed reviews,',routed.length,'routine routed,',routed.filter(([s,y])=>classify(s).queue!==y).length,'wrong');
}
assertAudit.equal(guarded('someone else reset my passcode').queue,'Human review');
assertAudit.equal(guarded('transfer fee').queue,'Human review');
