import assert from 'node:assert/strict';
import {decode,Tracker,iou,inRegion,LABELS} from './vision.mjs';
const count=3,data=new Float32Array(84*count),set=(j,i,v)=>data[j*count+i]=v;
for(let i=0;i<count;i++){[320+i,400,160,160].forEach((v,j)=>set(j,i,v))}
set(4,0,.9);set(4,1,.8);set(6,2,.85);
const boxes=decode(data,[1,84,count],{width:640,height:640,scale:1,padX:0,padY:0});
assert.equal(boxes.length,2);assert.equal(boxes[0].label,'person');assert.equal(boxes[1].label,'car');assert.equal(LABELS.length,80);assert(inRegion(boxes[0],640,640));assert.equal(iou(boxes[0],boxes[0]),1);
const tracker=new Tracker();const first=tracker.update(boxes),next=tracker.update(boxes.map(b=>({...b,x1:b.x1+1})));assert.deepEqual(first.map(b=>b.id),next.map(b=>b.id));tracker.reset();assert.equal(tracker.update(boxes)[0].id,1);
console.log('RoadVision decode, NMS, region and tracking checks passed');
