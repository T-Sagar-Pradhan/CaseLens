import {mkdir,copyFile} from 'node:fs/promises';
const base=new URL('./node_modules/onnxruntime-web/dist/',import.meta.url),dst=new URL('./public/vendor/',import.meta.url);
await mkdir(dst,{recursive:true});
for(const f of ['ort.wasm.min.mjs','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm'])await copyFile(new URL(f,base),new URL(f,dst));
