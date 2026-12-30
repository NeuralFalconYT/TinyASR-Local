"use strict";
// Accept mono float32 PCM from FFmpeg, one continuous file session per job.
const fs = require("node:fs");
const path = require("node:path");
const {gunzipSync} = require("node:zlib");
const [language, model, output] = process.argv.slice(2);
const asset = name => path.join(__dirname, name);
const runtime = new WebAssembly.Module(fs.readFileSync(asset("tinyasr.wasm")));
const api = new WebAssembly.Instance(runtime, {env:{now:()=>performance.now()/1000}}).exports;
function put(data) {
  const p = api.tinyasr_alloc(data.length);
  new Uint8Array(api.memory.buffer).set(data,p);
  return [p,data.length];
}
function stringAt(p) {
  const b = Buffer.from(api.memory.buffer);
  return b.toString("utf8",p,b.indexOf(0,p));
}
const packed = name => put(gunzipSync(fs.readFileSync(name),{maxOutputLength:200000000}));
const err = api.tinyasr_alloc(512);
const engine = api.tinyasr_load(...packed(model),...packed(asset("silero_vad.onnx.gz")),err,512);
if (!engine) throw Error(stringAt(err));
const session = api.tinyasr_file_new(engine,put(Buffer.from(language+"\0"))[0],4,err,512);
if (!session) throw Error(stringAt(err));
const fd = fs.openSync(output,"wx");
let samples=0, count=0, mark=0;
function drain() {
  let p;
  while ((p=api.tinyasr_file_next(session))) {
    const words=JSON.parse(stringAt(p));
    if (words.length) fs.writeSync(fd,JSON.stringify(words)+"\n");
    count+=words.length;
  }
}
async function run() {
  let rest=Buffer.alloc(0);
  for await (const chunk of process.stdin) {
    const data=rest.length ? Buffer.concat([rest,chunk]) : chunk;
    const n=data.length-data.length%4;
    rest=data.subarray(n);
    if (!n) continue;
    const [p]=put(data.subarray(0,n));
    api.tinyasr_file_push(session,p,n/4);
    api.tinyasr_dealloc(p,n);
    drain();
    samples+=n/4;
    if (samples-mark>=16000) {
      console.log(samples/16000,count,api.memory.buffer.byteLength);
      mark=samples;
    }
  }
  if (rest.length || !samples) throw Error("Empty or incomplete PCM audio");
  api.tinyasr_file_finish(session);
  drain();
  console.log(samples/16000,count,api.memory.buffer.byteLength);
}
run().finally(()=>{
  fs.closeSync(fd);
  api.tinyasr_file_free(session);
  api.tinyasr_free(engine);
}).catch(e=>{console.error(e);process.exitCode=1;});
