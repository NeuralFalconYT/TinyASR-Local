"use strict";
// TinyLID's native detection API: mono float32 16 kHz, up to 60s.
const fs = require("node:fs");
const path = require("node:path");
const {gunzipSync} = require("node:zlib");
const [model, input, candidates] = process.argv.slice(2);
const asset = name => path.join(__dirname, name);
const runtime = new WebAssembly.Module(fs.readFileSync(asset("tinyasr.wasm")));
const api = new WebAssembly.Instance(runtime, {env:{now:()=>performance.now()/1000}}).exports;
function put(data) {
  const p = api.tinylid_alloc(data.length);
  new Uint8Array(api.memory.buffer).set(data, p);
  return p;
}
function unpack(file) {
  return gunzipSync(fs.readFileSync(file), {maxOutputLength: 20000000});
}
const blob = unpack(model);
const mp = put(blob);
const lid = api.tinylid_load(mp, blob.length);
api.tinylid_dealloc(mp, blob.length);
if (!lid) throw Error("Invalid or incompatible TinyLID model");
try {
  const vad = unpack(asset("silero_vad.onnx.gz"));
  const vp = put(vad);
  const rc = api.tinylid_set_vad(lid, vp, vad.length);
  api.tinylid_dealloc(vp, vad.length);
  if (rc !== 0) throw Error("TinyLID could not load Silero VAD");
  const pcm = fs.readFileSync(input);
  if (!pcm.length || pcm.length % 4 || pcm.length > 60*16000*4)
    throw Error("No audio or invalid language detection sample");
  const audio = put(pcm);
  const list = put(Buffer.from(candidates+"\0"));
  const out = put(Buffer.alloc(64));
  const prob = put(Buffer.alloc(4));
  const result = api.tinylid_detect(lid, audio, pcm.length/4, list, out, 64, prob);
  if (result < 0) throw Error("TinyLID detection failed");
  const bytes = Buffer.from(api.memory.buffer);
  const code = bytes.toString("utf8", out, bytes.indexOf(0,out));
  const confidence = new DataView(api.memory.buffer).getFloat32(prob,true);
  console.log(JSON.stringify(result === 1 ? {code, confidence} : {code:null, confidence:0}));
} finally {
  api.tinylid_free(lid);
}
