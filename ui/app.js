"use strict";

const $ = (id) => document.getElementById(id);
const sound = new Audio();
const decoder = new OfflineAudioContext(1, 1, 44100);
const MAX_BYTES = 20 * 1024 * 1024;
const icons = {
  happy:   ["#ffe993", "#ffb534", "M30 59 Q50 85 70 59", "M26 44q6-11 12 0 M62 44q6-11 12 0"],
  sad:     ["#c4e6ff", "#75a9fb", "M35 70 Q50 52 65 70", "M24 37l11-5 M65 32l11 5 M32 44v5 M68 44v5"],
  angry:   ["#ffb397", "#ff676a", "M35 70 Q50 56 65 70", "M22 33l16 9 M62 42l16-9 M32 44v4 M68 44v4"],
  fear:    ["#e5ceff", "#b491f6", "M39 69a11 9 0 1 0 22 0a11 9 0 1 0-22 0", "M23 34l12-8 M65 26l12 8 M32 41v7 M68 41v7"],
  disgust: ["#d8f8af", "#85d489", "M30 65q7-11 20 0t20 0", "M24 37l14 6-14 4 M76 37l-14 6 14 4"],
  neutral: ["#e5e7fb", "#a6acd3", "M36 65h28", "M32 39v8 M68 39v8"]
};
let active = null;
const title = (value) => value[0].toUpperCase() + value.slice(1);
const clock = (value) => "0:" + String(Math.floor(value || 0)).padStart(2, "0");

function status(ready) {
  $("status").className = ready ? "ready" : "offline";
  $("status").textContent = ready ? "Model ready" : "Server offline";
}

function paint(canvas, buffer, color, progress = 0) {
  if (!buffer || !canvas.clientWidth) return;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const step = width < 180 ? 3.6 : 4.5;
  const count = Math.floor(width / step);
  const samples = buffer.getChannelData(0);
  const stride = samples.length / count;
  const peaks = [];
  for (let i = 0; i < count; i++) {
    let peak = 0;
    const end = Math.min(samples.length, Math.floor((i + 1) * stride));
    for (let j = Math.floor(i * stride); j < end; j += Math.max(1, Math.floor(stride / 110))) {
      peak = Math.max(peak, Math.abs(samples[j]));
    }
    peaks.push(peak);
  }
  const max = Math.max(...peaks, 0.0001);
  ctx.lineCap = "round";
  ctx.lineWidth = step * 0.57;
  peaks.forEach((peak, i) => {
    const x = step * (i + .5);
    const size = (height - 4) * Math.pow(peak / max, .54);
    ctx.strokeStyle = i / count < progress ? "#6746ea" : color;
    ctx.beginPath();
    ctx.moveTo(x, (height - size) / 2);
    ctx.lineTo(x, (height + size) / 2 + .3);
    ctx.stroke();
  });
}

function updateTime() {
  if (!active?.buffer) return;
  const duration = sound.duration && isFinite(sound.duration) ? sound.duration : active.buffer.duration;
  const position = sound.currentTime / duration;
  $("time").textContent = clock(sound.currentTime) + " / " + clock(duration);
  $("seek").value = Math.round(position * 1000);
  $("seek").setAttribute("aria-valuetext", $("time").textContent);
  paint($("wave"), active.buffer, "#bdb0f4", position);
}

function updatePlayback() {
  $("playback").setAttribute("aria-label", sound.paused ? "Play clip" : "Pause clip");
  $("playback").querySelector("use").setAttribute("href", sound.paused ? "#play" : "#pause");
}
for (const event of ["play", "pause", "ended"]) sound.addEventListener(event, updatePlayback);
sound.addEventListener("timeupdate", updateTime);
$("playback").onclick = () => {
  if (sound.paused) sound.play().catch(() => message("Audio playback is unavailable in this browser."));
  else sound.pause();
};
$("seek").oninput = (event) => {
  if (isFinite(sound.duration)) sound.currentTime = sound.duration * event.target.value / 1000;
  updateTime();
};
new ResizeObserver(updateTime).observe($("wave"));

function message(text) {
  $("error").textContent = text;
  $("error").hidden = !text;
}

function reset() {
  if (active) {
    active.controller.abort();
    sound.pause();
    sound.removeAttribute("src");
    sound.load();
    URL.revokeObjectURL(active.url);
    active = null;
  }
  $("file").value = "";
  $("upload").hidden = false;
  $("analysis").hidden = true;
  $("result").hidden = true;
  $("playback").disabled = $("seek").disabled = true;
  $("time").textContent = "";
  $("wave").width = 0;
  $("emotion").textContent = "";
  message("");
}

function renderPrediction(data) {
  const [light, dark, mouth, eyes] = icons[data.emotion];
  $("face").innerHTML = `<svg viewBox="0 0 100 100">
    <defs><radialGradient id="shade" cx=".35" cy=".23" r=".8">
    <stop stop-color="${light}"/><stop offset="1" stop-color="${dark}"/></radialGradient></defs>
    <circle fill="url(#shade)" cx="50" cy="50" r="47"/>
    <g stroke="#373148" fill="none" stroke-width="5" stroke-linecap="round" stroke-linejoin="round">
    <path d="${eyes}"/><path d="${mouth}"/></g></svg>`;
  const scores = Object.entries(data.scores).sort((a,b) => b[1]-a[1]);
  const best = scores[0][1];
  const lowest = scores[scores.length-1][1];
  const spread = best - lowest;
  $("scores").replaceChildren();
  for (const [key, score] of scores) {
    const row = document.createElement("div");
    row.className = "score";
    row.innerHTML = '<span></span><div class="bar"><i></i></div><span></span>';
    row.firstChild.textContent = title(key);
    row.lastChild.textContent = (score > 0 ? "+" : "") + score.toFixed(3);
    const fill = row.querySelector("i");
    // Scale every score against the same bounds, allowing negative decision values.
    fill.style.width = (spread ? 5 + 95 * (score - lowest) / spread : 100) + "%";
    $("scores").append(row);
  }
  $("busy").hidden = true;
  $("result").hidden = false;
  $("emotion").textContent = title(data.emotion);
  $("emotion").focus({preventScroll:true});
}

// M4A is decoded locally by the browser. Convert its PCM to a mono WAV for libsndfile.
function asWav(buffer) {
  const n = buffer.length, rate = buffer.sampleRate;
  const bytes = new ArrayBuffer(44 + 2*n);
  const view = new DataView(bytes);
  const text = (p, s) => [...s].forEach((c,i) => view.setUint8(p+i, c.charCodeAt(0)));
  const u16 = (p,v) => view.setUint16(p,v,true);
  const u32 = (p,v) => view.setUint32(p,v,true);
  text(0,"RIFF"); u32(4,36+2*n); text(8,"WAVEfmt "); u32(16,16);
  u16(20,1); u16(22,1); u32(24,rate); u32(28,rate*2); u16(32,2); u16(34,16);
  text(36,"data"); u32(40,2*n);
  const channels = Array.from({length:buffer.numberOfChannels},(_,i) => buffer.getChannelData(i));
  for (let i = 0; i < n; i++) {
    let value = 0;
    for (const c of channels) value += c[i];
    view.setInt16(44+i*2, Math.max(-32768, Math.min(32767, Math.round(value*32768/channels.length))), true);
  }
  return bytes;
}

async function analyze(file, sampleBuffer) {
  reset();
  if (!file || !/\.(wav|mp3|flac|m4a)$/i.test(file.name)) return message("Choose a WAV, MP3, M4A or FLAC file.");
  if (!file.size || file.size > MAX_BYTES) return message("Choose a nonempty file up to 20 MB.");
  const clip = {url: URL.createObjectURL(file), controller: new AbortController()};
  active = clip;
  $("filename").textContent = file.name;
  $("upload").hidden = true;
  $("analysis").hidden = false;
  $("busy").hidden = false;
  $("another").hidden = true;
  sound.src = clip.url;
  if (sampleBuffer) sound.play().catch(() => {});
  try {
    const raw = await file.arrayBuffer();
    if (active !== clip) return;
    let buffer;
    try {
      buffer = sampleBuffer || await decoder.decodeAudioData(raw.slice(0));
    } catch {
      throw Error("This browser could not decode the recording. Try exporting it as a WAV.");
    }
    if (active !== clip) return;
    if (buffer.duration < .25 || buffer.duration > 30) throw Error("Choose a recording between 0.25 and 30 seconds long.");
    clip.buffer = buffer;
    $("playback").disabled = $("seek").disabled = false;
    updateTime();
    const response = await fetch("/api/predict", {
      method:"POST", headers:{"X-Voice-Clip":"1","Content-Type":"application/octet-stream"},
      body: /\.m4a$/i.test(file.name) ? asWav(buffer) : raw, signal:clip.controller.signal
    });
    const data = await response.json();
    if (active !== clip) return;
    status(true);
    if (!response.ok) throw Error(data.error || "Cannot analyze this audio.");
    renderPrediction(data);
    $("another").hidden = false;
  } catch (error) {
    if (active !== clip) return;
    reset();
    if (error instanceof TypeError) {
      status(false);
      message("Cannot reach the local model. Start the server and reload this page.");
    } else message(error.message);
  }
}

$("reset").onclick = $("another").onclick = () => { reset(); $("browse").focus({preventScroll:true}); };
$("drop").onclick = () => $("file").click();
$("file").onchange = (event) => { if (event.target.files.length) analyze(event.target.files[0]); };
const dragged = (over) => {
  $("drop").classList.toggle("over", over);
  $("dropTitle").textContent = over ? "Release to analyze" : "Drop your audio file here";
};
for (const event of ["dragover","drop"]) window.addEventListener(event, (e) => e.preventDefault());
$("drop").ondragover = () => dragged(true);
$("drop").ondragleave = (event) => { if (!$("drop").contains(event.relatedTarget)) dragged(false); };
$("drop").ondrop = (event) => {
  dragged(false);
  if (event.dataTransfer.files.length !== 1) return message("Drop one audio file at a time.");
  analyze(event.dataTransfer.files[0]);
};
$("about").onclick = () => $("info").showModal();
$("info").onclick = (event) => {
  const box = $("info").getBoundingClientRect();
  if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom)
    $("info").close();
};

async function loadSample(path) {
  const response = await fetch(path);
  if (!response.ok) return;
  const raw = await response.arrayBuffer();
  const buffer = await decoder.decodeAudioData(raw.slice(0));
  const id = path.split("/").pop().padStart(2,"0");
  const file = new File([raw], "Sample " + id + ".wav", {type:"audio/wav"});
  const button = document.createElement("button");
  button.className = "sample";
  button.setAttribute("aria-label","Play and analyze sample " + id);
  button.innerHTML = '<span class="disc"><svg><use href="#play"/></svg></span><span><strong></strong><small></small></span><canvas aria-hidden="true"></canvas>';
  button.querySelector("strong").textContent = "Sample " + id;
  button.querySelector("small").textContent = buffer.duration.toFixed(1) + " sec";
  button.onclick = () => analyze(file,buffer);
  const canvas = button.querySelector("canvas");
  new ResizeObserver(() => paint(canvas, buffer, getComputedStyle(button).getPropertyValue("--tone").trim())).observe(canvas);
  return button;
}
async function init() {
  try {
    const response = await fetch("/api/status");
    const data = await response.json();
    status(response.ok && data.ready);
    const choices = await Promise.all(data.samples.map((p) => loadSample(p).catch(() => null)));
    $("choices").append(...choices.filter(Boolean));
    $("samples").hidden = !$("choices").children.length;
  } catch { status(false); }
}
init();
