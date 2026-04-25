/**
 * SentioVision – Frontend App v4.1
 *
 * Fixes:
 *  1. Face box: canvas sized from videoEl.getBoundingClientRect(), x mirrored correctly
 *  2. Throttle: setInterval send (NOT rAF), with in-flight lock — hard 4fps cap
 *  3. Model output: server now validates weights are non-uniform before accepting
 */

const EMOTION_COLORS = {
  angry:"#ef4444", disgust:"#84cc16", fear:"#8b5cf6",
  happy:"#f59e0b", neutral:"#60a5fa", sad:"#6366f1", surprise:"#f472b6"
};
const EMOTION_EMOJI = {
  angry:"😠", disgust:"🤢", fear:"😨",
  happy:"😊", neutral:"😐", sad:"😢", surprise:"😲"
};
const EMOTIONS = ["angry","disgust","fear","happy","neutral","sad","surprise"];
const SERVER_FPS   = 4;      // frames per second sent to server
const EMA_ALPHA    = 0.25;   // bar smoothing

let cameraStream=null, websocket=null, isStreaming=false;
let sendInterval=null, inFlight=false;
let smoothedProbs={}, totalFrames=0, recentEmotions=[];
let displayFrameCount=0, lastFpsTs=Date.now();

// DOM
const videoEl       = document.getElementById("videoEl");
const overlayCanvas = document.getElementById("overlayCanvas");
const overlayCtx    = overlayCanvas.getContext("2d");
const noFaceOverlay = document.getElementById("noFaceOverlay");
const cameraBtn     = document.getElementById("cameraBtn");
const fpsDisplay    = document.getElementById("fpsDisplay");
const pingDot       = document.getElementById("pingDot");
const pingLabel     = document.getElementById("pingLabel");
const probBarsEl    = document.getElementById("probBars");
const statFaces     = document.getElementById("statFaces");
const statFrames    = document.getElementById("statFrames");
const recentEmojisEl= document.getElementById("recentEmojis");
const emotionEmoji  = document.getElementById("emotionEmoji");
const emotionName   = document.getElementById("emotionName");
const emotionConf   = document.getElementById("emotionConf");
const dropZone      = document.getElementById("dropZone");
const fileInput     = document.getElementById("fileInput");
const uploadPreview = document.getElementById("uploadPreview");
const uploadedImg   = document.getElementById("uploadedImg");
const uploadCanvas  = document.getElementById("uploadCanvas");
const uploadCtx     = uploadCanvas.getContext("2d");

// ─── Init bars ───────────────────────────────────────────────────────────
function initProbBars() {
  probBarsEl.innerHTML = "";
  EMOTIONS.forEach(em => {
    smoothedProbs[em] = 0;
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <span class="prob-label">${em[0].toUpperCase()+em.slice(1)}</span>
      <div class="prob-track"><div class="prob-fill" id="bar-${em}" style="background:${EMOTION_COLORS[em]};width:0%"></div></div>
      <span class="prob-pct" id="pct-${em}">0%</span>`;
    probBarsEl.appendChild(row);
  });
}

// ─── Analysis update ─────────────────────────────────────────────────────
function updateAnalysis(result) {
  if (!result.has_face || !result.emotion) {
    noFaceOverlay.style.display = "flex";
    emotionEmoji.textContent = "👁";
    emotionName.textContent  = "No Face";
    emotionConf.textContent  = "— % confidence";
    emotionName.style.color  = "var(--text)";
    EMOTIONS.forEach(em => {
      smoothedProbs[em] *= (1 - EMA_ALPHA);
      const p = Math.round(smoothedProbs[em]);
      document.getElementById(`bar-${em}`).style.width = p+"%";
      document.getElementById(`pct-${em}`).textContent = p+"%";
    });
    return;
  }
  noFaceOverlay.style.display = "none";

  const pred=result.emotion, emotion=pred.emotion, conf=pred.confidence;
  const probs=pred.probabilities||{};

  emotionEmoji.textContent = EMOTION_EMOJI[emotion]||"🙂";
  emotionName.textContent  = emotion[0].toUpperCase()+emotion.slice(1);
  emotionConf.textContent  = `${conf.toFixed(1)}% confidence`;
  emotionName.style.color  = EMOTION_COLORS[emotion]||"var(--text)";

  EMOTIONS.forEach(em => {
    const raw = probs[em]!==undefined ? probs[em] : 0;
    smoothedProbs[em] = EMA_ALPHA*raw + (1-EMA_ALPHA)*smoothedProbs[em];
    const p = Math.round(smoothedProbs[em]);
    document.getElementById(`bar-${em}`).style.width = p+"%";
    document.getElementById(`pct-${em}`).textContent = p+"%";
  });

  totalFrames++;
  statFaces.textContent  = result.face_count||0;
  statFrames.textContent = totalFrames;

  recentEmotions.unshift({emotion, emoji:EMOTION_EMOJI[emotion]||"🙂"});
  if (recentEmotions.length>14) recentEmotions.pop();
  renderRecent();

  // FPS (response-based)
  displayFrameCount++;
  if (Date.now()-lastFpsTs >= 1000) {
    fpsDisplay.textContent = displayFrameCount+" fps";
    displayFrameCount=0; lastFpsTs=Date.now();
  }
}

function renderRecent() {
  recentEmojisEl.innerHTML="";
  recentEmotions.forEach(({emotion,emoji})=>{
    const s=document.createElement("span");
    s.className="recent-emoji-item"; s.textContent=emoji; s.title=emotion;
    recentEmojisEl.appendChild(s);
  });
}

// ─── Face box ────────────────────────────────────────────────────────────
function syncCanvas() {
  // Use getBoundingClientRect — this is the ACTUAL rendered pixel size
  const r = videoEl.getBoundingClientRect();
  const w = Math.round(r.width), h = Math.round(r.height);
  if (overlayCanvas.width!==w || overlayCanvas.height!==h) {
    overlayCanvas.width=w; overlayCanvas.height=h;
  }
}

function drawFaceBoxes(result) {
  syncCanvas();
  overlayCtx.clearRect(0,0,overlayCanvas.width,overlayCanvas.height);
  if (!result.has_face || !result.emotion) return;

  const pred=result.emotion, box=pred.box;
  const color=EMOTION_COLORS[pred.emotion]||"#60a5fa";
  const label=`${pred.emotion[0].toUpperCase()+pred.emotion.slice(1)} ${pred.confidence.toFixed(1)}%`;

  const nW=videoEl.videoWidth||640, nH=videoEl.videoHeight||480;
  const sx=overlayCanvas.width/nW, sy=overlayCanvas.height/nH;

  // Mirror x: video is CSS-flipped (scaleX -1), so flip box x too
  const bx=(nW - box.x - box.w)*sx;
  const by=box.y*sy, bw=box.w*sx, bh=box.h*sy;

  overlayCtx.save();
  overlayCtx.strokeStyle=color; overlayCtx.lineWidth=2;
  overlayCtx.shadowColor=color; overlayCtx.shadowBlur=12;
  overlayCtx.strokeRect(bx,by,bw,bh);

  // Corner accents
  const cl=Math.min(bw,bh)*0.16;
  overlayCtx.lineWidth=3;
  [[bx,by,1,1],[bx+bw,by,-1,1],[bx,by+bh,1,-1],[bx+bw,by+bh,-1,-1]].forEach(([cx,cy,dx,dy])=>{
    overlayCtx.beginPath();
    overlayCtx.moveTo(cx+dx*cl,cy); overlayCtx.lineTo(cx,cy); overlayCtx.lineTo(cx,cy+dy*cl);
    overlayCtx.stroke();
  });
  overlayCtx.restore();

  // Label
  overlayCtx.font="bold 12px 'DM Sans',sans-serif";
  const tw=overlayCtx.measureText(label).width+20;
  const ly=by>32?by-26:by+bh+4;
  overlayCtx.fillStyle=color;
  overlayCtx.beginPath(); overlayCtx.roundRect(bx,ly,tw,22,5); overlayCtx.fill();
  overlayCtx.fillStyle="#fff"; overlayCtx.shadowBlur=0;
  overlayCtx.fillText(label,bx+10,ly+15);
}

// ─── Camera ───────────────────────────────────────────────────────────────
async function startCamera() {
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video:{width:{ideal:1280},height:{ideal:720},facingMode:"user"}, audio:false
    });
    videoEl.srcObject = cameraStream;
    await videoEl.play();
    isStreaming = true;
    setCameraBtn(true);
    openWebSocket();
  } catch(e) { alert("Camera access denied: "+e.message); }
}

function stopCamera() {
  isStreaming=false;
  if(sendInterval){clearInterval(sendInterval);sendInterval=null;}
  if(cameraStream){cameraStream.getTracks().forEach(t=>t.stop());cameraStream=null;}
  if(websocket){websocket.close();websocket=null;}
  videoEl.srcObject=null;
  overlayCtx.clearRect(0,0,overlayCanvas.width,overlayCanvas.height);
  noFaceOverlay.style.display="none";
  setCameraBtn(false); setOnline(false);
  fpsDisplay.textContent="— fps"; inFlight=false;
}

window.toggleCamera=function(){ isStreaming?stopCamera():startCamera(); };

function setCameraBtn(on){
  cameraBtn.className = on?"ctrl-btn danger":"ctrl-btn primary";
  cameraBtn.innerHTML = on
    ? `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg> Stop Camera`
    : `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="4"/><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/></svg> Start Camera`;
}
function setOnline(on){
  pingDot.className=    "ping-dot"+(on?" online":"");
  pingLabel.textContent= on?"Live":"Offline";
}

// ─── WebSocket ───────────────────────────────────────────────────────────
function openWebSocket(){
  const proto=location.protocol==="https:"?"wss":"ws";
  websocket=new WebSocket(`${proto}://${location.host}/ws/stream`);
  websocket.binaryType="arraybuffer";
  websocket.onopen=()=>{ setOnline(true); startSendLoop(); };
  websocket.onclose=()=>{ setOnline(false); if(sendInterval){clearInterval(sendInterval);sendInterval=null;} };
  websocket.onerror=()=>setOnline(false);
  websocket.onmessage=(evt)=>{
    try{ const r=JSON.parse(evt.data); drawFaceBoxes(r); updateAnalysis(r); }catch(_){}
  };
}

// ─── Send loop — setInterval at SERVER_FPS, NOT requestAnimationFrame ────
// This is the fix for the 130fps/10s bug. rAF fires at 60fps. setInterval
// fires at exactly SERVER_FPS regardless of monitor refresh rate.
// The inFlight lock ensures we never queue more than one blob at a time.
function startSendLoop(){
  if(sendInterval) clearInterval(sendInterval);
  inFlight=false;

  sendInterval=setInterval(()=>{
    if(!isStreaming||!websocket||websocket.readyState!==WebSocket.OPEN) return;
    if(inFlight) return;          // still waiting on previous frame — skip tick
    if(!videoEl.videoWidth) return;

    inFlight=true;
    try{
      // OffscreenCanvas: draw un-mirrored (server needs real pixel coords)
      const oc=new OffscreenCanvas(videoEl.videoWidth,videoEl.videoHeight);
      oc.getContext("2d").drawImage(videoEl,0,0);
      oc.convertToBlob({type:"image/jpeg",quality:0.7}).then(blob=>{
        blob.arrayBuffer().then(buf=>{
          if(websocket&&websocket.readyState===WebSocket.OPEN) websocket.send(buf);
          inFlight=false;
        }).catch(()=>{inFlight=false;});
      }).catch(()=>{inFlight=false;});
    }catch(e){inFlight=false;}
  }, Math.floor(1000/SERVER_FPS));
}

// ─── Upload ───────────────────────────────────────────────────────────────
dropZone.addEventListener("click",()=>fileInput.click());
fileInput.addEventListener("change",()=>{ if(fileInput.files[0]) handleFile(fileInput.files[0]); });
dropZone.addEventListener("dragover",e=>{e.preventDefault();dropZone.classList.add("drag-over");});
dropZone.addEventListener("dragleave",()=>dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop",e=>{
  e.preventDefault();dropZone.classList.remove("drag-over");
  const f=e.dataTransfer.files[0];
  if(f&&f.type.startsWith("image/")) handleFile(f);
});

async function handleFile(file){
  uploadedImg.src=URL.createObjectURL(file);
  dropZone.style.display="none"; uploadPreview.style.display="block";
  await new Promise(r=>{uploadedImg.onload=r;});
  const fd=new FormData(); fd.append("file",file);
  try{
    const res=await fetch("/api/predict",{method:"POST",body:fd});
    const result=await res.json();
    drawUploadBoxes(result); updateAnalysis(result);
  }catch(e){console.error(e);}
}

function drawUploadBoxes(result){
  uploadCanvas.width=uploadedImg.offsetWidth; uploadCanvas.height=uploadedImg.offsetHeight;
  uploadCtx.clearRect(0,0,uploadCanvas.width,uploadCanvas.height);
  if(!result.has_face||!result.emotion) return;
  const pred=result.emotion,box=pred.box;
  const color=EMOTION_COLORS[pred.emotion]||"#60a5fa";
  const label=`${pred.emotion[0].toUpperCase()+pred.emotion.slice(1)} ${pred.confidence.toFixed(1)}%`;
  const sx=uploadCanvas.width/(uploadedImg.naturalWidth||uploadCanvas.width);
  const sy=uploadCanvas.height/(uploadedImg.naturalHeight||uploadCanvas.height);
  const bx=box.x*sx,by=box.y*sy,bw=box.w*sx,bh=box.h*sy;
  uploadCtx.strokeStyle=color;uploadCtx.lineWidth=2.5;
  uploadCtx.shadowColor=color;uploadCtx.shadowBlur=10;
  uploadCtx.strokeRect(bx,by,bw,bh);
  uploadCtx.font="bold 12px 'DM Sans',sans-serif";
  const tw=uploadCtx.measureText(label).width+20;
  const ly=by>30?by-26:by+bh+4;
  uploadCtx.fillStyle=color;
  uploadCtx.beginPath();uploadCtx.roundRect(bx,ly,tw,22,5);uploadCtx.fill();
  uploadCtx.shadowBlur=0;uploadCtx.fillStyle="#fff";
  uploadCtx.fillText(label,bx+10,ly+15);
}

// ─── Mode switch ──────────────────────────────────────────────────────────
window.switchMode=function(mode){
  document.getElementById("btnCamera").classList.toggle("active",mode==="camera");
  document.getElementById("btnUpload").classList.toggle("active",mode==="upload");
  document.getElementById("cameraContainer").style.display=mode==="camera"?"block":"none";
  document.getElementById("uploadContainer").style.display=mode==="upload"?"block":"none";
  document.getElementById("cameraBtn").style.display=mode==="camera"?"flex":"none";
  if(mode==="upload"&&isStreaming) stopCamera();
};

// ─── Boot ─────────────────────────────────────────────────────────────────
initProbBars();
