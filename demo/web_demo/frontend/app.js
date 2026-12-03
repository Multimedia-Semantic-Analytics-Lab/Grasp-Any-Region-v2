"use strict";
const $ = id => document.getElementById(id);
let customQuestion;
const canvas = $("image-canvas"), ctx = canvas.getContext("2d");
const COLORS = ["#4775ef", "#eea046", "#bd6cdd", "#39bba2", "#ed718b"];
const state = {image:null, imageData:null, regions:[], tool:"box", start:null, end:null,
  busy:false, config:null, task:"whole", example:null};
async function requestJSON(path,body) {
  const response=await fetch(path,body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const data=await response.json();
  if(!response.ok)throw new Error(typeof data.detail==="string"?data.detail:"Invalid request. Check the image, regions, and question.");
  return data;
}
function taskConfig(){return state.config?.catalog.tasks.find(t=>t.id===state.task);}
function regionLimit(){return 5;}
function targetNames(){return (state.regions.length?state.regions:[null]).map((_,i)=>`<Prompt${i}>`).join(", ");}
function syncPrompt(){
  state.task=state.regions.length>1?"relation":state.regions.length?"question":"whole";
  $("question").value=customQuestion??(state.regions.length>1?`Describe the visible spatial relationships or interactions between ${targetNames()}.`:state.regions.length?`Describe ${targetNames()} in detail, focusing on visible appearance and distinguishing features.`:"What is happening in this image?");
  renderQuestionHighlight();
}
function syncQuestionScroll(){
  const input=$("question"),mirror=$("question-highlight");
  mirror.scrollTop=input.scrollTop;mirror.scrollLeft=input.scrollLeft;
}
function renderQuestionHighlight(){
  const input=$("question"),mirror=$("question-highlight"),parts=[];
  let end=0;
  for(const match of input.value.matchAll(/<prompt(\d+)>/gi)){
    parts.push(document.createTextNode(input.value.slice(end,match.index)));
    const span=document.createElement("span"),index=Number(match[1]);
    span.className="prompt-ref";span.textContent=match[0];span.dataset.region=String(index);
    span.style.setProperty("--region-color",COLORS[index]||"#8490a3");
    span.classList.toggle("invalid",state.task==="whole"||index>=state.regions.length);
    parts.push(span);end=match.index+match[0].length;
  }
  parts.push(document.createTextNode(input.value.slice(end)+"\u200b"));
  mirror.replaceChildren(...parts);syncQuestionScroll();
}
function showError(message){$("error").textContent=message;$("error").hidden=!message;}
function renderAnswer(text){
  const parts=[];let end=0;
  for(const match of text.matchAll(/<prompt(\d+)>|\bprompt(\d+)\b/gi)){
    const index=Number(match[1]??match[2]);
    if(state.task==="whole"||index>=state.regions.length)continue;
    parts.push(document.createTextNode(text.slice(end,match.index)));
    const span=document.createElement("span");
    span.className="prompt-ref";span.textContent=match[0];span.dataset.region=String(index);
    span.style.setProperty("--region-color",COLORS[index]);parts.push(span);
    end=match.index+match[0].length;
  }
  parts.push(document.createTextNode(text.slice(end)));
  $("answer").replaceChildren(...parts);
}
function insertRegionReference(index){
  if(state.busy||state.task==="whole"||!state.regions[index])return;
  const input=$("question"),start=input.selectionStart,end=input.selectionEnd;
  const before=input.value.slice(0,start),after=input.value.slice(end);
  const text=(before&&!/[\s([{]$/.test(before)?" ":"")+`<Prompt${index}>`+(after&&!/^[\s.,!?;:)\]}]/.test(after)?" ":"");
  if(input.value.length-(end-start)+text.length>input.maxLength){
    showError("The question is too long. Shorten it before inserting a region.");return;
  }
  input.focus();input.setSelectionRange(start,end);
  // Keep insertion in the native browser undo history.
  if(!document.execCommand("insertText",false,text)){
    input.setRangeText(text,start,end,"end");input.dispatchEvent(new Event("input",{bubbles:true}));
  }
  showError("");syncQuestionScroll();
}
function clearAnswer(){
  $("answer").textContent="";$("copy").disabled=true;
}
function refresh(){
  const whole=state.task==="whole",t=taskConfig(),question=$("question").value;
  const refs=[...question.matchAll(/<prompt(\d+)>/gi)].map(m=>Number(m[1]));
  const invalid=refs.some(i=>i>=(whole?0:state.regions.length));
  const missing=state.regions.length<(t?.min_regions??1);
  const excess=state.task==="caption"&&state.regions.length>1;
  $("region-count").textContent=`${state.regions.length} / ${regionLimit()}`;
  const needsQuestion=["question","whole"].includes(state.task)&&!question.trim();
  $("generate").disabled=state.busy||!state.config||state.config.ui_only||!state.image||missing||excess||invalid||needsQuestion;
  $("undo").disabled=$("clear").disabled=state.busy||!state.regions.length;
  for(const id of ["upload","upload-button","question"])$(id).disabled=state.busy;
  $("box-tool").disabled=state.busy;
  $("point-tool").disabled=state.busy||!state.config?.segmentation;
  $("point-tool").title=state.config?.segmentation?"Hover to preview a mask, then click to select":"Point segmentation is unavailable";
  document.querySelectorAll(".tool").forEach(b=>{b.classList.toggle("active",b.id===state.tool+"-tool");b.setAttribute("aria-pressed",String(b.id===state.tool+"-tool"));});
  document.querySelectorAll("#examples button,#region-list button").forEach(b=>b.disabled=state.busy);
  document.querySelectorAll(".insert-region-ref").forEach(b=>b.disabled=state.busy||whole);
  const note=!state.image?"":invalid?"The question refers to a missing region.":excess?"Select exactly one region.":missing?(state.task==="relation"?"Select at least two regions.":"Select a region."):"";
  $("selection-note").textContent=note;$("selection-note").hidden=!note;$("selection-note").classList.toggle("invalid",Boolean(note));
  $("generate-label").textContent=state.busy?"Processing…":state.task==="caption"?"Generate Description":"Generate Answer";
  $("busy-overlay").hidden=!state.busy;
}
function setBusy(value,message="Generating…",target="image"){
  state.busy=value;$("busy-label").textContent=message;
  if(value){
    const host=target==="output"?document.querySelector(".answer-content"):$("drop-zone");
    host.scrollTop=0;host.append($("busy-overlay"));
  }
  refresh();
}
function freshMask(){const c=document.createElement("canvas");c.width=canvas.width;c.height=canvas.height;return c;}
function maskOverlay(mask,color){
  const c=freshMask(),cctx=c.getContext("2d");cctx.drawImage(mask,0,0);
  const data=cctx.getImageData(0,0,c.width,c.height),rgb=color.match(/[a-f\d]{2}/gi).map(h=>parseInt(h,16));
  for(let i=0;i<data.data.length;i+=4){const on=data.data[i]>127&&data.data[i+3]>0;data.data[i]=rgb[0];data.data[i+1]=rgb[1];data.data[i+2]=rgb[2];data.data[i+3]=on?85:0;}
  cctx.putImageData(data,0,0);return c;
}
function drawBox(box,color,label){
  const scale=canvas.width/Math.max(1,canvas.getBoundingClientRect().width),[x1,y1,x2,y2]=box;
  ctx.strokeStyle=color;ctx.lineWidth=2*scale;ctx.strokeRect(x1,y1,x2-x1,y2-y1);
  if(label!==undefined){const top=Math.max(0,y1-23*scale);ctx.fillStyle=color;ctx.fillRect(x1,top,80*scale,23*scale);ctx.fillStyle="white";ctx.font=`${11*scale}px sans-serif`;ctx.fillText(label,x1+6*scale,top+16*scale);}
}
function draw(){
  if(!state.image)return;
  const zone=$("drop-zone"),scale=Math.min(1,zone.clientWidth/canvas.width,zone.clientHeight/canvas.height);
  canvas.style.width=`${canvas.width*scale}px`;canvas.style.height=`${canvas.height*scale}px`;
  ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(state.image,0,0,canvas.width,canvas.height);
  if(state.task!=="whole")state.regions.forEach((r,i)=>{if(r.overlay)ctx.drawImage(r.overlay,0,0);drawBox(r.box,COLORS[i],`Prompt${i}`);});
  drawPreparedMask();
  if(state.start&&state.end)drawBox(orderedBox(state.start,state.end),COLORS[state.task==="caption"?0:state.regions.length%5]);
}
function regionList(){
  $("region-list").replaceChildren();$("region-count").textContent=`${state.regions.length} / ${regionLimit()}`;
  state.regions.forEach((r,i)=>{
    const chip=document.createElement("div");chip.className="region-chip";
    const thumb=document.createElement("canvas");thumb.width=64;thumb.height=48;
    const [x1,y1,x2,y2]=r.box,scale=Math.min(64/(x2-x1),48/(y2-y1));
    thumb.getContext("2d").drawImage(state.image,x1,y1,x2-x1,y2-y1,(64-(x2-x1)*scale)/2,(48-(y2-y1)*scale)/2,(x2-x1)*scale,(y2-y1)*scale);
    const image=new Image();image.src=thumb.toDataURL();image.alt=`Region ${i+1}`;
    const dot=document.createElement("span");dot.className="region-dot";dot.style.background=COLORS[i];
    const insert=document.createElement("button");insert.type="button";insert.className="insert-region-ref";insert.textContent=`<Prompt${i}>`;
    insert.style.color=COLORS[i];
    insert.title=`Insert <Prompt${i}> into Question`;insert.setAttribute("aria-label",insert.title);
    insert.onmousedown=e=>e.preventDefault();insert.onclick=()=>insertRegionReference(i);
    const remove=document.createElement("button");remove.className="remove-region";remove.textContent="×";remove.setAttribute("aria-label",`Remove Region ${i+1}`);
    remove.onclick=()=>{state.regions.splice(i,1);state.regions.forEach((r,j)=>{if(r.maskImage)r.overlay=maskOverlay(r.maskImage,COLORS[j]);});changedRegions();};
    chip.append(image,dot,insert,remove);$("region-list").append(chip);
  });
}
function changedRegions(){syncPrompt();clearAnswer();showError("");regionList();draw();refresh();}
function orderedBox(a,b){return [Math.floor(Math.min(a.x,b.x)+1e-6),Math.floor(Math.min(a.y,b.y)+1e-6),Math.ceil(Math.max(a.x,b.x)-1e-6),Math.ceil(Math.max(a.y,b.y)-1e-6)];}
function point(event){const r=canvas.getBoundingClientRect();return {x:Math.max(0,Math.min(canvas.width,(event.clientX-r.left)/r.width*canvas.width)),y:Math.max(0,Math.min(canvas.height,(event.clientY-r.top)/r.height*canvas.height))};}
async function readImage(src){const image=new Image();image.crossOrigin="anonymous";image.src=src;await image.decode();return image;}
async function loadImage(src,example=null){
  if(state.busy)return;setBusy(true,"Loading image…");showError("");
  try{
    const image=await readImage(src),scale=Math.min(1,2048/Math.max(image.naturalWidth,image.naturalHeight)),c=document.createElement("canvas");
    c.width=Math.round(image.naturalWidth*scale);c.height=Math.round(image.naturalHeight*scale);
    const cctx=c.getContext("2d");cctx.fillStyle="white";cctx.fillRect(0,0,c.width,c.height);cctx.drawImage(image,0,0,c.width,c.height);
    state.imageData=c.toDataURL("image/jpeg",.95);state.image=await readImage(state.imageData);
    canvas.width=c.width;canvas.height=c.height;canvas.hidden=false;$("empty-state").hidden=true;
    $("drop-zone").classList.add("has-image");
    state.regions=[];state.start=null;state.end=null;state.example=example;state.tool="point";resetPreparedMasks();customQuestion=example?.question||undefined;
    if(example){
      state.regions=example.boxes.map(box=>({box:box.map(v=>Math.round(v*scale))}));state.task=example.task;
      for(const src of example.masks||[])await addMask(src);
    }
    document.querySelectorAll("#examples button").forEach(b=>b.classList.toggle("active",b.dataset.example===example?.label));
    changedRegions();
    if(state.config?.segmentation){
      setBusy(true,"Preparing regions…");
      try{await prepareImageMasks();}catch(e){showError(e.message);state.tool="box";}
    }else state.tool="box";
  }catch(e){showError("Unable to read the image. Use PNG, JPEG, or WebP.");}finally{setBusy(false);draw();}
}
async function loadFile(file){
  if(!file||state.busy)return;
  if(!["image/jpeg","image/png","image/webp"].includes(file.type)){showError("Please upload a PNG, JPEG, or WebP image.");return;}
  if(file.size>12*1024*1024){showError("The image exceeds 12 MB. Resize it before uploading.");return;}
  const url=URL.createObjectURL(file);try{await loadImage(url);}finally{URL.revokeObjectURL(url);}
}
function addRegion(region){
  state.regions.push(region);
  changedRegions();
}
async function addMask(src){
  if(state.task!=="caption"&&state.regions.length>=5)throw new Error("You can select up to 5 regions.");
  const image=await readImage(src);if(image.width!==canvas.width||image.height!==canvas.height)throw new Error("The mask dimensions do not match the image. Please select again.");
  const c=freshMask(),cctx=c.getContext("2d");cctx.drawImage(image,0,0);const pixels=cctx.getImageData(0,0,c.width,c.height);
  let x1=c.width,y1=c.height,x2=-1,y2=-1;
  for(let y=0;y<c.height;y++)for(let x=0;x<c.width;x++){
    const i=(y*c.width+x)*4,on=pixels.data[i]>127&&pixels.data[i+3]>0;
    if(on){x1=Math.min(x1,x);y1=Math.min(y1,y);x2=Math.max(x2,x);y2=Math.max(y2,y);}
    pixels.data[i]=pixels.data[i+1]=pixels.data[i+2]=on?255:0;pixels.data[i+3]=255;
  }
  if(x2-x1<1||y2-y1<1)throw new Error("No valid region found. Click another point.");
  cctx.putImageData(pixels,0,0);addRegion({box:[x1,y1,x2+1,y2+1],mask:c.toDataURL("image/png"),maskImage:c,overlay:maskOverlay(c,COLORS[state.task==="caption"?0:state.regions.length])});
}
canvas.addEventListener("pointerdown",async event=>{
  if(!state.image||state.busy||event.button!==0)return;
  if(state.task!=="caption"&&state.regions.length>=5){showError("You can select up to 5 regions. Remove one before adding another.");return;}
  event.preventDefault();const p=point(event);
  if(state.tool==="point"){
    if(!state.config?.segmentation)return;
    if(preparedMasks.ready)selectPreparedMask(p);
    return;
  }
  canvas.setPointerCapture(event.pointerId);state.start=p;state.end=p;draw();
});
canvas.addEventListener("pointermove",event=>{
  if(state.busy)return;
  if(state.tool==="point"){hoverPreparedMask(point(event));return;}
  if(!state.start)return;state.end=point(event);draw();
});
canvas.addEventListener("pointerleave",()=>hoverPreparedMask(null));
canvas.addEventListener("pointerup",event=>{
  if(!state.start)return;
  const box=orderedBox(state.start,point(event));state.start=null;state.end=null;
  if(canvas.hasPointerCapture(event.pointerId))canvas.releasePointerCapture(event.pointerId);
  if(box[2]-box[0]>=2&&box[3]-box[1]>=2){addRegion({box});}
  else{showError("Drag to select a region. A single click does not create a box.");draw();}
});
canvas.addEventListener("pointercancel",()=>{state.start=null;state.end=null;draw();});
$("upload-button").onclick=()=>$("upload").click();
$("upload").onchange=e=>{loadFile(e.target.files[0]);e.target.value="";};
$("empty-state").onclick=()=>{if(!state.busy)$("upload").click();};
$("drop-zone").ondragover=e=>{e.preventDefault();if(!state.busy)$("drop-zone").classList.add("dragover");};
$("drop-zone").ondragleave=()=>$("drop-zone").classList.remove("dragover");
$("drop-zone").ondrop=e=>{e.preventDefault();$("drop-zone").classList.remove("dragover");loadFile(e.dataTransfer.files[0]);};
for(const tool of ["box","point"])$(tool+"-tool").onclick=async()=>{
  state.tool=tool;hoverPreparedMask(null);draw();refresh();
  if(tool==="point"&&state.image&&!preparedMasks.ready){
    setBusy(true,"Preparing regions…");
    try{await prepareImageMasks();showError("");}catch(e){showError(e.message);state.tool="box";}
    finally{setBusy(false);draw();}
  }
};
$("clear").onclick=()=>{state.regions=[];changedRegions();};
$("undo").onclick=()=>{state.regions.pop();changedRegions();};
$("question").oninput=()=>{customQuestion=$("question").value;renderQuestionHighlight();clearAnswer();refresh();};
$("question").onscroll=syncQuestionScroll;
document.addEventListener("keydown",e=>{if((e.ctrlKey||e.metaKey)&&e.key==="Enter"&&!$("generate").disabled){e.preventDefault();$("generate").click();}});
$("generate").onclick=async()=>{
  if($("generate").disabled)return;
  clearAnswer();showError("");setBusy(true,"Generating…","output");
  try{
    const question=$("question").value.replace(/<prompt(\d+)>/gi,(_,index)=>`<Prompt${Number(index)}>`);
    const payload={image:state.imageData,
      regions:state.task==="whole"?[]:state.regions.map(r=>r.mask?{mask:r.mask}:{box:r.box}),
      task:state.task,question};
    const result=await requestJSON("/api/generate",payload);
    renderAnswer(result.answer);$("copy").disabled=false;
    if(window.innerWidth<901)$("answer").scrollIntoView({behavior:"smooth",block:"center"});
  }catch(e){showError(e.message);}finally{setBusy(false);}
};
$("copy").onclick=async()=>{
  try{
    if(navigator.clipboard&&window.isSecureContext)await navigator.clipboard.writeText($("answer").textContent);
    else{const t=document.createElement("textarea");t.value=$("answer").textContent;document.body.append(t);t.select();const ok=document.execCommand("copy");t.remove();if(!ok)throw new Error();}
    $("copy").textContent="Copied";setTimeout(()=>{$("copy").textContent="Copy";},1500);
  }catch(e){showError("Copy failed. Select the answer text and copy it manually.");}
};
new ResizeObserver(()=>draw()).observe($("drop-zone"));
new ResizeObserver(syncQuestionScroll).observe($("question"));
(async()=>{
  try{
    state.config=await requestJSON("/api/config");$("preview-banner").hidden=!state.config.ui_only;
    for(const url of state.config.examples){
      const filename=new URL(url,window.location.href).pathname.split("/").pop(),example=state.config.catalog.examples[filename];
      const b=document.createElement("button"),img=new Image();
      img.src=url;img.alt=example?.label||"Load example image";b.dataset.example=example?.label||"";b.setAttribute("aria-label",`Load ${example?.label||"example image"}`);
      b.append(img);b.onclick=()=>loadImage(url,example);$("examples").append(b);
    }
    $("examples-section").hidden=!state.config.examples.length;syncPrompt();refresh();
  }catch(e){showError(`Unable to connect: ${e.message}. Check the server and reload this page.`);}
})();

