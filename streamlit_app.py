import base64
import ctypes
import gc
import hashlib
import json
import threading
from io import BytesIO

import streamlit as st

try:
    from ultralytics import YOLO
except ImportError as e:
    st.error(f"Uh oh! Failed to import YOLO: {e}. Check requirements.txt and packages.txt.")
    st.stop()
import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

try:  # optional HEIC support
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception as e:
    st.warning(f"Uh oh! HEIC support is unavailable: {e}")

# --- mirrors the Roboflow workflow ---
TILE_RATIO = 0.55      # each tile is 55% of the width and height
DEFAULT_CONF = 0.01
DEFAULT_OVERLAP = 0.30 # NMS IoU used when stitching tiles
DEFAULT_MAX_DET = 500 # per tile
PURPLE = (251, 81, 163)  # #A351FB in OpenCV's BGR order

try:
    icon = Image.open("new-nish-logo-scaled.png")  # lab logo
except FileNotFoundError:
    icon = "🧫"
st.set_page_config(page_title="TERRYv3", page_icon=icon, layout="centered")


@st.cache_resource(show_spinner="TERRY is waking up! (give him a second)...")
def load_model():
    path = hf_hub_download(repo_id="diyavakil/TERRYv3", filename="weights.pt")
    return YOLO(path), threading.Lock()  # lock: all users share one model


def decode_image(data):
    """Decode bytes to a BGR image. Tries OpenCV, then PIL."""
    if not data:
        raise ValueError("Uploaded file is empty.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is not None:
        return img
    pil = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def free_memory():
    gc.collect()
    try:  # hand freed memory back to the operating system (Linux only)
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def predict_tiles(img, conf, max_det):
    """Run the model on 4 equal tiles (same layout as Roboflow's image_slicer v2)."""
    model, lock = load_model()
    h, w = img.shape[:2]
    tw, th = round(w * TILE_RATIO), round(h * TILE_RATIO)
    tiles = []
    for y0 in (0, h - th):
        for x0 in (0, w - tw):
            with lock:
                r = model.predict(img[y0:y0 + th, x0:x0 + tw], conf=conf,
                                  max_det=max_det, verbose=False)[0]
            boxes = r.boxes.xyxy.cpu().numpy()
            scores = r.boxes.conf.cpu().numpy()
            polys = r.masks.xy if r.masks is not None else [None] * len(boxes)
            dets = []
            for (x1, y1, x2, y2), s, p in zip(boxes, scores, polys):
                if p is None or len(p) < 3:
                    p = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
                dets.append({
                    "box": [float(x1 + x0), float(y1 + y0), float(x2 + x0), float(y2 + y0)],
                    "poly": (p + [x0, y0]).astype(np.int32),
                    "conf": float(s),
                })
            tiles.append({"rect": (x0, y0, tw, th), "dets": dets})
            with lock:  # the predictor otherwise keeps the last image and output
                if model.predictor is not None:
                    model.predictor.results = model.predictor.batch = None
            del r
    return tiles


def stitch(dets, iou_thr):
    """Non-maximum suppression on mask overlap, to remove duplicates between tiles."""
    def rasterize(d):
        x, y, bw, bh = cv2.boundingRect(d["poly"])
        m = np.zeros((bh, bw), np.uint8)
        cv2.fillPoly(m, [d["poly"] - [x, y]], 1)
        return x, y, bw, bh, m.astype(bool)

    kept, masks = [], []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        x, y, bw, bh, m = rasterize(d)
        for X, Y, W, H, M in masks:
            l, t, r, b = max(x, X), max(y, Y), min(x + bw, X + W), min(y + bh, Y + H)
            if r <= l or b <= t:
                continue
            inter = np.logical_and(m[t - y:b - y, l - x:r - x], M[t - Y:b - Y, l - X:r - X]).sum()
            if inter / max(m.sum() + M.sum() - inter, 1) > iou_thr:
                break
        else:
            kept.append(d)
            masks.append((x, y, bw, bh, m))
    return kept


def editor_html(img, raw, dets, style, show_conf, opacity, run_id, filename):
    """Interactive canvas: draws detections and handles manual corrections."""
    head = raw[:8]
    if head.startswith(b"\xff\xd8"):      # JPEG: pass through untouched
        mime, blob = "image/jpeg", raw
    elif head.startswith(b"\x89PNG"):      # PNG: pass through untouched
        mime, blob = "image/png", raw
    else:                                   # HEIC etc.: convert losslessly
        mime, blob = "image/png", cv2.imencode(".png", img)[1].tobytes()
    data = {
        "img": f"data:{mime};base64," + base64.b64encode(blob).decode(),
        "dets": [{"b": d["box"],
                  "p": d["poly"].tolist(),
                  "c": round(d["conf"], 2)} for d in dets],
        "style": style, "conf": show_conf, "alpha": opacity, "key": "terry-" + run_id,
        "name": filename.rsplit(".", 1)[0] + "_counted.png",
    }
    return TEMPLATE.replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))


TEMPLATE = """
<style>
body{margin:0;font-family:system-ui,sans-serif;color:#17323a}
.row{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px}
.stat{flex:1;min-width:110px;background:#f1f6f6;border-radius:10px;padding:8px 12px;font-size:13px}
.stat b{display:block;font-size:26px}
button{border:1px solid #b9cccf;background:#fff;color:#17323a;border-radius:8px;padding:8px 14px;cursor:pointer;font:inherit;font-size:14px}
#add.on{background:#15803d;border-color:#15803d;color:#fff}
#sub.on{background:#c62828;border-color:#c62828;color:#fff}
#save{background:#0f6b73;border-color:#0f6b73;color:#fff;margin-left:auto}
canvas{width:100%;height:auto;border-radius:10px;cursor:crosshair;display:block}
#view{overflow:auto;max-height:800px;border-radius:10px}
#msg{min-height:18px;font-size:13px;margin:6px 0}
</style>
<div class="row">
 <div class="stat">Auto count<b id="auto"></b></div>
 <div class="stat">Manual additions<b id="plus" style="color:#15803d"></b></div>
 <div class="stat">Manual subtractions<b id="minus" style="color:#c62828"></b></div>
 <div class="stat">Adjusted count<b id="total"></b></div>
</div>
<div class="row">
 <button id="add" class="on">➕ Add colonies</button><button id="sub">➖ Remove detections</button>
 <button id="undo">Undo</button><button id="clear">Clear edits</button>
 <button id="out" title="Zoom out">🔍−</button><button id="in" title="Zoom in">🔍+</button>
 <button id="save">Download image</button>
</div>
<div id="view"><canvas id="c"></canvas></div><div id="msg"></div>
<script>
const D=__DATA__, $=id=>document.getElementById(id), c=$('c'), x=c.getContext('2d'), img=new Image();
let edits=[], mode='add';
try{edits=JSON.parse(sessionStorage.getItem(D.key))||[]}catch(e){}
const counts=()=>{const a=edits.filter(e=>e.t=='add').length, s=edits.length-a;
  return [D.dets.length,a,s,D.dets.length+a-s]};
function draw(){
  x.drawImage(img,0,0);
  const u=Math.max(1,c.width/900), gone=new Set(edits.filter(e=>e.t=='sub').map(e=>e.i));
  D.dets.forEach((d,i)=>{
    const [a,b,r,t]=d.b, col=gone.has(i)?'#ff1f1f':'#A351FB';
    x.strokeStyle=col; x.lineWidth=(gone.has(i)?2:0.8)*u; x.beginPath();
    if(D.style=='Polygon'){d.p.forEach((p,j)=>j?x.lineTo(...p):x.moveTo(...p)); x.closePath();
      x.globalAlpha=D.alpha; x.fillStyle=col; x.fill(); x.globalAlpha=1;}
    else x.rect(a,b,r-a,t-b);
    if(gone.has(i)){x.moveTo(a,b);x.lineTo(r,t);x.moveTo(r,b);x.lineTo(a,t);}
    x.stroke();
    if(D.conf){x.fillStyle=col; x.font=11*u+'px sans-serif'; x.fillText(d.c.toFixed(2),a,b-2*u);}
  });
  edits.filter(e=>e.t=='add').forEach(e=>{x.beginPath();x.arc(e.x,e.y,4.5*u,0,7);
    x.fillStyle='#19d44b';x.fill();x.lineWidth=u;x.strokeStyle='#06401a';x.stroke();});
  ['auto','plus','minus','total'].forEach((id,i)=>$(id).textContent=counts()[i]);
}
function commit(){try{sessionStorage.setItem(D.key,JSON.stringify(edits))}catch(e){} $('msg').textContent=''; draw();}
img.onload=()=>{c.width=img.width;c.height=img.height;draw()}; img.src=D.img;
c.onclick=ev=>{
  const r=c.getBoundingClientRect(), px=(ev.clientX-r.left)*c.width/r.width, py=(ev.clientY-r.top)*c.height/r.height;
  if(mode=='add') edits.push({t:'add',x:px,y:py});
  else{
    const gone=new Set(edits.map(e=>e.i)); let best=-1, area=Infinity;
    D.dets.forEach((d,i)=>{const [a,b,q,t]=d.b, s=(q-a)*(t-b);
      if(!gone.has(i)&&px>=a&&px<=q&&py>=b&&py<=t&&s<area){best=i;area=s;}});
    if(best<0){$('msg').textContent='Click inside a purple detection to remove it.';return;}
    edits.push({t:'sub',i:best});
  }
  commit();
};
for(const m of ['add','sub']) $(m).onclick=()=>{mode=m;$('add').classList.toggle('on',m=='add');$('sub').classList.toggle('on',m=='sub')};
let zoom=1;
for(const [id,k] of [['in',1.5],['out',1/1.5]]) $(id).onclick=()=>{zoom=Math.min(6,Math.max(1,zoom*k));c.style.width=zoom*100+'%'};
$('undo').onclick=()=>{edits.pop();commit()};
$('clear').onclick=()=>{edits=[];commit()};
$('save').onclick=()=>{
  const [n,a,s,t]=counts(), out=document.createElement('canvas'), o=out.getContext('2d');
  const lines=['Auto count: '+n,'Manual additions: +'+a,'Manual subtractions: -'+s,'Adjusted count: '+t];
  const f=Math.max(14,Math.round(c.width/45)), foot=Math.round(f*6.6);
  out.width=Math.max(c.width,f*18); out.height=c.height+foot;
  o.fillStyle='#fff';o.fillRect(0,0,out.width,out.height);o.drawImage(c,0,0);
  o.fillStyle='#111';
  lines.forEach((l,i)=>{o.font=(i==3?'bold ':'')+f+'px sans-serif';o.fillText(l,f,c.height+f*1.5*(i+1))});
  const link=document.createElement('a');link.download=D.name;out.toBlob(b=>{link.href=URL.createObjectURL(b);link.click()},'image/png');
};
</script>
"""

# ---------------- page ----------------
st.title("🧫 TERRYv3")
st.caption("Automated bacterial colony counting with human-in-the-loop corrections.")
st.markdown("It is **highly recommended** to read the [usage instructions and imaging recommendations](https://github.com/diyavakil/TERRYv3/blob/main/README.md) first to ensure best results. "
            "Still having issues, or want to submit ideas? [Submit a support ticket](https://github.com/diyavakil/TERRYv3/issues/new) (requires a GitHub account) or [send me an email](mailto:dvakil@ucmerced.edu). "
            "Looking for TERRYv1? It's still available [here](https://colonycounterv1.streamlit.app/)!")

uploaded = st.file_uploader("Upload a plate image",
    type=["png", "heic", "jpeg", "jpg", "bmp", "webp", "tiff", "tif", "dng", "avif", "jp2", "mpo", "pfm"])
if uploaded is None:
    st.stop()

try:
    data = uploaded.getvalue()
    img = decode_image(data)
    file_id = hashlib.md5(data).hexdigest()

    left, right = st.columns([1, 1])
    with right.popover("⚙️ Advanced settings", width="stretch",
                       help="Unless you're a nerd that knows what you're doing, don't mess with these default settings."):
        conf = st.slider("Confidence threshold", 0.000, 1.000, DEFAULT_CONF, 0.010,
            help="Raise it if there are many false positives. Lower it if colonies are being missed.")
        iou = st.slider("Overlap threshold", 0.05, 0.95, DEFAULT_OVERLAP, 0.05,
            help="Detections overlapping more than this are merged into one. Lower = stricter duplicate removal.")
        max_det = st.slider("Max detections per tile", 300, 3000, DEFAULT_MAX_DET, 100,
            help="The model was trained with a lower limit, so check very dense plates by eye.")
        style = st.radio("Annotation style", ["Bounding box", "Polygon"], horizontal=True)
        opacity = st.slider("Polygon fill opacity", 0.0, 1.0, 0.2, 0.05) if style == "Polygon" else 0.0
        show_conf = st.toggle("Show confidence values", help="Off makes manual corrections easier.")
        show_tiles = st.toggle("Show per-tile results")
    run = left.button("Count colonies", type="primary", width="stretch")

    settings = (file_id, conf, iou, max_det)
    if run:
        st.session_state.pop("result", None)  # drop the old result first
        free_memory()
        with st.spinner("TERRY is hard at work..."):
            tiles = predict_tiles(img, conf, max_det)
            dets = stitch([d for t in tiles for d in t["dets"]], iou)
        st.session_state.result = {"settings": settings, "tiles": tiles, "dets": dets}
        free_memory()

    result = st.session_state.get("result")
    if not result or result["settings"][0] != file_id:
        s = min(1.0, 1600 / max(img.shape[:2]))  # preview only; detection uses full size
        st.image(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), channels="BGR", width="stretch")
        st.stop()
    if result["settings"] != settings:
        st.info("Looks like you've changed settings! Click **Count colonies** to apply them.")
    if any(len(t["dets"]) >= result["settings"][3] for t in result["tiles"]):
        st.warning("A tile hit the detection limit, so colonies may be missing. Raise the limit and count again.")

    run_id = hashlib.md5(repr(result["settings"]).encode()).hexdigest()
    st.iframe(editor_html(img, data, result["dets"], style, show_conf, opacity, run_id, uploaded.name),
              height="content")

    if show_tiles:
        st.subheader("Per-tile results")
        st.caption("Tiles overlap, so these counts add up to more than the stitched total. Manual edits aren't included.")
        cols = st.columns(2)
        for i, tile in enumerate(result["tiles"]):
            x0, y0, tw, th = tile["rect"]
            view = img.copy()
            line = max(1, round(tw / 500))
            for d in tile["dets"]:
                if style == "Polygon":
                    cv2.polylines(view, [d["poly"]], True, PURPLE, line)
                else:
                    x1, y1, x2, y2 = map(int, d["box"])
                    cv2.rectangle(view, (x1, y1), (x2, y2), PURPLE, line)
                if show_conf:
                    cv2.putText(view, f"{d['conf']:.2f}", (int(d["box"][0]), int(d["box"][1]) - 3),
                                cv2.FONT_HERSHEY_SIMPLEX, tw / 1600, PURPLE, line)
            name = ["Top left", "Top right", "Bottom left", "Bottom right"][i]
            cols[i % 2].image(view[y0:y0 + th, x0:x0 + tw], channels="BGR", output_format="PNG", width="stretch",
                              caption=f"{name}: {len(tile['dets'])} detections")
except Exception as e:
    st.error(f"Uh oh! Error processing image: {e}")
