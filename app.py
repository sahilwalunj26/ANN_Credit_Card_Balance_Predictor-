"""
ANN Regression - Flask app
Model : ANNreg.pkl  (Keras Sequential: 10 inputs -> 8 -> 10 -> 1, regression)
Run   : python app.py          (local)
Deploy: gunicorn app:app       (Render)
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import joblib
from flask import Flask, jsonify, request, Response

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "ANNreg.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")                # optional: input scaler
TARGET_SCALER_PATH = os.path.join(BASE_DIR, "target_scaler.pkl")  # optional: output scaler

# ---------------------------------------------------------------------------
# EDIT THIS: the model expects exactly 10 inputs, in the same order as training.
# Rename name/label and set sensible min/max/default for each column.
# ---------------------------------------------------------------------------
FEATURES = [
    {"name": "Income",    "label": "Income (in $1000s)", "min": 10,  "max": 200,   "default": 45,   "step": 0.5},
    {"name": "Limit",     "label": "Credit limit ($)",   "min": 800, "max": 14000, "default": 4700, "step": 50},
    {"name": "Rating",    "label": "Credit rating",      "min": 90,  "max": 1000,  "default": 350,  "step": 1},
    {"name": "Cards",     "label": "Number of cards",    "min": 1,   "max": 9,     "default": 3,    "step": 1},
    {"name": "Age",       "label": "Age",                "min": 18,  "max": 100,   "default": 55,   "step": 1},
    {"name": "Education", "label": "Years of education", "min": 5,   "max": 20,    "default": 13,   "step": 1},
    # Categorical columns: the numeric "value" must match your training encoding (LabelEncoder = alphabetical order)
    {"name": "Gender", "label": "Gender", "type": "select", "default": 0,
     "options": [{"label": "Male", "value": 0}, {"label": "Female", "value": 1}]},
    {"name": "Student", "label": "Student", "type": "select", "default": 0,
     "options": [{"label": "No", "value": 0}, {"label": "Yes", "value": 1}]},
    {"name": "Married", "label": "Married", "type": "select", "default": 1,
     "options": [{"label": "No", "value": 0}, {"label": "Yes", "value": 1}]},
    {"name": "Ethnicity", "label": "Ethnicity", "type": "select", "default": 2,
     "options": [{"label": "African American", "value": 0}, {"label": "Asian", "value": 1},
                 {"label": "Caucasian", "value": 2}]},
]
TARGET_LABEL = "Predicted credit card balance"
TARGET_UNIT = "$"

app = Flask(__name__)

_model = None
_scaler = None
_target_scaler = None


def load_artifacts():
    global _model, _scaler, _target_scaler
    if _model is None:
        _model = joblib.load(MODEL_PATH)
        if os.path.exists(SCALER_PATH):
            _scaler = joblib.load(SCALER_PATH)
        if os.path.exists(TARGET_SCALER_PATH):
            _target_scaler = joblib.load(TARGET_SCALER_PATH)
    return _model


@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.get("/config")
def config():
    return jsonify({"features": FEATURES, "target": TARGET_LABEL, "unit": TARGET_UNIT})


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/predict")
def predict():
    try:
        data = request.get_json(force=True) or {}
        values = []
        for f in FEATURES:
            if f["name"] not in data or data[f["name"]] in ("", None):
                return jsonify({"error": f"Missing value for {f['label']}"}), 400
            values.append(float(data[f["name"]]))

        X = np.array([values], dtype="float32")
        if _scaler is None:
            load_artifacts()
        if _scaler is not None:
            X = _scaler.transform(X)

        model = load_artifacts()
        y = np.asarray(model.predict(X, verbose=0)).reshape(-1, 1)
        if _target_scaler is not None:
            y = _target_scaler.inverse_transform(y)
        return jsonify({"prediction": float(y[0][0])})
    except ValueError:
        return jsonify({"error": "All inputs must be numbers."}), 400
    except Exception as e:  # noqa
        return jsonify({"error": f"Prediction failed: {e}"}), 500


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Credit Balance Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500;700;800&family=IBM+Plex+Sans:wght@400;500&display=swap" rel="stylesheet">
<style>
:root{
  --paper:#E8EEE9; --panel:#F6F9F6; --ink:#10281F; --muted:#5B7066;
  --pine:#16443A; --saffron:#F0A73A; --line:#C7D3CB; --err:#B3392B;
}
*{box-sizing:border-box}
html,body{margin:0}
body{background:var(--paper);color:var(--ink);font-family:'IBM Plex Sans',system-ui,sans-serif;
  line-height:1.5;min-height:100vh}
.wrap{max-width:1120px;margin:0 auto;padding:40px 20px 64px}
h1{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:clamp(2rem,5vw,3.4rem);
  line-height:1.02;letter-spacing:-.02em;margin:0 0 10px;max-width:14ch}
.sub{color:var(--muted);max-width:56ch;margin:0 0 32px}
.grid{display:grid;grid-template-columns:1.1fr .9fr;gap:24px;align-items:start}
@media(max-width:860px){.grid{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:24px}
.panel h2{font-family:'Bricolage Grotesque',sans-serif;font-size:1.1rem;margin:0 0 16px;font-weight:700}
.fields{display:grid;grid-template-columns:1fr 1fr;gap:16px 18px}
@media(max-width:520px){.fields{grid-template-columns:1fr}}
.field label{display:flex;justify-content:space-between;font-size:.85rem;color:var(--muted);margin-bottom:6px}
.field output{color:var(--ink);font-weight:500}
.field select,.field input[type=number]{width:100%;padding:10px 12px;border:1px solid var(--line);border-radius:10px;
  background:#fff;font:inherit;color:var(--ink)}
.field input[type=range]{width:100%;accent-color:var(--pine);margin:8px 0 0}
input:focus-visible,button:focus-visible{outline:3px solid var(--saffron);outline-offset:2px}
.actions{display:flex;gap:12px;margin-top:22px;flex-wrap:wrap}
button{font:inherit;font-weight:500;border-radius:12px;padding:12px 22px;cursor:pointer;border:1px solid var(--pine)}
.go{background:var(--pine);color:#fff}
.go:hover{background:#0f332b}
.go:disabled{opacity:.6;cursor:wait}
.ghost{background:transparent;color:var(--pine)}
.ghost:hover{background:#dfe8e2}
.viz{padding:16px 16px 8px}
svg{width:100%;height:auto;display:block}
.link{stroke:var(--line);stroke-width:1}
.node{fill:#fff;stroke:var(--pine);stroke-width:1.5}
.node.out{fill:var(--saffron);stroke:var(--ink)}
.lit .link{stroke:var(--pine);stroke-opacity:.55;transition:stroke .4s}
.pulse{animation:pulse .9s ease both}
@keyframes pulse{0%{r:6}50%{r:10}100%{r:6}}
.result{margin-top:16px;border-top:1px dashed var(--line);padding:18px 4px 6px}
.result small{color:var(--muted);display:block}
.big{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:clamp(2.2rem,6vw,3.2rem);
  letter-spacing:-.02em}
.big.idle{color:#9fb0a6}
.err{color:var(--err);font-weight:500;min-height:1.4em;margin-top:8px}
.caption{font-size:.8rem;color:var(--muted);padding:0 8px 10px}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
</head>
<body>
<div class="wrap">
  <h1>Credit Balance Predictor</h1>
  <p class="sub">Enter the applicant's details and the neural network predicts their average credit card balance.</p>
  <div class="grid">
    <section class="panel">
      <h2>Inputs</h2>
      <div class="fields" id="fields"></div>
      <div class="actions">
        <button class="go" id="go">Predict</button>
        <button class="ghost" id="reset" type="button">Reset values</button>
      </div>
      <div class="err" id="err" role="alert"></div>
    </section>
    <section class="panel viz">
      <h2 style="padding:8px 8px 0">Network</h2>
      <svg id="net" viewBox="0 0 440 300" role="img" aria-label="Network with 10 inputs, hidden layers of 8 and 10 neurons, and one output"></svg>
      <p class="caption">10 inputs, hidden layers of 8 and 10 neurons (ReLU), 1 output.</p>
      <div class="result">
        <small id="tlabel">Predicted value</small>
        <div class="big idle" id="out">--</div>
      </div>
    </section>
  </div>
</div>
<script>
const $=s=>document.querySelector(s);
let CFG=null;

function buildNet(){
  const svg=$('#net'), L=[10,8,10,1], xs=[50,160,270,390];
  let links='', nodes='';
  const ys=n=>Array.from({length:n},(_,i)=>150+(i-(n-1)/2)*(n>1?26:0));
  for(let l=0;l<L.length-1;l++){
    for(const y1 of ys(L[l])) for(const y2 of ys(L[l+1]))
      links+=`<line class="link" x1="${xs[l]}" y1="${y1}" x2="${xs[l+1]}" y2="${y2}"/>`;
  }
  L.forEach((n,l)=>ys(n).forEach((y,i)=>{
    nodes+=`<circle class="node ${l===3?'out':''}" r="${l===3?9:6}" cx="${xs[l]}" cy="${y}" style="animation-delay:${l*.18}s"/>`;
  }));
  svg.innerHTML=`<g id="g">${links}${nodes}</g>`;
}
function fire(){
  const g=$('#g'); g.classList.add('lit');
  g.querySelectorAll('.node').forEach(n=>{n.classList.remove('pulse');void n.getBBox();n.classList.add('pulse')});
}

function buildFields(){
  $('#fields').innerHTML=CFG.features.map(f=>{
    if(f.type==='select') return `
    <div class="field">
      <label for="${f.name}">${f.label}</label>
      <select id="${f.name}">${f.options.map(o=>`<option value="${o.value}" ${o.value===f.default?'selected':''}>${o.label}</option>`).join('')}</select>
    </div>`;
    return `
    <div class="field">
      <label for="${f.name}">${f.label}<output id="o_${f.name}">${f.default}</output></label>
      <input type="number" id="${f.name}" value="${f.default}" min="${f.min}" max="${f.max}" step="${f.step}">
      <input type="range" id="r_${f.name}" value="${f.default}" min="${f.min}" max="${f.max}" step="${f.step}" aria-label="${f.label} slider">
    </div>`;}).join('');
  CFG.features.filter(f=>f.type!=='select').forEach(f=>{
    const n=$('#'+f.name), r=$('#r_'+f.name), o=$('#o_'+f.name);
    n.addEventListener('input',()=>{r.value=n.value;o.textContent=n.value});
    r.addEventListener('input',()=>{n.value=r.value;o.textContent=r.value});
  });
}

async function predict(){
  const btn=$('#go'); $('#err').textContent='';
  const body={}; CFG.features.forEach(f=>body[f.name]=$('#'+f.name).value);
  btn.disabled=true; btn.textContent='Predicting...';
  try{
    const res=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const data=await res.json();
    if(!res.ok) throw new Error(data.error||'Something went wrong');
    const v=data.prediction;
    const out=$('#out'); out.classList.remove('idle');
    out.textContent=(CFG.unit?CFG.unit+' ':'')+v.toLocaleString(undefined,{maximumFractionDigits:4});
    fire();
  }catch(e){ $('#err').textContent=e.message; }
  finally{ btn.disabled=false; btn.textContent='Predict'; }
}

(async()=>{
  CFG=await (await fetch('/config')).json();
  $('#tlabel').textContent=CFG.target;
  buildNet(); buildFields();
  $('#go').addEventListener('click',predict);
  $('#reset').addEventListener('click',()=>{
    CFG.features.forEach(f=>{$('#'+f.name).value=f.default;
      if(f.type!=='select'){$('#r_'+f.name).value=f.default;$('#o_'+f.name).textContent=f.default}});
    $('#out').textContent='--'; $('#out').classList.add('idle'); $('#err').textContent='';
    $('#g').classList.remove('lit');
  });
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
