"""
ANN Regression - Flask app
Model : ANNreg weights embedded below (NumPy only, no TensorFlow needed)
Run   : python app.py          (local)
Deploy: gunicorn app:app       (Render)
"""
import os
import numpy as np
from flask import Flask, jsonify, request, Response

# Weights exported from ANNreg.pkl (10 -> 8 (relu) -> 10 (relu) -> 1 (linear)); layout: [weights, bias, activation]
WEIGHTS = [
    {"act": 'relu',
     "b": [0.23302273452281952, -0.08906913548707962, 0.0, -0.09487652033567429, -0.02429298497736454, 0.15481865406036377, 0.11137889325618744, 0.0],
     "w": [[-0.14114141464233398, -0.2746591866016388, 0.2902648448944092, -0.1050959900021553, 0.10565581172704697, -0.09612428396940231, -0.3657168447971344, -0.19771245121955872], [0.39646005630493164, 0.47313597798347473, -0.32808738946914673, 0.29524531960487366, -0.050727616995573044, 0.07417245954275131, 0.259071409702301, -0.3709883689880371], [0.4828347861766815, -0.5628573894500732, 0.029118120670318604, 0.29634547233581543, 0.5236935615539551, 0.34685036540031433, -0.08759259432554245, -0.064647376537323], [-0.3455905318260193, 0.2897714376449585, -0.49834269285202026, 0.11520040035247803, -0.17149679362773895, 0.414698988199234, -0.1453218311071396, -0.2487226128578186], [0.6490480303764343, -0.022244952619075775, -0.06966477632522583, -0.23660065233707428, -0.25852450728416443, -0.23239418864250183, 0.3636874258518219, -0.1974925994873047], [-0.26570573449134827, -0.06568177789449692, -0.15367472171783447, 0.1562872976064682, 0.21301907300949097, -0.10677631944417953, 0.19511482119560242, -0.20220744609832764], [0.8045790791511536, -0.6521588563919067, -0.20154863595962524, -0.13049881160259247, -0.401561975479126, 0.5518032312393188, 0.1393609195947647, -0.16871321201324463], [-0.8027406930923462, 0.6371904611587524, 0.46297013759613037, 0.2501438558101654, 0.2631405293941498, -0.6923727989196777, 0.26418060064315796, 0.5245600938796997], [-0.20910553634166718, 0.20238696038722992, -0.5601470470428467, 0.3007078170776367, 0.2727585434913635, 0.5328575968742371, 0.13481032848358154, 0.33614230155944824], [0.021744901314377785, 0.19230350852012634, 0.26956862211227417, 0.4445933997631073, 0.3493586480617523, 0.3341863453388214, -0.0167080145329237, -0.5685675740242004]]},
    {"act": 'relu',
     "b": [-0.1134331151843071, -0.10358182340860367, 0.12471278756856918, 0.0, -0.026992743834853172, -0.11166751384735107, 0.0, 0.0, -0.0300834309309721, 0.0],
     "w": [[0.12639042735099792, -0.01827622950077057, 0.6104444265365601, -0.38406962156295776, 0.43135377764701843, 0.19712775945663452, 0.0892687439918518, 0.016758441925048828, -0.07630536705255508, 0.4547443389892578], [0.4658348262310028, 0.3143240213394165, 0.36209970712661743, 0.5762192010879517, 0.017389964312314987, 0.5180059671401978, -0.4277552366256714, -0.14104482531547546, 0.35995569825172424, -0.3895171880722046], [0.1270052194595337, -0.3354718089103699, 0.4365473985671997, 0.40972721576690674, 0.23278456926345825, 0.30773496627807617, -0.03910404443740845, -0.23090121150016785, 0.4198247790336609, -0.488348126411438], [-0.10471796244382858, 0.45951274037361145, -0.17714104056358337, -0.3673078715801239, 0.4388369917869568, 0.2402007132768631, -0.261559396982193, -0.26550060510635376, -0.0949314534664154, -0.23030805587768555], [0.21432150900363922, 0.48282504081726074, 0.36003053188323975, -0.23831701278686523, -0.5431962609291077, 0.5393930077552795, -0.43505680561065674, -0.156065434217453, -0.3534602224826813, 0.05357325077056885], [0.2602194845676422, -0.07830195128917694, 0.35075387358665466, -0.10325658321380615, 0.42706412076950073, -0.34877416491508484, -0.5097643136978149, 0.47042620182037354, -0.2526921331882477, 0.16819220781326294], [-0.06950075179338455, 0.14868520200252533, 0.23215456306934357, -0.054637014865875244, 0.49652615189552307, -0.06870099157094955, -0.33282849192619324, -0.3749536871910095, -0.47057339549064636, -0.3883577585220337], [0.45518481731414795, -0.31181249022483826, 0.008885383605957031, 0.14163631200790405, 0.21009689569473267, -0.06265640258789062, -0.3606487214565277, 0.5075079202651978, -0.5411972999572754, 0.24146878719329834]]},
    {"act": 'linear',
     "b": [-0.11743088811635971],
     "w": [[0.6476352214813232], [0.16351279616355896], [-0.4747923016548157], [0.1518581509590149], [-0.005773638375103474], [0.436890184879303], [-0.15914559364318848], [-0.2560619115829468], [0.2959838807582855], [-0.3950563073158264]]},
]

# OPTIONAL scalers. Leave as None if you did not scale your data in training.
# StandardScaler : {"type": "standard", "mean": [...], "scale": [...]}      (10 values for inputs, 1 for target)
# MinMaxScaler   : {"type": "minmax", "min": [...], "range": [...], "feature_range": [0, 1]}
SCALER = None          # input scaler  (scaler.mean_ / scaler.scale_ from your notebook)
TARGET_SCALER = None   # target scaler (only if you scaled Balance)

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

_layers = None


def load_artifacts():
    global _layers
    if _layers is None:
        _layers = [(np.array(l["w"]), np.array(l["b"]), l["act"]) for l in WEIGHTS]
    return _layers


def forward(x):
    for w, b, act in load_artifacts():
        x = x @ w + b
        if act == "relu":
            x = np.maximum(x, 0)
        elif act == "sigmoid":
            x = 1 / (1 + np.exp(-x))
        elif act == "tanh":
            x = np.tanh(x)
    return x


def scale_in(x, sc):
    if sc is None:
        return x
    if sc["type"] == "standard":
        return (x - np.array(sc["mean"])) / np.array(sc["scale"])
    lo, hi = sc["feature_range"]
    return (x - np.array(sc["min"])) / np.array(sc["range"]) * (hi - lo) + lo


def scale_out(y, sc):
    if sc is None:
        return y
    if sc["type"] == "standard":
        return y * np.array(sc["scale"]) + np.array(sc["mean"])
    lo, hi = sc["feature_range"]
    return (y - lo) / (hi - lo) * np.array(sc["range"]) + np.array(sc["min"])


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

        X = np.array([values], dtype="float64")
        load_artifacts()
        X = scale_in(X, SCALER)
        y = forward(X).reshape(-1, 1)
        y = scale_out(y, TARGET_SCALER)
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
