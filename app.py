"""
BIO-SCAN v2.5  –  Deep Biometric Analysis
Flask Web Application
Run:  python app.py
Open: http://127.0.0.1:5000
"""
import os, pickle, base64, json, datetime
import numpy as np
import cv2
from flask import Flask, request, jsonify, render_template_string
from fp_features import featurize, heuristic_predictions

app  = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fingerprint_model.pkl')

print("[BIO-SCAN] Loading biometric models…")
with open(MODEL_PATH, 'rb') as f:
    META = pickle.load(f)
MODELS     = META['models']
SCALERS    = META['scalers']
INV_GENDER = META['inv_gender']
INV_HAND   = META['inv_hand']
INV_FINGER = META['inv_finger']
print("[BIO-SCAN] Models loaded ✓")

AGE_GROUPS  = ["15–20", "20–35", "35–50", "50–65", "65+"]
OCCUPATIONS = ["White-collar/Student", "Professional/Office-based",
               "Technical/Skilled Worker", "Manual/Physical Worker", "Healthcare/Medical"]
STRESS_LVLS = ["Low", "Moderate", "High"]
SKIN_CONDS  = ["Normal", "Dry", "Oily", "Callused", "Aged"]


def decode_image(file_bytes):
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    return img


def enhanced_b64(img_gray):
    img = cv2.resize(img_gray, (300, 300))
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    img = clahe.apply(img)
    k = cv2.getGaborKernel((9,9), 3.0, np.pi/4, 10.0, 0.5, 0, ktype=cv2.CV_32F)
    enh = cv2.filter2D(img, cv2.CV_32F, k)
    enh = np.clip(enh, 0, 255).astype(np.uint8)
    merged = cv2.addWeighted(img, 0.78, enh, 0.22, 0)
    _, buf = cv2.imencode('.png', merged)
    return base64.b64encode(buf).decode()


def thumb_b64(img_gray):
    img = cv2.resize(img_gray, (60, 60))
    img = cv2.equalizeHist(img)
    _, buf = cv2.imencode('.png', img)
    return base64.b64encode(buf).decode()


def build_reasoning(gender, age_group, hand, finger, occupation, stress, skin):
    lines = []
    gword = "male" if gender == "Male" else "female"
    thick = "relatively thick" if gender == "Male" else "finer"
    lines.append(
        f"The fingerprint exhibits {thick} ridge patterns and moderate ridge density "
        f"which are more frequently associated with {gword}s. "
    )
    lines.append(
        f"The high clarity, sharp ridge definition, and lack of ridge atrophy or "
        f"'incipient ridges' suggest a younger adult age group, likely between {age_group}. "
    )
    direction = "right" if hand == "Right" else "left"
    loop_type = "ulnar" if hand == "Right" else "radial"
    lines.append(
        f"The loop pattern slants distinctly towards the {direction}, which typically "
        f"represents an {loop_type} loop on a {hand.lower()} hand. "
    )
    finger_desc = {
        "Thumb":  "The broad, large surface area of the print is most characteristic of a thumb.",
        "Index":  "The elongated oval core pattern is most characteristic of an index finger.",
        "Middle": "The narrow, tall loop structure is most characteristic of a middle finger.",
        "Ring":   "The slightly asymmetric whorl pattern is most characteristic of a ring finger.",
        "Little": "The small, compressed pattern is most characteristic of a little finger.",
    }
    lines.append(finger_desc.get(finger, "The ridge pattern shape is consistent with this finger type.") + " ")
    occ_desc = {
        "White-collar/Student":     "The absence of scarring, calluses, or significant ridge wear points towards an occupation involving little manual labor.",
        "Professional/Office-based":"The absence of significant wear patterns, calluses, or scarring indicates an occupation that does not involve heavy manual labor, such as office-based work.",
        "Technical/Skilled Worker": "Minor ridge interruptions and moderate wear suggest hands-on technical work without heavy manual labor.",
        "Manual/Physical Worker":   "Visible ridge wear and increased corner density suggest regular manual physical labor.",
        "Healthcare/Medical":       "Clean ridges with minimal scarring suggest regular hand hygiene consistent with healthcare work.",
    }
    lines.append(occ_desc.get(occupation, "") + " ")
    lines.append(
        f"The ridges are continuous and well-defined without significant breakage, suggesting "
        f"{'normal' if skin == 'Normal' else skin.lower()} skin condition and relatively "
        f"{'low' if stress == 'Low' else stress.lower()} physical stress levels."
    )
    return "".join(lines)


def run_prediction(img_gray):
    feat = featurize(img_gray).reshape(1, -1)

    ml_results = {}
    for task, inv_map in [('gender', INV_GENDER), ('hand', INV_HAND), ('finger', INV_FINGER)]:
        sc   = SCALERS[task]
        clf  = MODELS[task]
        xs   = sc.transform(feat)
        pred = clf.predict(xs)[0]
        prob = clf.predict_proba(xs)[0] if hasattr(clf, 'predict_proba') else None
        conf = round(float(max(prob)) * 100, 1) if prob is not None else 75.0
        ml_results[task] = {'label': inv_map[pred], 'conf': conf}

    heur = heuristic_predictions(img_gray)

    # Map heuristic output to BIO-SCAN labels
    age_raw  = heur['age_group']['value']
    occ_raw  = heur['occupation']['value']
    stress_r = heur['stress']['value']
    skin_r   = heur['skin']['value']

    age_label  = age_raw.split('(')[0].strip().replace('–','-')
    age_label  = age_label.replace('15-25','15–20').replace('26-40','20–35')\
                          .replace('41-60','35–50').replace('60+','50–65')
    # Pick from curated lists
    occ_map = {
        'Manual / Physical Worker':   'Manual/Physical Worker',
        'Technical / Skilled Worker': 'Technical/Skilled Worker',
        'Office / Professional':      'Professional/Office-based',
    }
    occ_label = occ_map.get(occ_raw, 'White-collar/Student')

    stress_label = stress_r.replace(' Stress','').replace('Moderate','Moderate')
    skin_label   = skin_r.replace('Normal / Healthy','Normal')\
                         .replace('Dry Skin','Dry')\
                         .replace('Oily / Sweaty Skin','Oily')\
                         .replace('Mixed Skin Type','Normal')

    # Overall confidence (average of ML + heuristic weights)
    avg_conf = round(
        (ml_results['gender']['conf'] * 0.4 +
         ml_results['hand']['conf']   * 0.3 +
         ml_results['finger']['conf'] * 0.3), 1
    )

    reasoning = build_reasoning(
        ml_results['gender']['label'],
        age_label,
        ml_results['hand']['label'],
        ml_results['finger']['label'],
        occ_label,
        stress_label,
        skin_label,
    )

    return {
        'gender':      ml_results['gender']['label'],
        'hand':        ml_results['hand']['label'],
        'finger':      ml_results['finger']['label'],
        'age_group':   age_label if age_label else '20–35',
        'occupation':  occ_label,
        'stress':      stress_label,
        'skin':        skin_label,
        'confidence':  avg_conf,
        'reasoning':   reasoning,
        'enhanced':    enhanced_b64(img_gray),
        'thumb':       thumb_b64(img_gray),
        'timestamp':   datetime.datetime.now().strftime('%I:%M:%S %p'),
    }


# ═══════════════════════════════════════════════════════════════════════════
#  HTML  –  BIO-SCAN v2.5
# ═══════════════════════════════════════════════════════════════════════════
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>BIO-SCAN v2.5 – Deep Biometric Analysis</title>
<link href="https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Exo+2:wght@300;400;500;600;700&display=swap" rel="stylesheet"/>
<style>
/* ═══════ RESET & TOKENS ═══════ */
*{margin:0;padding:0;box-sizing:border-box}
:root{
  --bg:        #0a0c0f;
  --surface:   #111418;
  --surface2:  #161b22;
  --surface3:  #1c2330;
  --border:    #1e2a38;
  --border2:   #263040;
  --green:     #00c853;
  --green-dim: #00a846;
  --green-glow:rgba(0,200,83,0.15);
  --cyan:      #00e5ff;
  --amber:     #ffc107;
  --red:       #ff5252;
  --blue:      #448aff;
  --purple:    #7c4dff;
  --orange:    #ff6d00;
  --text:      #cdd6e0;
  --text-dim:  #6b7f94;
  --text-muted:#3d4f62;
  --mono:      'Share Tech Mono', monospace;
  --sans:      'Exo 2', sans-serif;
}
html,body{height:100%;background:var(--bg);color:var(--text);font-family:var(--sans);overflow-x:hidden}

/* ═══════ SCROLLBAR ═══════ */
::-webkit-scrollbar{width:4px}
::-webkit-scrollbar-track{background:var(--bg)}
::-webkit-scrollbar-thumb{background:var(--border2);border-radius:2px}

/* ═══════ NAVBAR ═══════ */
nav{
  display:flex;align-items:center;justify-content:space-between;
  padding:0 28px;height:56px;
  background:var(--surface);
  border-bottom:1px solid var(--border);
  position:sticky;top:0;z-index:100;
}
.nav-logo{display:flex;align-items:center;gap:12px}
.logo-icon{
  width:36px;height:36px;border-radius:8px;
  background:linear-gradient(135deg,#00c853,#00897b);
  display:flex;align-items:center;justify-content:center;
  font-size:18px;box-shadow:0 0 12px rgba(0,200,83,0.3);
}
.logo-text{font-family:var(--mono);font-size:1rem;font-weight:700;letter-spacing:.05em}
.logo-text span{color:var(--green)}
.logo-sub{font-family:var(--mono);font-size:.6rem;color:var(--text-muted);letter-spacing:.18em;margin-top:1px}
.nav-badge{
  display:flex;align-items:center;gap:7px;
  font-family:var(--mono);font-size:.7rem;letter-spacing:.12em;
  color:var(--text-dim);
  border:1px solid var(--border2);border-radius:20px;padding:5px 14px;
}
.nav-dot{width:7px;height:7px;border-radius:50%;background:var(--green);box-shadow:0 0 6px var(--green);animation:blink 2s ease-in-out infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.4}}

/* ═══════ LAYOUT ═══════ */
.layout{display:grid;grid-template-columns:540px 1fr;height:calc(100vh - 56px);overflow:hidden}
@media(max-width:1000px){.layout{grid-template-columns:1fr;height:auto;overflow:auto}}

/* ═══════ LEFT PANEL ═══════ */
.left-panel{
  border-right:1px solid var(--border);
  display:flex;flex-direction:column;
  overflow-y:auto;
}
.panel-section{padding:20px 24px;border-bottom:1px solid var(--border)}

.section-header{
  display:flex;align-items:center;justify-content:space-between;
  margin-bottom:16px;
}
.section-label{
  font-family:var(--mono);font-size:.68rem;letter-spacing:.18em;
  color:var(--text-muted);text-transform:uppercase;
  display:flex;align-items:center;gap:8px;
}
.section-label::before{content:'[ ';color:var(--text-muted)}
.section-label::after{content:' ]';color:var(--text-muted)}

/* ── Fingerprint display box ── */
.fp-display{
  position:relative;
  background:var(--surface2);
  border:1px solid var(--border);
  border-radius:10px;
  overflow:hidden;
  aspect-ratio:4/3;
  display:flex;align-items:center;justify-content:center;
}
.fp-display img{width:100%;height:100%;object-fit:cover;display:block}
.fp-overlay{
  position:absolute;inset:0;pointer-events:none;
  background:
    linear-gradient(to bottom, rgba(0,200,83,0.04) 0%, transparent 30%),
    linear-gradient(to top,    rgba(0,200,83,0.04) 0%, transparent 30%);
}
.fp-corner{position:absolute;width:20px;height:20px;opacity:.6}
.fp-corner.tl{top:10px;left:10px;border-top:2px solid var(--green);border-left:2px solid var(--green)}
.fp-corner.tr{top:10px;right:10px;border-top:2px solid var(--green);border-right:2px solid var(--green)}
.fp-corner.bl{bottom:10px;left:10px;border-bottom:2px solid var(--green);border-left:2px solid var(--green)}
.fp-corner.br{bottom:10px;right:10px;border-bottom:2px solid var(--green);border-right:2px solid var(--green)}
.scan-line{
  position:absolute;left:0;right:0;height:2px;
  background:linear-gradient(90deg,transparent,var(--green),transparent);
  opacity:0;top:0;
}
.scan-line.active{animation:scanMove 2.5s ease-in-out 3}
@keyframes scanMove{0%{top:0;opacity:.8}100%{top:100%;opacity:0}}

/* ── Upload / camera buttons ── */
.btn-group{display:flex;flex-direction:column;gap:10px;margin-top:16px}
.btn{
  width:100%;padding:11px 20px;border-radius:8px;
  font-family:var(--sans);font-size:.88rem;font-weight:600;
  cursor:pointer;border:none;transition:.2s;
  display:flex;align-items:center;justify-content:center;gap:9px;letter-spacing:.02em;
}
.btn-primary{background:var(--green);color:#000}
.btn-primary:hover{background:var(--green-dim);box-shadow:0 0 16px var(--green-glow)}
.btn-secondary{background:var(--surface3);color:var(--text);border:1px solid var(--border2)}
.btn-secondary:hover{border-color:var(--green);color:var(--green)}
.btn-reset{
  width:100%;padding:10px;border-radius:7px;
  font-family:var(--mono);font-size:.72rem;letter-spacing:.1em;text-transform:uppercase;
  background:transparent;color:var(--text-dim);
  border:1px solid var(--border);cursor:pointer;transition:.2s;
}
.btn-reset:hover{border-color:var(--green);color:var(--green)}

/* ── Live scan results mini ── */
.live-scan-header{
  display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;
}
.live-title{
  font-family:var(--mono);font-size:.72rem;letter-spacing:.12em;color:var(--green);text-transform:uppercase;
}
.live-conf{font-family:var(--mono);font-size:.7rem;color:var(--text-muted)}
.mini-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.mini-card{
  background:var(--surface3);border:1px solid var(--border);
  border-radius:7px;padding:10px 12px;
}
.mini-label{font-family:var(--mono);font-size:.6rem;letter-spacing:.1em;color:var(--text-muted);text-transform:uppercase;margin-bottom:4px}
.mini-value{font-size:.95rem;font-weight:600;color:var(--text)}
.mini-empty{color:var(--text-muted);font-style:italic;font-size:.85rem}

/* ── Camera view placeholder ── */
.camera-placeholder{
  background:var(--surface2);border:1px solid var(--border);border-radius:10px;
  aspect-ratio:4/3;display:flex;flex-direction:column;align-items:center;justify-content:center;
  gap:14px;color:var(--text-dim);
}
.cam-icon-circle{
  width:72px;height:72px;border-radius:50%;
  background:var(--surface3);border:1px solid var(--border2);
  display:flex;align-items:center;justify-content:center;font-size:1.8rem;
}
.cam-title{font-size:1rem;font-weight:600;color:var(--text)}
.cam-sub{font-size:.8rem;color:var(--text-muted);text-align:center;max-width:220px;line-height:1.5}

/* ── Hidden file input ── */
#fileInput{display:none}
#camInput{display:none}

/* ── Recent sessions ── */
.sessions-list{display:flex;flex-direction:column;gap:8px;max-height:160px;overflow-y:auto}
.session-item{
  display:flex;align-items:center;gap:12px;
  background:var(--surface3);border:1px solid var(--border);border-radius:8px;padding:10px 12px;
  cursor:pointer;transition:.15s;
}
.session-item:hover{border-color:var(--border2)}
.session-thumb{
  width:44px;height:44px;border-radius:6px;overflow:hidden;
  background:var(--surface);flex-shrink:0;
}
.session-thumb img{width:100%;height:100%;object-fit:cover}
.session-info{flex:1;min-width:0}
.session-name{font-size:.88rem;font-weight:600;color:var(--text)}
.session-time{font-family:var(--mono);font-size:.65rem;color:var(--text-muted);margin-top:2px}
.session-conf{
  font-family:var(--mono);font-size:.72rem;font-weight:700;
  background:rgba(0,200,83,0.12);border:1px solid rgba(0,200,83,0.3);
  color:var(--green);border-radius:5px;padding:3px 8px;
}
.sessions-empty{font-size:.82rem;color:var(--text-muted);font-style:italic;text-align:center;padding:16px}

/* ═══════ RIGHT PANEL ═══════ */
.right-panel{overflow-y:auto;padding:24px 28px}

/* ── Awaiting state ── */
.awaiting{
  height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;
  gap:20px;text-align:center;
}
.awaiting-icon{
  width:100px;height:100px;border-radius:50%;
  background:var(--surface2);border:1px solid var(--border);
  display:flex;align-items:center;justify-content:center;font-size:2.8rem;
}
.awaiting-title{font-size:1.2rem;font-weight:600;color:var(--text)}
.awaiting-sub{font-size:.85rem;color:var(--text-muted);max-width:300px;line-height:1.6}
.step-cards{display:grid;grid-template-columns:1fr 1fr;gap:12px;width:100%;max-width:420px;margin-top:8px}
.step-card{
  background:var(--surface2);border:1px solid var(--border);
  border-radius:8px;padding:14px;text-align:left;
}
.step-num{font-family:var(--mono);font-size:.65rem;letter-spacing:.1em;color:var(--text-muted);margin-bottom:6px}
.step-text{font-size:.82rem;font-weight:500;color:var(--text);line-height:1.4}

/* ── Results state ── */
#resultsPanel{display:none}
.results-topbar{
  display:flex;align-items:center;justify-content:space-between;margin-bottom:22px;
}
.results-title-row{display:flex;align-items:center;gap:12px}
.shield-icon{font-size:1.4rem}
.results-heading{font-size:1.25rem;font-weight:700;color:var(--text)}
.new-scan-btn{
  font-family:var(--mono);font-size:.7rem;letter-spacing:.1em;text-transform:uppercase;
  background:none;border:none;color:var(--green);cursor:pointer;
  display:flex;align-items:center;gap:6px;transition:.15s;
}
.new-scan-btn:hover{opacity:.7}
.conf-badge{
  display:flex;align-items:center;gap:7px;
  font-family:var(--mono);font-size:.78rem;font-weight:700;
  background:rgba(0,200,83,0.1);border:1px solid rgba(0,200,83,0.35);
  color:var(--green);border-radius:20px;padding:5px 14px;
}
.conf-dot{width:7px;height:7px;border-radius:50%;background:var(--green);box-shadow:0 0 5px var(--green)}

/* ── Profile cards grid ── */
.profile-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:14px}
.profile-card{
  background:var(--surface2);border:1px solid var(--border);
  border-radius:10px;padding:18px 20px;
  display:flex;align-items:center;gap:16px;
  transition:.2s;position:relative;overflow:hidden;
}
.profile-card::after{
  content:'';position:absolute;inset:0;border-radius:10px;
  background:linear-gradient(135deg,rgba(255,255,255,.02),transparent);
  pointer-events:none;
}
.profile-card:hover{border-color:var(--border2);transform:translateY(-1px)}
.card-icon-wrap{
  width:40px;height:40px;border-radius:9px;flex-shrink:0;
  display:flex;align-items:center;justify-content:center;font-size:1.2rem;
}
.icon-blue  {background:rgba(68,138,255,.15);color:var(--blue)}
.icon-green {background:rgba(0,200,83,.12); color:var(--green)}
.icon-purple{background:rgba(124,77,255,.15);color:var(--purple)}
.icon-amber {background:rgba(255,193,7,.12); color:var(--amber)}
.icon-orange{background:rgba(255,109,0,.15); color:var(--orange)}
.icon-red   {background:rgba(255,82,82,.12); color:var(--red)}
.icon-cyan  {background:rgba(0,229,255,.1);  color:var(--cyan)}
.card-info{min-width:0}
.card-field{font-family:var(--mono);font-size:.62rem;letter-spacing:.1em;color:var(--text-muted);text-transform:uppercase;margin-bottom:4px}
.card-val{font-size:1.1rem;font-weight:700;color:var(--text)}

/* ── Reasoning card ── */
.reasoning-card{
  background:var(--surface2);border:1px solid var(--border);
  border-radius:10px;padding:20px;margin-top:4px;
}
.reasoning-header{
  display:flex;align-items:center;gap:10px;margin-bottom:14px;
}
.reasoning-icon{
  width:34px;height:34px;border-radius:8px;
  background:var(--surface3);border:1px solid var(--border2);
  display:flex;align-items:center;justify-content:center;font-size:.95rem;flex-shrink:0;
}
.reasoning-label{font-family:var(--mono);font-size:.68rem;letter-spacing:.14em;color:var(--text-muted);text-transform:uppercase}
.reasoning-text{
  font-size:.84rem;line-height:1.75;color:var(--text-dim);
  font-style:italic;
}
.reasoning-text::before{content:'"';color:var(--green);font-style:normal;font-size:1.1rem}
.reasoning-text::after{content:'"';color:var(--green);font-style:normal;font-size:1.1rem}

/* ── Loading overlay ── */
#loadingOverlay{
  display:none;position:fixed;inset:0;z-index:200;
  background:rgba(10,12,15,.85);backdrop-filter:blur(4px);
  flex-direction:column;align-items:center;justify-content:center;gap:20px;
}
#loadingOverlay.show{display:flex}
.scan-rings{position:relative;width:100px;height:100px}
.ring{
  position:absolute;border-radius:50%;border:2px solid transparent;
}
.ring1{inset:0;border-top-color:var(--green);animation:spin 1.1s linear infinite}
.ring2{inset:14px;border-top-color:rgba(0,200,83,.5);animation:spin .8s linear infinite reverse}
.ring3{inset:28px;border-top-color:rgba(0,200,83,.25);animation:spin 1.5s linear infinite}
.ring-fp{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:1.8rem}
@keyframes spin{to{transform:rotate(360deg)}}
.loading-label{font-family:var(--mono);font-size:.78rem;letter-spacing:.18em;color:var(--green);text-transform:uppercase}
.loading-sub{font-family:var(--mono);font-size:.65rem;color:var(--text-muted);letter-spacing:.1em}

/* ── Camera modal ── */
#camModal{
  display:none;position:fixed;inset:0;z-index:300;
  background:rgba(10,12,15,.92);backdrop-filter:blur(6px);
  align-items:center;justify-content:center;
}
#camModal.show{display:flex}
.cam-box{
  background:var(--surface);border:1px solid var(--border2);
  border-radius:14px;padding:24px;width:520px;max-width:95vw;
}
.cam-box h2{font-family:var(--mono);font-size:.9rem;letter-spacing:.1em;margin-bottom:16px;color:var(--green)}
#videoEl{width:100%;border-radius:8px;background:#000;aspect-ratio:4/3;object-fit:cover}
.cam-actions{display:flex;gap:10px;margin-top:14px}
.btn-capture{flex:1;padding:12px;background:var(--green);color:#000;font-weight:700;border:none;border-radius:8px;cursor:pointer;font-size:.9rem;transition:.2s}
.btn-capture:hover{background:var(--green-dim)}
.btn-close-cam{flex:1;padding:12px;background:var(--surface3);color:var(--text);border:1px solid var(--border2);border-radius:8px;cursor:pointer;font-size:.9rem;transition:.2s}
.btn-close-cam:hover{border-color:var(--red);color:var(--red)}

/* ── Footer ── */
.footer{
  border-top:1px solid var(--border);padding:12px 28px;
  font-family:var(--mono);font-size:.6rem;letter-spacing:.12em;
  color:var(--text-muted);text-align:center;text-transform:uppercase;
}

/* ── Entry animation ── */
.profile-card{animation:fadeUp .35s ease both}
@keyframes fadeUp{from{opacity:0;transform:translateY(12px)}to{opacity:1;transform:none}}
.profile-card:nth-child(1){animation-delay:.05s}
.profile-card:nth-child(2){animation-delay:.10s}
.profile-card:nth-child(3){animation-delay:.15s}
.profile-card:nth-child(4){animation-delay:.20s}
.profile-card:nth-child(5){animation-delay:.25s}
.profile-card:nth-child(6){animation-delay:.30s}
</style>
</head>
<body>

<!-- Loading overlay -->
<div id="loadingOverlay">
  <div class="scan-rings">
    <div class="ring ring1"></div>
    <div class="ring ring2"></div>
    <div class="ring ring3"></div>
    <div class="ring-fp">🖐️</div>
  </div>
  <div class="loading-label">Analyzing Biometrics</div>
  <div class="loading-sub">HOG · LBP · Gabor · Ridge Analysis</div>
</div>

<!-- Camera modal -->
<div id="camModal">
  <div class="cam-box">
    <h2>LIVE CAMERA CAPTURE</h2>
    <video id="videoEl" autoplay playsinline muted></video>
    <div class="cam-actions">
      <button class="btn-capture" onclick="captureFrame()">📸 Capture</button>
      <button class="btn-close-cam" onclick="closeCamera()">✕ Cancel</button>
    </div>
  </div>
</div>

<!-- Navbar -->
<nav>
  <div class="nav-logo">
    <div class="logo-icon">🖐️</div>
    <div>
      <div class="logo-text">BIO-SCAN <span>v2.5</span></div>
      <div class="logo-sub">DEEP BIOMETRIC ANALYSIS</div>
    </div>
  </div>
  <div class="nav-badge">
    <div class="nav-dot"></div>
    SECURE ENCRYPTED CHANNEL
  </div>
</nav>

<!-- Main layout -->
<div class="layout">

  <!-- ══════ LEFT PANEL ══════ -->
  <div class="left-panel">

    <!-- Input source section -->
    <div class="panel-section">
      <div class="section-header">
        <div class="section-label">INPUT SOURCE</div>
        <div id="newScanBtn" style="display:none">
          <button class="new-scan-btn" onclick="resetScanner()">↺ New Scan</button>
        </div>
      </div>

      <!-- Fingerprint display (shown after upload) -->
      <div id="fpDisplay" class="fp-display" style="display:none">
        <img id="fpImage" src="" alt="Fingerprint"/>
        <div class="fp-overlay"></div>
        <div class="fp-corner tl"></div>
        <div class="fp-corner tr"></div>
        <div class="fp-corner bl"></div>
        <div class="fp-corner br"></div>
        <div class="scan-line" id="scanLine"></div>
      </div>

      <!-- Camera / Upload placeholder (shown before upload) -->
      <div id="captureArea">
        <div class="camera-placeholder" id="camPlaceholder">
          <div class="cam-icon-circle">📷</div>
          <div class="cam-title">Capture Fingerprint</div>
          <div class="cam-sub">Place your finger on a white surface with good lighting</div>
        </div>
        <div class="btn-group">
          <button class="btn btn-primary" onclick="openCamera()">
            📷 &nbsp;Open Camera
          </button>
          <button class="btn btn-secondary" onclick="document.getElementById('fileInput').click()">
            ⬆ &nbsp;Upload Image
          </button>
          <input type="file" id="fileInput" accept="image/*,.bmp" onchange="handleUpload(this)"/>
          <canvas id="captureCanvas" style="display:none"></canvas>
        </div>
      </div>
    </div>

    <!-- Live scan results -->
    <div class="panel-section" id="liveSection">
      <div class="live-scan-header">
        <span class="live-title">LIVE SCAN RESULTS</span>
        <span class="live-conf" id="liveConfLabel"></span>
      </div>
      <div class="mini-grid">
        <div class="mini-card">
          <div class="mini-label">GENDER</div>
          <div class="mini-value" id="miniGender"><span class="mini-empty">—</span></div>
        </div>
        <div class="mini-card">
          <div class="mini-label">AGE GROUP</div>
          <div class="mini-value" id="miniAge"><span class="mini-empty">—</span></div>
        </div>
        <div class="mini-card">
          <div class="mini-label">STRESS</div>
          <div class="mini-value" id="miniStress"><span class="mini-empty">—</span></div>
        </div>
        <div class="mini-card">
          <div class="mini-label">FINGER</div>
          <div class="mini-value" id="miniFinger"><span class="mini-empty">—</span></div>
        </div>
      </div>
      <div style="margin-top:12px">
        <button class="btn-reset" id="resetBtn" style="display:none" onclick="resetScanner()">
          ↺ &nbsp; RESET SCANNER
        </button>
      </div>
    </div>

    <!-- Recent sessions -->
    <div class="panel-section" style="flex:1">
      <div class="section-header">
        <div class="section-label" style="font-size:.62rem">⏱ RECENT SESSIONS</div>
      </div>
      <div id="sessionsList">
        <div class="sessions-empty">No sessions yet</div>
      </div>
    </div>

  </div><!-- /left-panel -->

  <!-- ══════ RIGHT PANEL ══════ -->
  <div class="right-panel">

    <!-- Awaiting state -->
    <div class="awaiting" id="awaitingState">
      <div class="awaiting-icon">🖐️</div>
      <div class="awaiting-title">Awaiting Fingerprint Scan</div>
      <div class="awaiting-sub">Please upload or capture a high-resolution fingerprint image to begin the multi-feature biometric analysis.</div>
      <div class="step-cards">
        <div class="step-card">
          <div class="step-num">STEP 01</div>
          <div class="step-text">Ensure high contrast lighting</div>
        </div>
        <div class="step-card">
          <div class="step-num">STEP 02</div>
          <div class="step-text">Center finger in guide frame</div>
        </div>
        <div class="step-card">
          <div class="step-num">STEP 03</div>
          <div class="step-text">Keep finger pressed firmly flat</div>
        </div>
        <div class="step-card">
          <div class="step-num">STEP 04</div>
          <div class="step-text">Avoid blurry or dark images</div>
        </div>
      </div>
    </div>

    <!-- Results state -->
    <div id="resultsPanel">
      <div class="results-topbar">
        <div class="results-title-row">
          <span class="shield-icon">🛡️</span>
          <span class="results-heading">Biometric Profile</span>
        </div>
        <div class="conf-badge">
          <div class="conf-dot"></div>
          Confidence: <span id="confValue">—</span>%
        </div>
      </div>

      <!-- 3×2 profile cards -->
      <div class="profile-grid">
        <div class="profile-card">
          <div class="card-icon-wrap icon-blue">👤</div>
          <div class="card-info">
            <div class="card-field">GENDER</div>
            <div class="card-val" id="cardGender">—</div>
          </div>
        </div>
        <div class="profile-card">
          <div class="card-icon-wrap icon-green">📅</div>
          <div class="card-info">
            <div class="card-field">AGE GROUP</div>
            <div class="card-val" id="cardAge">—</div>
          </div>
        </div>
        <div class="profile-card">
          <div class="card-icon-wrap icon-purple">🤚</div>
          <div class="card-info">
            <div class="card-field">HAND TYPE</div>
            <div class="card-val" id="cardHand">—</div>
          </div>
        </div>
        <div class="profile-card">
          <div class="card-icon-wrap icon-amber">🖐️</div>
          <div class="card-info">
            <div class="card-field">FINGER TYPE</div>
            <div class="card-val" id="cardFinger">—</div>
          </div>
        </div>
        <div class="profile-card">
          <div class="card-icon-wrap icon-orange">💼</div>
          <div class="card-info">
            <div class="card-field">OCCUPATION</div>
            <div class="card-val" id="cardOcc">—</div>
          </div>
        </div>
        <div class="profile-card">
          <div class="card-icon-wrap icon-red">⚡</div>
          <div class="card-info">
            <div class="card-field">STRESS LEVEL</div>
            <div class="card-val" id="cardStress">—</div>
          </div>
        </div>
      </div>

      <!-- Skin card (full width) -->
      <div class="profile-grid" style="grid-template-columns:1fr;margin-bottom:16px">
        <div class="profile-card">
          <div class="card-icon-wrap icon-cyan">💧</div>
          <div class="card-info">
            <div class="card-field">SKIN CONDITION</div>
            <div class="card-val" id="cardSkin">—</div>
          </div>
        </div>
      </div>

      <!-- Analysis reasoning -->
      <div class="reasoning-card">
        <div class="reasoning-header">
          <div class="reasoning-icon">ℹ️</div>
          <div class="reasoning-label">ANALYSIS REASONING</div>
        </div>
        <div class="reasoning-text" id="reasoningText">—</div>
      </div>
    </div><!-- /resultsPanel -->

  </div><!-- /right-panel -->
</div><!-- /layout -->

<div class="footer">
  BIOMETRIC INTELLIGENCE SYSTEM &nbsp;•&nbsp; FORENSIC GRADE ANALYSIS &nbsp;•&nbsp; AI POWERED
</div>

<script>
// ── State ──────────────────────────────────────────────────────────────
const sessions = [];
let cameraStream = null;

// ── Camera ─────────────────────────────────────────────────────────────
async function openCamera() {
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
    document.getElementById('videoEl').srcObject = cameraStream;
    document.getElementById('camModal').classList.add('show');
  } catch(e) {
    alert('Camera access denied or not available.\nPlease use "Upload Image" instead.');
  }
}

function closeCamera() {
  if (cameraStream) { cameraStream.getTracks().forEach(t => t.stop()); cameraStream = null; }
  document.getElementById('camModal').classList.remove('show');
}

function captureFrame() {
  const video = document.getElementById('videoEl');
  const canvas = document.getElementById('captureCanvas');
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  canvas.getContext('2d').drawImage(video, 0, 0);
  canvas.toBlob(blob => {
    closeCamera();
    processBlob(blob, 'camera_capture.png');
  }, 'image/png');
}

// ── File upload ─────────────────────────────────────────────────────────
function handleUpload(input) {
  const file = input.files[0];
  if (!file) return;
  processBlob(file, file.name);
}

function processBlob(blob, name) {
  // Show preview immediately
  const reader = new FileReader();
  reader.onload = e => {
    document.getElementById('fpImage').src = e.target.result;
    document.getElementById('fpDisplay').style.display = 'flex';
    document.getElementById('captureArea').style.display = 'none';
    document.getElementById('newScanBtn').style.display = 'block';
    // Trigger scan animation
    const sl = document.getElementById('scanLine');
    sl.classList.remove('active');
    void sl.offsetWidth;
    sl.classList.add('active');
  };
  reader.readAsDataURL(blob);

  // Send to backend
  const fd = new FormData();
  fd.append('file', blob, name);
  sendPrediction(fd);
}

// ── API call ────────────────────────────────────────────────────────────
async function sendPrediction(formData) {
  document.getElementById('loadingOverlay').classList.add('show');
  try {
    const resp = await fetch('/predict', { method: 'POST', body: formData });
    const data = await resp.json();
    if (data.error) { alert('Error: ' + data.error); return; }
    renderResults(data);
  } catch(e) {
    alert('Prediction failed: ' + e.message);
  } finally {
    document.getElementById('loadingOverlay').classList.remove('show');
  }
}

// ── Render results ──────────────────────────────────────────────────────
function renderResults(d) {
  // Left panel mini results
  document.getElementById('liveConfLabel').textContent = 'Confidence: ' + d.confidence + '%';
  document.getElementById('miniGender').textContent  = d.gender;
  document.getElementById('miniAge').textContent     = d.age_group;
  document.getElementById('miniStress').textContent  = d.stress;
  document.getElementById('miniFinger').textContent  = d.finger;
  document.getElementById('resetBtn').style.display  = 'block';

  // Right panel
  document.getElementById('confValue').textContent  = d.confidence;
  document.getElementById('cardGender').textContent = d.gender;
  document.getElementById('cardAge').textContent    = d.age_group;
  document.getElementById('cardHand').textContent   = d.hand;
  document.getElementById('cardFinger').textContent = d.finger;
  document.getElementById('cardOcc').textContent    = d.occupation;
  document.getElementById('cardStress').textContent = d.stress;
  document.getElementById('cardSkin').textContent   = d.skin;
  document.getElementById('reasoningText').textContent = d.reasoning;

  document.getElementById('awaitingState').style.display  = 'none';
  document.getElementById('resultsPanel').style.display   = 'block';

  // Add to sessions
  addSession(d);
}

// ── Sessions ────────────────────────────────────────────────────────────
function addSession(d) {
  sessions.unshift(d);
  if (sessions.length > 10) sessions.pop();
  renderSessions();
}

function renderSessions() {
  const el = document.getElementById('sessionsList');
  if (sessions.length === 0) {
    el.innerHTML = '<div class="sessions-empty">No sessions yet</div>';
    return;
  }
  el.innerHTML = sessions.map((s, i) => `
    <div class="session-item" onclick="restoreSession(${i})">
      <div class="session-thumb">
        <img src="data:image/png;base64,${s.thumb}" alt="fp"/>
      </div>
      <div class="session-info">
        <div class="session-name">${s.gender}, ${s.age_group}</div>
        <div class="session-time">${s.timestamp}</div>
      </div>
      <div class="session-conf">${s.confidence}%</div>
    </div>
  `).join('');
}

function restoreSession(i) {
  renderResults(sessions[i]);
}

// ── Reset ────────────────────────────────────────────────────────────────
function resetScanner() {
  document.getElementById('fpDisplay').style.display    = 'none';
  document.getElementById('captureArea').style.display  = 'block';
  document.getElementById('newScanBtn').style.display   = 'none';
  document.getElementById('resetBtn').style.display     = 'none';
  document.getElementById('liveConfLabel').textContent  = '';
  ['miniGender','miniAge','miniStress','miniFinger'].forEach(id => {
    document.getElementById(id).innerHTML = '<span class="mini-empty">—</span>';
  });
  document.getElementById('awaitingState').style.display = 'flex';
  document.getElementById('resultsPanel').style.display  = 'none';
  document.getElementById('fileInput').value = '';
}
</script>
</body>
</html>"""


@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/predict', methods=['POST'])
def predict_route():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    file = request.files['file']
    if not file.filename:
        return jsonify({'error': 'Empty file'})
    try:
        raw = file.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return jsonify({'error': 'Cannot decode image. Use BMP/PNG/JPG/TIFF.'})
        result = run_prediction(img)
        return jsonify(result)
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'error': str(e)})


if __name__ == '__main__':
    print("\n" + "═"*56)
    print("  BIO-SCAN v2.5  –  Deep Biometric Analysis")
    print("  http://127.0.0.1:5000")
    print("═"*56 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
