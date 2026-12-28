"""Mixed files along widths.py's order: the GEMM inputs with the least damage per multiply go to the narrow build first, attention never.

  curve.py MODEL WIDE.d1q.safetensors NARROW.d1q.safetensors widths.<format>.json OUT_DIR SHARE...

SHARE: of the multiply work outside attention, 0 to 1. Writes MODEL-pNNN.d1q.safetensors for each and points.json (what each holds).
Judge them on the calibration set, choose there, and judge the choice once on the evaluation set."""
import json,os,re,sys
import mix
model,wide,narrow,alone,out=sys.argv[1:6]; shares=[float(s) for s in sys.argv[6:]]; os.makedirs(out,exist_ok=True)
A=json.load(open(alone))["alone"]; m=mix.head(wide)[3]; work={}
for l in m["linears"].values(): work[l["input"]]=work.get(l["input"],0)+l["shape"][0]*l["shape"][1]
tot=sum(work.values()); att=lambda g:bool(re.search("attn|gdn",g)); order=sorted(work,key=lambda g:A[g]["damage"]/work[g]); rest=sum(w for g,w in work.items() if not att(g)); P=[]
for s in shares:
    some=[];n=0
    for g in order:
        if att(g) or n+work[g]>s*rest+1: continue
        some.append(g); n+=work[g]
    name=f"{model}-p{round(100*s):03d}"; p=f"{out}/{name}.d1q.safetensors"; mix.mix(wide,narrow,p,name,name[len(model)+1:],set(some).__contains__); P.append({"file":p,"share":s,"work":round(n/tot,4),"inputs":some}); print(p)
json.dump(P,open(out+"/points.json","w"),indent=1)
