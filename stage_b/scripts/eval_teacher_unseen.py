"""Teacher vs. submitted student on STEAD traces that neither model was trained on.

The teacher was trained on STEAD by its authors. SeisBench marks their published
test list as split == "test"; this script uses only those traces that are also in
our own held-out pool. Writes experiments/teacher_unseen.json.

    python scripts/eval_teacher_unseen.py
"""
import json
import os
import sys

import numpy as np
import yaml

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(R)
sys.path[:0] = [R, os.path.join(R, "scripts")]
import tensorflow as tf
from tensorflow.keras.models import load_model
from kd_framework.teacher import load_teacher
from kd_framework.data import SeismicData
from shift_robustness import roll_batch,score
cfg=yaml.safe_load(open("config/flagship_shiftaug_scratch_500k.yaml",encoding="utf-8"))
d=SeismicData(cfg); m=d.dataset.metadata; cat=m["trace_category"].values; sp=m["split"].values
print("STEAD split",{k:int((sp==k).sum()) for k in set(sp)})
pool=np.array(d.test_indices()); isev=cat=="earthquake_local"
rng=np.random.default_rng(999); ev=rng.permutation(pool[isev[pool]])[:800]
print("our 800 test events by split",{k:int((sp[ev]==k).sum()) for k in set(sp)})
u=pool[sp[pool]=="test"]; print("held-out AND EQT test:",len(u),"events",int(isev[u].sum()))
rng=np.random.default_rng(999)
E=rng.permutation(u[isev[u]])[:800]; N=rng.permutation(u[~isev[u]])[:800]
def get(ix):
    A=[[],[],[]]
    for lo in range(0,len(ix),100):
        w,_,p,s=d.batch([int(i) for i in ix[lo:lo+100]]); A[0].append(w);A[1].append(p[...,0]);A[2].append(s[...,0])
    return [np.concatenate(a) for a in A]
W,YP,YS=get(E); WN,_,_=get(N)
pt=YP.argmax(1); r7=np.random.default_rng(7); st=np.where(YS.max(1)>.5,YS.argmax(1),pt+500)
sh=np.array([int(r7.integers(-(p-150),max(6000-s-400,1))) for p,s in zip(pt,st)])
Wr,Pr,Sr=roll_batch([W,YP,YS],sh)
def run(M,w):
    o=[M(tf.constant(w[l:l+100]),training=False) for l in range(0,len(w),100)]
    return [np.concatenate([x[k].numpy()[...,0] for x in o]) for k in range(3)]
def rule(D,P,S):
    out=[]
    for a,p,s in zip(D,P,S):
        b=np.diff(np.concatenate([[0],(a>.5).astype(int),[0]])); L=np.where(b==-1)[0]-np.where(b==1)[0]
        out.append(len(L)>0 and L.max()>=10 and (p.max()>.3 or s.max()>.3))
    return round(100*np.mean(out),2)
R_={}
for n,M in (("teacher",load_teacher(cfg["teacher"]["model_path"])),("student",load_model("experiments/flagship_shiftaug_scratch_500k/student_model.h5"))):
    a=run(M,W);b=run(M,Wr);c=run(M,WN)
    tp=(a[0].max(1)>.3).sum();fp=(c[0].max(1)>.3).sum()
    assert not set(E) & set(d.train_indices())
    R_[n]={"stored_P":score(a[1],YP),"stored_S":score(a[2],YS),"shifted_P":score(b[1],Pr),"shifted_S":score(b[2],Sr),
     "recall03":round(100*tp/800,2),"noise03":round(100*fp/800,2),"F1":round(2*tp/(2*tp+fp+800-tp),3),"rule_recall":rule(*a),"rule_false":rule(*c)}
    print(n,json.dumps(R_[n]))
json.dump(R_, open("experiments/teacher_unseen.json", "w"), indent=1)
