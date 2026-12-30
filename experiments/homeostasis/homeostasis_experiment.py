"""Pre-specified BrainGPT dorsal threshold homeostasis pilot.

Synthetic balanced cycle only; no private text or checkpoints. Controls:
fixed threshold 1.0, fixed lower threshold 0.5, and adaptive threshold.
The primary outcome is epoch-8 evaluation silence. Secondary outcomes are
accuracy, log loss, threshold trajectory, and training reward.
"""
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np

root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root))
if (root/'BrainGPT-verify').is_dir():
    sys.path.insert(0,str(root/'BrainGPT-verify'))
from brain import BrainTextGenerator

SEEDS=(7,17,27,37,47)
EPOCHS=8
MODES=('control','fixed low','adaptive')
def seq(start,count):
    return [(start+i)%4 for i in range(count+1)]
TRAIN=seq(0,256)
EVAL=[seq(i,64) for i in (1,2,3,0)]

def fingerprint(model):
    return hashlib.sha256(b''.join(s.w.tobytes() for s in model.all_synapses)).hexdigest()

def evaluate(model):
    before=fingerprint(model)
    threshold_before=model.dorsal.v_thresh
    hits=total=silent=0
    bits=0.
    for seq_ in EVAL:
        model.reset()
        for x,y in zip(seq_,seq_[1:]):
            model.step(x)
            p=model.last_probs
            assert np.isfinite(p).all() and np.isclose(p.sum(),1)
            hits += int(p.argmax()==y)
            silent += int(not model.dorsal.spikes.any())
            bits -= np.log2(max(float(p[y]),1e-300))
            total += 1
    assert fingerprint(model)==before
    assert model.dorsal.v_thresh==threshold_before
    return hits/total,bits/total,silent/total

def run():
    rows=[]
    for mode in MODES:
        for seed in SEEDS:
            model=BrainTextGenerator(
                vocab_size=4,n_ventral=64,n_memory=32,n_dorsal=64,
                k_ventral=8,k_memory=4,k_dorsal=8,lr=0.002,seed=seed,
                use_critic=True,use_replay=False,replay_capacity=256)
            model.dorsal.v_thresh=.5 if mode=='fixed low' else 1.
            for epoch in range(EPOCHS+1):
                reward=None
                if epoch:
                    model.reset()
                    rs=[]
                    for x,y in zip(TRAIN,TRAIN[1:]):
                        rs.append(model.step(x,target_idx=y)[1])
                        if mode=='adaptive':
                            count=float(model.dorsal.spikes.sum())
                            model.dorsal.v_thresh=float(np.clip(model.dorsal.v_thresh+.02*(count/8.-1.),.25,2.))
                    reward=float(np.mean(rs))
                a,b,s=evaluate(model)
                rows.append(dict(mode=mode,seed=seed,epoch=epoch,
                    train_mean_reward=reward,eval_accuracy=a,
                    eval_bits_per_character=b,eval_dorsal_silence_fraction=s,
                    dorsal_threshold=model.dorsal.v_thresh))
    with open('homeostasis-results.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    counts=np.full((4,4),.5)
    for x,y in zip(TRAIN,TRAIN[1:]):counts[x,y]+=1
    p=counts/counts.sum(axis=1,keepdims=True)
    truth=[(x,y) for s in EVAL for x,y in zip(s,s[1:])]
    print('Uniform 25% / 2 bits; bigram', np.mean([p[x].argmax()==y for x,y in truth]),np.mean([-np.log2(p[x,y]) for x,y in truth]))
    for mode in MODES:
        for epoch in (0,EPOCHS):
            vals=[r for r in rows if r['mode']==mode and r['epoch']==epoch]
            print(mode,epoch,{k:(float(np.mean([r[k] for r in vals])),float(np.std([r[k] for r in vals]))) for k in ('eval_dorsal_silence_fraction','eval_accuracy','eval_bits_per_character','dorsal_threshold')})
    ctl={r['seed']:r for r in rows if r['mode']=='control' and r['epoch']==EPOCHS}
    for mode in MODES[1:]:
        vals=[r for r in rows if r['mode']==mode and r['epoch']==EPOCHS]
        for key in ('eval_dorsal_silence_fraction','eval_accuracy','eval_bits_per_character'):
            diff=[r[key]-ctl[r['seed']][key] for r in vals]
            print('paired delta',mode,key,'mean',np.mean(diff),'sd',np.std(diff),'seeds',diff)
    return rows

if __name__=='__main__':
    run()
