#!/usr/bin/env python3
"""S3: fixed-T8 quantization-aware fine-tuning of two S2 decoder convs.

A frozen C2 teacher, matched dense fine-tuning and code-equivalent signed
event quantization with a straight-through gradient. Explicit IF inference
is evaluated only after training. No temporal-learning or energy claim.
"""
import argparse
import copy
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from c2_spiking_bottleneck_pilot import (
    select, patches, crop, load_arrays, counts, conv_apply, matched_conv,
    logits, patch_metrics, self_test,
)
from c2_s2_layer_screen import describe, gate, quant_stats

TARGETS = ("decoder.stages.3.convs.0.conv", "decoder.stages.4.convs.0.conv")
T = 8
SEED = 20261221
LR = 3e-4
N_AMOS, N_TS, N_DEV = 48, 208, 24
MIN_SAVING = .05
TEMPERATURE = 2.
KD_WEIGHT = .25


def sha256_file(path):
    d=hashlib.sha256()
    with path.open("rb") as f:
        while (chunk:=f.read(8*1024*1024)):
            d.update(chunk)
    return d.hexdigest()


def quantized_ste(z, pos, neg):
    # Exact quantized forward, identity surrogate input gradient; neither
    # membrane dynamics nor temporal credit assignment is learned here.
    with torch.no_grad():
        cp,cn=counts(z,T,pos,neg)
        q=cp.to(z.dtype)*(pos/T)-cn.to(z.dtype)*(neg/T)
    return q+(z-z.detach())


def ste_self_test():
    z=torch.tensor([-4.,-1.,-.1,0.,.1,1.,4.],requires_grad=True)
    q=quantized_ste(z,2.,1.)
    cp,cn=counts(z.detach(),T,2.,1.)
    torch.testing.assert_close(q,cp.float()*(2./T)-cn.float()*(1./T),rtol=0,atol=0)
    q.sum().backward()
    torch.testing.assert_close(z.grad,torch.ones_like(z))
    print("PASS: exact quantized forward and identity STE gradient",flush=True)


def train_crops(folder,cid,size):
    """Two deterministic crops per train case; labels are used only for sampling."""
    data,seg=load_arrays(folder,cid)
    assert data.ndim==seg.ndim==4 and data.shape[0]==seg.shape[0]==1
    assert data.shape[1:]==seg.shape[1:] and np.isfinite(data).all()
    rng=np.random.default_rng(int(hashlib.sha256(
        f"s3-train-{SEED}-{cid}".encode()).hexdigest()[:16],16))
    seg=seg.astype(np.int16,copy=False)
    present=[lab for lab in (1,2) if np.any(seg[0]==lab)]
    if present:
        coords=np.argwhere(seg[0]==rng.choice(present))
        center=coords[rng.integers(len(coords))]+rng.integers(-16,17,size=3)
        center=np.clip(center,0,np.array(data.shape[1:])-1)
        kind0="foreground_jitter"
    else:
        # Keep any true background-only training case rather than silently
        # dropping it or inventing a reference-positive crop.
        center=[rng.integers(0,n) for n in data.shape[1:]]
        kind0="background_only_random"
    uniform=[rng.integers(0,n) for n in data.shape[1:]]
    for kind,ctr in ((kind0,center),("random",uniform)):
        x=crop(data,ctr,size,0).astype(np.float32,copy=False)
        y=crop(seg,ctr,size,-1)[0].astype(np.int64,copy=False)
        if not np.any(y>=0):
            raise ValueError(f"{cid}/{kind}: no valid reference voxels")
        assert np.isin(y,[-1,0,1,2]).all()
        yield kind,x,y


def targets(net):
    m={p:net.get_submodule(p) for p in TARGETS}
    assert all(isinstance(v,nn.Conv3d) for v in m.values())
    assert all(v.stride==(1,1,1) and v.groups==1 for v in m.values())
    return m


@contextmanager
def override(net,scales,mode):
    mods=targets(net)
    original={p:m.forward for p,m in mods.items()}
    stats={}
    try:
        for p,m in mods.items():
            pos,neg=scales[p]
            def forward(z,p=p,m=m,pos=pos,neg=neg):
                if mode=="ste":
                    return conv_apply(m,quantized_ste(z,pos,neg),m.bias)
                if mode=="zero":
                    return conv_apply(m,torch.zeros_like(z),m.bias)
                if mode=="quant":
                    out,s=quant_stats(m,z,T,pos,neg)
                elif mode=="spike":
                    out,s=matched_conv(m,z,T,pos,neg,"spike")
                else:
                    raise ValueError(mode)
                stats[p]=s
                return out
            m.forward=forward
        yield stats
    finally:
        for p,m in mods.items():
            m.forward=original[p]


def trainable(net):
    net.requires_grad_(False)
    for m in targets(net).values():
        m.requires_grad_(True)
    params=[p for p in net.parameters() if p.requires_grad]
    assert params
    return params


def training_loss(z,y,teacher_prob):
    valid=y>=0
    ce=F.cross_entropy(z,y,ignore_index=-1)
    probs=z.softmax(dim=1)
    ds=[]
    for lab in (1,2):
        r=(y==lab).to(probs.dtype)
        p=probs[:,lab]*valid
        ds.append((2*(p*r).sum()+1e-5)/(p.sum()+r.sum()+1e-5))
    dl=1-torch.stack(ds).mean()
    logp=F.log_softmax(z/TEMPERATURE,dim=1)
    kl=F.kl_div(logp,teacher_prob,reduction="none").sum(1)
    kd=(kl*valid).sum()/valid.sum()*TEMPERATURE**2
    loss=ce+dl+KD_WEIGHT*kd
    return loss,dict(ce=float(ce.detach()),dice_loss=float(dl.detach()),kd=float(kd.detach()))


def weight_state(net):
    return {p:{k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
            for p,m in targets(net).items()}


def save_checkpoint(path,payload):
    tmp=path.with_suffix(".tmp")
    torch.save(payload,tmp)
    os.replace(tmp,path)


def main():
    ap=argparse.ArgumentParser()
    for p in ("model","preprocessed","s2","out"):
        ap.add_argument("--"+p,type=Path,required=True)
    a=ap.parse_args()
    torch.set_num_threads(1)
    self_test()
    ste_self_test()
    torch.manual_seed(SEED)
    assert torch.cuda.is_available()
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device("cuda")

    m2=json.loads((a.s2/"manifest.json").read_text())
    r2=json.loads((a.s2/"summary.json").read_text())
    assert r2["selected_layers"]=={p:T for p in TARGETS}
    assert r2["advance"] is False and r2["joint"]["passes"] is False
    scales={p:tuple(map(float,m2["scales"][p])) for p in TARGETS}
    assert all(x>0 for v in scales.values() for x in v)
    total=int(m2["total_dense_valid_conv_macs_per_patch"])
    target_dense=sum(int(m2["layer_dense_valid_macs_per_patch"][p]) for p in TARGETS)
    assert 0<target_dense<total
    split=json.loads((a.preprocessed/"splits_final.json").read_text())[0]
    train,val=split["train"],split["val"]
    assert len(set(train))==1095 and len(set(val))==158 and not set(train)&set(val)
    used=set(m2["old_dev_ids"])|set(m2["development_ids"])
    assert len(used)==24 and used<=set(val)
    dev=select(list(set(val)-used),N_DEV,"s3-fresh-dev")
    tr=select([c for c in train if c.startswith("am_")],N_AMOS,"s3-train-am")+\
       select([c for c in train if c.startswith("tsv3_")],N_TS,"s3-train-ts")
    assert len(tr)==len(set(tr))==N_AMOS+N_TS and len(dev)==N_DEV
    assert set(tr)<=set(train) and not set(dev)&used and not set(tr)&set(dev)
    tr=select(tr,len(tr),"s3-training-order")
    plans=json.loads((a.model/"plans.json").read_text())
    cfg=plans["configurations"]["3d_fullres"]
    size=tuple(cfg["patch_size"])
    assert size==(128,128,128)
    folder=a.preprocessed/cfg["data_identifier"]
    a.out.mkdir(parents=True,exist_ok=False)
    manifest=dict(seed=SEED,train_ids=tr,dev_ids=dev,excluded_pilot_dev_ids=sorted(used),
                  source_s2=str(a.s2),source_s2_summary_sha256=sha256_file(a.s2/"summary.json"),
                  source_s2_manifest_sha256=sha256_file(a.s2/"manifest.json"),
                  target_steps={p:T for p in TARGETS},scales=scales,
                  lr=LR,optimizer="AdamW betas default, weight_decay=1e-4",
                  training_steps_per_arm=2*len(tr),teacher_kd_temperature=TEMPERATURE,
                  teacher_kd_weight=KD_WEIGHT,patch_size=size,
                  total_dense_valid_conv_macs_per_patch=total,
                  target_dense_valid_conv_macs_per_patch=target_dense,
                  torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
                  precision="float32, TF32 disabled",
                  protocol="train-only fixed-schedule QAT recovery pilot; not full CT inference")
    (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2))

    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    predictor=nnUNetPredictor(device=device,perform_everything_on_device=True,
                              verbose=False,allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(a.model),use_folds=(0,),
                                                   checkpoint_name="checkpoint_final.pth")
    teacher=predictor.network.to(device).eval()
    teacher.load_state_dict(predictor.list_of_parameters[0],strict=True)
    assert sum(p.numel() for p in teacher.parameters())==31196399
    teacher.requires_grad_(False)
    students={k:copy.deepcopy(teacher).eval() for k in ("dense_ft","qat")}
    params={k:trainable(n) for k,n in students.items()}
    ntrain={k:sum(p.numel() for p in v) for k,v in params.items()}
    assert len(set(ntrain.values()))==1 and 0<ntrain["qat"]<31196399
    print("Trainable parameters:",ntrain,flush=True)
    optim={k:torch.optim.AdamW(v,lr=LR,weight_decay=1e-4) for k,v in params.items()}
    started=time.monotonic()
    step=0
    # Same CT crop, teacher, target, optimizer, number of trainable params,
    # LR and loss for the two arms. Evaluation mode preserves C2 inference
    # normalization/dropout behavior, but gradients are enabled.
    with (a.out/"training.jsonl").open("w") as log:
        for idx,c in enumerate(tr,1):
            for kind,x,y in train_crops(folder,c,size):
                x=torch.from_numpy(x[None]).to(device)
                y=torch.from_numpy(y[None]).to(device)
                with torch.no_grad():
                    teacher_prob=(logits(teacher,x)/TEMPERATURE).softmax(dim=1)
                step+=1
                for k,n in students.items():
                    opt=optim[k]
                    opt.zero_grad(set_to_none=True)
                    if k=="qat":
                        with override(n,scales,"ste"):
                            z=logits(n,x)
                    else:
                        z=logits(n,x)
                    loss,parts=training_loss(z,y,teacher_prob)
                    assert torch.isfinite(loss).item()
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(params[k],1.,error_if_nonfinite=True)
                    opt.step()
                    log.write(json.dumps(dict(step=step,mode=k,case=c,patch=kind,
                                              loss=float(loss.detach()),grad_norm=float(norm),**parts))+"\n")
                    del z,loss,norm
                del x,y,teacher_prob
                log.flush()
            if idx%8==0 or idx==len(tr):
                print(f"Training {idx}/{len(tr)} cases | {step} updates/arm | elapsed {(time.monotonic()-started)/60:.1f} min",
                      flush=True)
            if idx%32==0 or idx==len(tr):
                save_checkpoint(a.out/"decoder_progress.pt",dict(
                    cases_completed=idx,steps_per_arm=step,weights={k:weight_state(n) for k,n in students.items()},
                    optimizer={k:o.state_dict() for k,o in optim.items()}))
    assert step==2*len(tr)
    save_checkpoint(a.out/"decoder_final.pt",dict(
        steps_per_arm=step,targets=TARGETS,scales=scales,
        weights={k:weight_state(n) for k,n in students.items()}))
    for o in optim.values():
        o.zero_grad(set_to_none=True)
    del optim
    print("Training complete; starting frozen development evaluation",flush=True)

    rows=[]
    with torch.inference_mode(),(a.out/"dev_patch_metrics.jsonl").open("w") as log:
        def record(c,kind,y,z,mode,stats=None,**extra):
            pred=z.argmax(1)[0].cpu().numpy()
            r=dict(case=c,patch=kind,mode=mode,**patch_metrics(pred,y),**extra)
            if stats:
                assert set(stats)==set(TARGETS)
                dense=sum(s["dense_macs"] for s in stats.values())
                assert abs(dense-target_dense)<max(1,target_dense*1e-5)
                synops=sum(s["synops"] for s in stats.values())
                r.update(synops=synops,target_dense_macs=target_dense,
                         model_conv_ratio=(total-target_dense+synops)/total,layer_stats=stats)
            rows.append(r)
            log.write(json.dumps(r)+"\n")
            log.flush()
            return pred
        for idx,c in enumerate(dev,1):
            for kind,x,y in patches(folder,c,size):
                x=torch.from_numpy(x[None]).to(device)
                z=logits(teacher,x)
                record(c,kind,y,z,"c2")
                del z
                with override(teacher,scales,"quant") as stats:
                    z=logits(teacher,x)
                record(c,kind,y,z,"frozen_quant",stats)
                del z
                z=logits(students["dense_ft"],x)
                record(c,kind,y,z,"dense_ft")
                del z
                with override(students["qat"],scales,"quant") as qs:
                    q=logits(students["qat"],x)
                qp=record(c,kind,y,q,"qat_quant",qs)
                with override(students["qat"],scales,"spike") as ss:
                    s=logits(students["qat"],x)
                disagreement=float(np.mean(s.argmax(1)[0].cpu().numpy()!=qp))
                record(c,kind,y,s,"qat_spike",ss,quant_label_disagreement=disagreement,
                       quant_logit_max_abs=float((s-q).abs().max().item()))
                del q,s
                with override(students["qat"],scales,"zero"):
                    z=logits(students["qat"],x)
                record(c,kind,y,z,"qat_zero")
                del x,z
            print(f"Fresh development {idx}/{len(dev)}",flush=True)
    def arm(name):
        rr=[r for r in rows if r["mode"]==name]
        assert len(rr)==3*N_DEV
        return rr
    base=arm("c2")
    results={}
    for k in ("c2","frozen_quant","dense_ft","qat_quant","qat_spike","qat_zero"):
        rr=arm(k)
        d=describe(rr,base)
        if "model_conv_ratio" in rr[0]:
            d["model_conv_saving"]=1-float(np.mean([r["model_conv_ratio"] for r in rr]))
        if k=="qat_spike":
            d["max_quant_label_disagreement"]=max(r["quant_label_disagreement"] for r in rr)
            d["max_quant_logit_abs"]=max(r["quant_logit_max_abs"] for r in rr)
        results[k]=d
    vs_dense=describe(arm("qat_spike"),arm("dense_ft"))
    vs_frozen=describe(arm("qat_spike"),arm("frozen_quant"))
    spike=results["qat_spike"]
    criteria=dict(c2_dice_gate=bool(gate(spike)),matched_dense_dice_gate=bool(gate(vs_dense)),
                  zero_input_fails=not gate(results["qat_zero"]),
                  saving_gate=bool(spike["model_conv_saving"]>=MIN_SAVING),
                  label_agreement_gate=bool(spike["max_quant_label_disagreement"]<=1e-5))
    result=dict(steps_per_arm=step,trainable_params=ntrain,results=results,
                qat_spike_vs_dense_ft=vs_dense,qat_spike_vs_frozen_quant=vs_frozen,
                criteria=criteria,advance=all(criteria.values()),
                note="Exploratory diagnostic patch results; simulated operation counts, not measured energy.")
    (a.out/"summary.json").write_text(json.dumps(result,indent=2))
    print("S3 RESULT",json.dumps(result,indent=2))
    print("SUCCESS: S3 QAT recovery pilot:",a.out,flush=True)


if __name__=="__main__":
    main()
