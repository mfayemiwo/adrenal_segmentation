#!/usr/bin/env python3
"""S2 exploratory screening: quantify *whole-model* conv cost and ablate inputs.

No weights changed, no external/holdout data. Quantized screen, then explicit
signed-event versus matched quantization check for the selected joint model.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from c2_spiking_bottleneck_pilot import (
    TARGET, select, patches, counts, conv_apply, matched_conv,
    logits, patch_metrics, self_test,
)

TARGETS = (
    TARGET,
    "encoder.stages.0.0.convs.1.conv",
    "encoder.stages.1.0.convs.1.conv",
    "decoder.stages.3.convs.0.conv",
    "decoder.stages.4.convs.0.conv",
    "decoder.stages.4.convs.1.conv",
)
STEPS = (1, 2, 4, 8)
MARGIN = .005
WORST = .03
MIN_MODEL_SAVING = .05


def valid_axis(n_src, n_dst, k, stride, pad, dilation):
    # Count valid pairs of one spatial axis; works for forward or transpose
    # with source=output (forward) or source=input (transpose).
    return sum(max(0, min(n_src-1, (n_dst-1+pad-dilation*i)//stride)
                   - max(0, -(-(pad-dilation*i)//stride)) + 1)
               for i in range(k))


def valid_macs(m, x, y):
    src, dst = (x.shape[2:], y.shape[2:]) if isinstance(m, nn.ConvTranspose3d) \
        else (y.shape[2:], x.shape[2:])
    per_axis = [valid_axis(*v) for v in zip(src, dst, m.kernel_size,
                                          m.stride, m.padding, m.dilation)]
    return int(x.shape[0]*m.in_channels*m.out_channels//m.groups*math.prod(per_axis))


def unit_test_cost():
    # Boundary-aware count, checked against explicit small all-ones convolution.
    for stride in (1, 2):
        for cls in (nn.Conv3d, nn.ConvTranspose3d):
            m = cls(2, 3, 3, stride=stride, padding=1, bias=False)
            m.weight.data.fill_(1)
            x = torch.ones(1, 2, 4, 5, 6)
            y = m(x)
            assert valid_macs(m, x, y) == int(y.sum())
    print("PASS: valid Conv3d/ConvTranspose3d MAC counting")


def case_values(rows):
    values = defaultdict(list)
    for r in rows:
        for k in (1, 2):
            if r[f"dice{k}"] is not None:
                values[r["case"]].append(float(r[f"dice{k}"]))
    return {c: float(np.mean(v)) for c, v in values.items()}


def describe(rows, base):
    scores, baseline = case_values(rows), case_values(base)
    assert scores.keys() == baseline.keys()
    delta = np.array([scores[c]-baseline[c] for c in sorted(scores)])
    return dict(cases=len(scores), patches=len(rows),
                dice=float(np.mean(list(scores.values()))),
                mean_delta=float(delta.mean()), worst_case_delta=float(delta.min()),
                case_losses_gt_003=int((delta < -WORST).sum()),
                empty_ref_fp=sum(r[f"pred{k}"] for r in rows for k in (1,2)
                                 if int(r[f"ref{k}"]) == 0))


def gate(d):
    return d["mean_delta"] >= -MARGIN and d["worst_case_delta"] >= -WORST


def read_s1(path):
    m = json.loads((path/"manifest.json").read_text())
    assert m["target"] == TARGET
    raw = list(csv.DictReader((path/"patch_metrics.csv").open()))
    rows = []
    for r in raw:
        for k in (1, 2):
            r[f"dice{k}"] = float(r[f"dice{k}"]) if r[f"dice{k}"] else None
            for field in ("ref", "pred"):
                r[f"{field}{k}"] = int(r[f"{field}{k}"])
        rows.append(r)
    analog = [r for r in rows if r["mode"] == "analog"]
    spike = [r for r in rows if r["mode"] == "spike" and int(r["steps"]) == 1]
    assert len(analog) == len(spike) == 36
    return m, describe(spike, analog)


def quant_stats(conv, x, t, pos, neg):
    cp, cn = counts(x, t, pos, neg)
    xp = cp.to(x.dtype)
    xn = cn.to(x.dtype)
    del cp, cn
    quant = xp*(pos/t) - xn*(neg/t)
    out = conv_apply(conv, quant, conv.bias)
    # Second or first stride-one same-padded conv: input fanout is symmetric.
    assert conv.groups == 1 and conv.stride == (1,1,1)
    assert conv.dilation == (1,1,1) and conv.padding_mode == "zeros"
    assert all(2*p == k-1 for p,k in zip(conv.padding, conv.kernel_size))
    fan = F.conv3d(torch.ones_like(x[:,:1]),
                   x.new_ones((1,1,*conv.kernel_size)), padding=conv.padding)
    events = xp+xn
    synops = float((events*fan).sum().item()*conv.out_channels)
    return out, dict(synops=synops, dense_macs=valid_macs(conv,x,out),
                     firing_rate=float(events.sum().item()/(t*x.numel())),
                     clipped_fraction=float(((x>pos)|(x<-neg)).float().mean().item()))


def main():
    a=argparse.ArgumentParser()
    for opt in ("model","preprocessed","s1","out"):
        a.add_argument("--"+opt,type=Path,required=True)
    a=a.parse_args()
    torch.set_num_threads(1)
    self_test()
    unit_test_cost()
    s1, s1_result=read_s1(a.s1)
    print("S1 individual-case check:",json.dumps(s1_result))
    a.out.mkdir(parents=True,exist_ok=False)
    split=json.loads((a.preprocessed/"splits_final.json").read_text())[0]
    train,val=split["train"],split["val"]
    assert len(set(train))==1095 and len(set(val))==158 and not set(train)&set(val)
    cal=s1["calibration_ids"]
    old=s1["development_ids"]
    assert len(cal)==8 and set(cal)<=set(train) and len(old)==12 and set(old)<=set(val)
    # A new diagnostic sample, excluding the original 12 pilot patients.
    dev=select(list(set(val)-set(old)),12,"s2-new-dev")
    assert len(dev)==12 and not set(dev)&set(old)
    plans=json.loads((a.model/"plans.json").read_text())
    cfg=plans["configurations"]["3d_fullres"]
    size=tuple(cfg["patch_size"])
    assert size==(128,128,128)
    folder=a.preprocessed/cfg["data_identifier"]

    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    assert torch.cuda.is_available()
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device("cuda")
    predictor=nnUNetPredictor(device=device,perform_everything_on_device=True,
                              verbose=False,allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(a.model),use_folds=(0,),
                                                   checkpoint_name="checkpoint_final.pth")
    net=predictor.network.to(device).eval()
    net.load_state_dict(predictor.list_of_parameters[0],strict=True)
    assert sum(p.numel() for p in net.parameters())==31196399
    # Encoder stages wrap StackedConvBlocks in Sequential; decoder stages
    # are StackedConvBlocks directly (C2 architecture audit, job 11294081).
    modules={}
    for p in TARGETS:
        try:
            m=net.get_submodule(p)
        except AttributeError as e:
            available=[n for n,v in net.named_modules() if isinstance(v,nn.Conv3d)]
            raise RuntimeError(f"Missing S2 target {p}; available Conv3d paths: {available}") from e
        if not isinstance(m,nn.Conv3d):
            raise TypeError(f"S2 target {p} is {type(m).__name__}, expected Conv3d")
        modules[p]=m
        print(f"Verified S2 target: {p} | {m.in_channels}->{m.out_channels} | kernel={m.kernel_size}",flush=True)
    assert len(set(modules.values()))==len(modules)
    originals={p:m.forward for p,m in modules.items()}
    scales={TARGET:(float(s1["positive_scale"]),float(s1["negative_scale"]))}
    activation_samples=defaultdict(list)
    profile=defaultdict(int)
    handles=[]
    sample_index=0
    def collect(name):
        def hook(_m, inp):
            z=inp[0].detach().reshape(-1)
            # Bounded deterministic strided sample, odd stride + varying offset.
            stride=max(1, math.ceil(z.numel()/200000))
            if stride%2==0:
                stride+=1
            activation_samples[name].append(z[(sample_index*37)%stride::stride].float().cpu().numpy())
        return hook
    def profile_hook(name):
        def hook(m, inp, out):
            if sample_index==0:
                profile[name]+=valid_macs(m,inp[0],out)
        return hook

    with torch.inference_mode():
        for name,m in net.named_modules():
            if isinstance(m,(nn.Conv3d,nn.ConvTranspose3d)):
                handles.append(m.register_forward_hook(profile_hook(name)))
        for name,m in modules.items():
            if name!=TARGET:
                handles.append(m.register_forward_pre_hook(collect(name)))
        try:
            for i,c in enumerate(cal,1):
                for _,x,_ in patches(folder,c,size):
                    logits(net,torch.from_numpy(x[None]).to(device))
                    sample_index+=1
                print(f"Calibration {i}/{len(cal)}",flush=True)
        finally:
            for h in handles:
                h.remove()
        assert sample_index==24
        for name,samples in activation_samples.items():
            v=np.concatenate(samples)
            assert np.isfinite(v).all() and (v>0).any() and (v<0).any()
            scales[name]=(max(float(np.percentile(v[v>0],99.9)),1e-8),
                          max(float(np.percentile(-v[v<0],99.9)),1e-8))
        assert set(scales)==set(TARGETS)
        # Shared encoder registered twice in the architecture but named_modules
        # deduplicates it; match candidate hooks by actual module identity.
        canonical={id(m):name for name,m in net.named_modules()}
        layer_macs={p:profile[canonical[id(m)]] for p,m in modules.items()}
        total=sum(profile.values())
        assert total>0 and all(v>0 for v in layer_macs.values())
        shares={p:layer_macs[p]/total for p in TARGETS}
        manifest=dict(s1_case_check=s1_result,calibration_ids=cal,old_dev_ids=old,
                      development_ids=dev,scales=scales,steps=STEPS,
                      total_dense_valid_conv_macs_per_patch=total,
                      layer_dense_valid_macs_per_patch=layer_macs,
                      layer_dense_conv_shares=shares,all_conv_profile=profile,
                      note="Label-centred diagnostic patches, exploratory, no energy measurement.")
        (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2))
        print("Whole-model convolution profile:",json.dumps(dict(total=total,shares=shares),indent=2))

        def run(inp, spec, mode):
            counters={}
            for p,t in spec.items():
                m=modules[p]
                pos,neg=scales[p]
                def forward(z,m=m,p=p,t=t,pos=pos,neg=neg):
                    if mode=="zero":
                        return conv_apply(m,torch.zeros_like(z),m.bias)
                    if mode=="quant":
                        out,s=quant_stats(m,z,t,pos,neg)
                    else:
                        out,s=matched_conv(m,z,t,pos,neg,"spike")
                    counters[p]=s
                    return out
                m.forward=forward
            try:
                y=logits(net,inp)
            finally:
                for p in spec:
                    modules[p].forward=originals[p]
            if mode!="zero":
                assert set(counters)==set(spec)
            return y,counters

        rows=[]
        baselines=[]
        with (a.out/"patch_metrics.jsonl").open("w") as stream:
            def record(c,kind,y,pred,mode,layer,t,stats=None,**extra):
                r=dict(case=c,patch=kind,mode=mode,layer=layer,steps=t,
                       **patch_metrics(pred,y),**extra)
                if stats:
                    dense=sum(layer_macs[p] for p in stats)
                    assert abs(sum(s["dense_macs"] for s in stats.values())-dense) < max(1,dense*1e-5)
                    synops=sum(s["synops"] for s in stats.values())
                    r.update(synops=synops,target_dense_macs=dense,
                             model_conv_ratio=(total-dense+synops)/total,
                             layer_stats=stats)
                rows.append(r)
                stream.write(json.dumps(r)+"\n")
                stream.flush()
                return r

            for i,c in enumerate(dev,1):
                for kind,x,y in patches(folder,c,size):
                    inp=torch.from_numpy(x[None]).to(device)
                    base=logits(net,inp).argmax(1)[0].cpu().numpy()
                    baselines.append(record(c,kind,y,base,"analog","all",0))
                    for p in TARGETS:
                        out,_=run(inp,{p:1},"zero")
                        record(c,kind,y,out.argmax(1)[0].cpu().numpy(),"zero",p,0)
                        del out
                        for t in STEPS:
                            out,stats=run(inp,{p:t},"quant")
                            record(c,kind,y,out.argmax(1)[0].cpu().numpy(),"quant",p,t,stats)
                            del out
                print(f"Layer screen {i}/{len(dev)}",flush=True)

            screen={}
            chosen={}
            for p in TARGETS:
                zero=describe([r for r in rows if r["layer"]==p and r["mode"]=="zero"],baselines)
                item=dict(zero=zero,conv_share=shares[p],settings={})
                for t in STEPS:
                    rr=[r for r in rows if r["layer"]==p and r["mode"]=="quant" and r["steps"]==t]
                    d=describe(rr,baselines)
                    d["synop_mac_ratio"]=sum(r["synops"] for r in rr)/sum(r["target_dense_macs"] for r in rr)
                    d["model_conv_saving"]=1-float(np.mean([r["model_conv_ratio"] for r in rr]))
                    item["settings"][str(t)]=d
                    # A zero-equivalent layer is not counted as evidence for
                    # useful event coding. Lowest passing T wins otherwise.
                    if p not in chosen and not gate(zero) and gate(d) and d["synop_mac_ratio"]<1:
                        chosen[p]=t
                screen[p]=item
            print("Layer screen summary:",json.dumps(screen,indent=2))
            print("Joint candidate:",json.dumps(chosen))
            joint=None
            # The joint candidate is explicitly evaluated, not inferred from
            # single-layer deltas. This remains an exploratory same-sample check.
            if chosen:
                for i,c in enumerate(dev,1):
                    for kind,x,y in patches(folder,c,size):
                        inp=torch.from_numpy(x[None]).to(device)
                        q,qs=run(inp,chosen,"quant")
                        qp=q.argmax(1)[0].cpu().numpy()
                        record(c,kind,y,qp,"joint_quant","joint",0,qs)
                        s,ss=run(inp,chosen,"spike")
                        sp=s.argmax(1)[0].cpu().numpy()
                        record(c,kind,y,sp,"joint_spike","joint",0,ss,
                               quant_label_disagreement=float(np.mean(sp!=qp)),
                               quant_logit_max_abs=float((s-q).abs().max().item()))
                        del q,s
                        z,_=run(inp,chosen,"zero")
                        record(c,kind,y,z.argmax(1)[0].cpu().numpy(),"joint_zero","joint",0)
                        del z
                    print(f"Joint candidate {i}/{len(dev)}",flush=True)
                rr=[r for r in rows if r["mode"]=="joint_spike"]
                j=describe(rr,baselines)
                j.update(model_conv_saving=1-float(np.mean([r["model_conv_ratio"] for r in rr])),
                         max_quant_label_disagreement=max(r["quant_label_disagreement"] for r in rr),
                         max_quant_logit_abs=max(r["quant_logit_max_abs"] for r in rr))
                zero=describe([r for r in rows if r["mode"]=="joint_zero"],baselines)
                joint=dict(spike=j,zero=zero,quant=describe(
                    [r for r in rows if r["mode"]=="joint_quant"],baselines),
                    passes=bool(gate(j) and not gate(zero) and j["model_conv_saving"]>=MIN_MODEL_SAVING
                                and j["max_quant_label_disagreement"]<=1e-5))
            result=dict(s1_T1=s1_result,total_valid_conv_macs_per_patch=total,
                        layer_screen=screen,selected_layers=chosen,joint=joint,
                        advance=bool(joint and joint["passes"]))
            (a.out/"summary.json").write_text(json.dumps(result,indent=2))
            print("S2 RESULT",json.dumps(result,indent=2))
            print("SUCCESS: S2 exploratory layer screen:",a.out)


if __name__=="__main__":
    main()
