#!/usr/bin/env python3
"""S1: frozen C2 signed-IF rate-code pilot on development patches, not full CTs.

A single bottleneck convolution consumes signed spike events. A matched
nonspiking quantization control has exactly the same representational levels.
This is a hybrid, fixed-point IF simulation; no learning or hardware energy claim.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TARGET = "encoder.stages.5.0.convs.1.conv"
STEPS = (1, 2, 4, 8, 16, 32)
SEED = "c2-s1-20261215"


def select(ids, n, salt):
    return sorted(ids, key=lambda x: hashlib.sha256(
        (SEED + salt + x).encode()).hexdigest())[:n]


def load_arrays(folder, cid):
    # Read only the frozen preprocessed C2 arrays, supporting both nnU-Net formats.
    base = folder / cid
    if base.with_suffix(".npz").is_file():
        with np.load(base.with_suffix(".npz")) as f:
            return f["data"], f["seg"]
    if base.with_suffix(".b2nd").is_file():
        import blosc2
        return (np.asarray(blosc2.open(str(base.with_suffix(".b2nd")), mode="r")[:]),
                np.asarray(blosc2.open(str(folder / (cid + "_seg.b2nd")), mode="r")[:]))
    raise FileNotFoundError(base)


def crop(a, center, size, fill):
    origin = [min(max(int(c)-s//2, 0), n-s) if n >= s else (n-s)//2
              for c, s, n in zip(center, size, a.shape[1:])]
    lo = [max(o, 0) for o in origin]
    hi = [min(o+s, n) for o, s, n in zip(origin, size, a.shape[1:])]
    src = (slice(None),) + tuple(slice(l, h) for l, h in zip(lo, hi))
    dst = (slice(None),) + tuple(slice(l-o, h-o) for l, h, o in zip(lo, hi, origin))
    result = np.full((a.shape[0], *size), fill, dtype=a.dtype)
    result[dst] = a[src]
    return result


def patches(folder, cid, size):
    data, seg = load_arrays(folder, cid)
    assert data.ndim == seg.ndim == 4 and data.shape[0] == seg.shape[0] == 1
    assert data.shape[1:] == seg.shape[1:]
    assert np.isfinite(data).all()
    # Deliberately label-centred diagnostic patches, not a deployable crop.
    # Every case also contributes a deterministic random patch.
    centers = []
    for label in (1, 2):
        coords = np.argwhere(seg[0] == label)
        if not len(coords):
            raise ValueError(f"{cid}: expected bilateral reference labels")
        centers.append((f"gland{label}", coords[len(coords)//2]))
    rng = np.random.default_rng(int(hashlib.sha256((SEED+cid).encode()).hexdigest()[:16],16))
    centers.append(("random", [rng.integers(0,n) for n in data.shape[1:]]))
    for kind, center in centers:
        x = crop(data, center, size, 0).astype(np.float32, copy=False)
        y = crop(seg, center, size, -1)[0]
        yield kind, x, y


def counts(x, steps, pos, neg):
    # Two signed rails; floor quantization with clipping. Negative LeakyReLU
    # activations are preserved using an independently calibrated scale.
    p = (x.clamp_min(0) / pos).clamp(max=1)
    n = ((-x).clamp_min(0) / neg).clamp(max=1)
    return (p.mul(steps).floor().to(torch.int32),
            n.mul(steps).floor().to(torch.int32))


def conv_apply(conv, x, bias):
    return F.conv3d(x, conv.weight, bias, conv.stride, conv.padding,
                    conv.dilation, conv.groups)


def matched_conv(conv, x, steps, pos, neg, mode):
    assert conv.groups == 1 and conv.stride == (1,1,1)
    assert conv.dilation == (1,1,1) and conv.padding_mode == "zeros"
    assert all(2*p == k-1 for p,k in zip(conv.padding, conv.kernel_size))
    assert torch.isfinite(x).all()
    cp, cn = counts(x, steps, pos, neg)
    quant = cp.to(x.dtype)*(pos/steps) - cn.to(x.dtype)*(neg/steps)
    ref = conv_apply(conv, quant, conv.bias)
    if mode == "quant":
        return ref, {}
    # Integer phase-accumulator IF, threshold T and subtractive reset.
    # Constant integer current is the calibrated count, not an analog
    # recurrent feature. The total event count exactly equals the quantizer.
    mp, mn = torch.zeros_like(cp), torch.zeros_like(cn)
    seen_p, seen_n = torch.zeros_like(cp), torch.zeros_like(cn)
    acc = torch.zeros_like(ref)
    for _ in range(steps):
        mp = mp + cp
        mn = mn + cn
        sp, sn = mp >= steps, mn >= steps
        mp = mp - sp.to(mp.dtype)*steps
        mn = mn - sn.to(mn.dtype)*steps
        seen_p += sp.to(cp.dtype)
        seen_n += sn.to(cn.dtype)
        # The convolution actually consumes weighted signed events each step.
        # Dense PyTorch is only a simulator of event-driven accumulation.
        event = sp.to(x.dtype)*(pos/steps) - sn.to(x.dtype)*(neg/steps)
        acc += conv_apply(conv, event, None)
    if conv.bias is not None:
        acc += conv.bias.view(1,-1,1,1,1)
    assert torch.equal(cp, seen_p) and torch.equal(cn, seen_n)
    torch.testing.assert_close(acc, ref, rtol=1e-3, atol=5e-4)
    # Count valid non-padding synaptic connections, not GPU operations.
    fanout = F.conv3d(torch.ones_like(x[:,:1]),
                      x.new_ones((1,1,*conv.kernel_size)),
                      padding=conv.padding)
    events = (seen_p+seen_n).float()
    synops = (events*fanout).sum().item()*conv.out_channels
    dense = fanout.sum().item()*conv.in_channels*conv.out_channels
    stats = dict(spikes=int(events.sum().item()), neurons=x.numel(),
                 firing_rate=events.sum().item()/(steps*x.numel()),
                 synops=synops, dense_macs=dense, synop_mac_ratio=synops/dense,
                 clipped_fraction=((x>pos)|(x<-neg)).float().mean().item(),
                 layer_max_abs_error=(acc-ref).abs().max().item())
    return acc, stats


def self_test():
    torch.manual_seed(91)
    conv = nn.Conv3d(2, 3, 3, padding=1, bias=True)
    x = torch.randn(1,2,4,4,4)
    with torch.no_grad():
        for t in STEPS:
            q,_ = matched_conv(conv,x,t,2.,1.5,"quant")
            s,stats = matched_conv(conv,x,t,2.,1.5,"spike")
            torch.testing.assert_close(q,s,rtol=1e-3,atol=5e-4)
            assert 0 <= stats["firing_rate"] <= 1
        # Zero input must emit no spikes; convolution bias still applied once.
        s,stats = matched_conv(conv,torch.zeros_like(x),4,2.,1.5,"spike")
        assert stats["spikes"] == stats["synops"] == 0
        torch.testing.assert_close(s,conv(torch.zeros_like(x)))
        # Fully saturated activations emit T events, with boundary fanout.
        s,stats = matched_conv(conv,torch.full_like(x,2.),4,2.,1.5,"spike")
        assert stats["firing_rate"] == 1 and stats["synop_mac_ratio"] == 4
    print("PASS: signed event count, bias, clipping, fanout and quantization equivalence")


def logits(net, x):
    y = net(x)
    if isinstance(y,(list,tuple)):
        y = y[0]
    assert torch.isfinite(y).all() and y.shape[1] == 3
    return y


def patch_metrics(pred, y):
    result = {}
    valid = y >= 0
    for label in (1,2):
        ref = y == label
        p = (pred == label) & valid
        nr, npred = int(ref.sum()), int(p.sum())
        result[f"ref{label}"] = nr
        result[f"pred{label}"] = npred
        # Dice defined only where reference foreground is present.
        result[f"dice{label}"] = 2*int((ref&p).sum())/(nr+npred) if nr else None
    return result


def summarize(rows):
    result = {}
    baseline = {(r["case"],r["patch"]):r for r in rows if r["mode"]=="analog"}
    for mode in ("analog","quant","spike"):
        for t in ((0,) if mode=="analog" else STEPS):
            rr = [r for r in rows if r["mode"]==mode and r["steps"]==t]
            if not rr:
                continue
            # Case-level means of reference-present patch/gland Dice.
            by_case, deltas = {}, {}
            for r in rr:
                b = baseline[(r["case"],r["patch"])]
                for lab in (1,2):
                    k = f"dice{lab}"
                    if r[k] is not None:
                        by_case.setdefault(r["case"],[]).append(r[k])
                        deltas.setdefault(r["case"],[]).append(r[k]-b[k])
            item = dict(patches=len(rr), cases=len(by_case),
                        diagnostic_patch_dice=statistics.mean(map(statistics.mean,by_case.values())),
                        paired_patch_delta=statistics.mean(map(statistics.mean,deltas.values())),
                        empty_reference_false_positive_voxels=sum(
                            r[f"pred{lab}"] for r in rr for lab in (1,2) if r[f"ref{lab}"]==0))
            if mode=="spike":
                for k in ("firing_rate","synop_mac_ratio","clipped_fraction",
                          "layer_max_abs_error","quant_logit_max_abs","quant_label_disagreement"):
                    item[k]=statistics.mean(r[k] for r in rr)
                item["global_synop_mac_ratio"]=sum(r["synops"] for r in rr)/sum(r["dense_macs"] for r in rr)
            result[f"{mode}_T{t}"]=item
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",type=Path)
    ap.add_argument("--preprocessed",type=Path)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args()
    torch.set_num_threads(1)
    self_test()
    if a.self_test:
        return
    assert a.model and a.preprocessed and a.out
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    assert torch.cuda.is_available()
    device=torch.device("cuda")
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    split=json.loads((a.preprocessed/"splits_final.json").read_text())[0]
    train,val=split["train"],split["val"]
    assert len(set(train))==len(train)==1095 and len(set(val))==len(val)==158
    assert not set(train)&set(val) and all(x.startswith("tsv3_") for x in val)
    cal=select([x for x in train if x.startswith("am_")],4,"cal-am")+select(
        [x for x in train if x.startswith("tsv3_")],4,"cal-ts")
    dev=select(val,12,"dev")
    assert len(cal)==8 and len(dev)==12 and not set(cal)&set(dev)
    a.out.mkdir(parents=True,exist_ok=False)
    plans=json.loads((a.model/"plans.json").read_text())
    config=plans["configurations"]["3d_fullres"]
    size=tuple(config["patch_size"])
    assert size==(128,128,128)
    folder=a.preprocessed/config["data_identifier"]
    predictor=nnUNetPredictor(device=device,perform_everything_on_device=True,
                              verbose=False,allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(a.model),use_folds=(0,),
                                                   checkpoint_name="checkpoint_final.pth")
    net=predictor.network.to(device).eval()
    net.load_state_dict(predictor.list_of_parameters[0],strict=True)
    assert sum(p.numel() for p in net.parameters())==31196399
    conv=net.get_submodule(TARGET)
    assert isinstance(conv,nn.Conv3d) and conv.in_channels==conv.out_channels==320
    original=conv.forward
    manifest=dict(seed=SEED,calibration_ids=cal,development_ids=dev,
                  patch_size=size,target=TARGET,steps=STEPS,
                  protocol="label-centred diagnostic patches plus random patch, not full CT",
                  calibration_percentile=99.9,torch=torch.__version__,gpu=torch.cuda.get_device_name(0))
    (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    activations=[]
    def capture(_module, inputs):
        assert inputs[0].shape[1:]==(320,4,4,4)
        activations.append(inputs[0].detach().float().cpu().numpy().ravel())
    with torch.inference_mode():
        handle=conv.register_forward_pre_hook(capture)
        try:
            for i,cid in enumerate(cal,1):
                for _,x,_ in patches(folder,cid,size):
                    logits(net,torch.from_numpy(x[None]).to(device))
                print(f"Calibration {i}/{len(cal)}",flush=True)
        finally:
            handle.remove()
        assert len(activations)==24
        act=np.concatenate(activations)
        assert np.isfinite(act).all()
        positive,negative=act[act>0],-act[act<0]
        assert len(positive) and len(negative)
        pos=max(float(np.percentile(positive,99.9)),1e-8)
        neg=max(float(np.percentile(negative,99.9)),1e-8)
        manifest.update(positive_scale=pos,negative_scale=neg)
        (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2))
        print(f"Calibration fixed from train only: positive={pos:.6g}, negative={neg:.6g}")
        rows=[]
        with (a.out/"patch_metrics.jsonl").open("w") as stream:
            def record(row):
                rows.append(row)
                stream.write(json.dumps(row)+"\n")
                stream.flush()
            for i,cid in enumerate(dev,1):
                for kind,x,y in patches(folder,cid,size):
                    inp=torch.from_numpy(x[None]).to(device)
                    base=logits(net,inp)
                    pred=base.argmax(1)[0].cpu().numpy()
                    common=dict(case=cid,patch=kind)
                    record(dict(**common,mode="analog",steps=0,**patch_metrics(pred,y)))
                    for t in STEPS:
                        stats={}
                        def forward_quant(z):
                            return matched_conv(conv,z,t,pos,neg,"quant")[0]
                        def forward_spike(z):
                            out,s=matched_conv(conv,z,t,pos,neg,"spike")
                            stats.update(s)
                            return out
                        try:
                            conv.forward=forward_quant
                            q=logits(net,inp)
                            qp=q.argmax(1)[0].cpu().numpy()
                            record(dict(**common,mode="quant",steps=t,**patch_metrics(qp,y)))
                            conv.forward=forward_spike
                            s=logits(net,inp)
                            sp=s.argmax(1)[0].cpu().numpy()
                            assert stats, "target convolution did not execute"
                            stats.update(quant_logit_max_abs=(s-q).abs().max().item(),
                                         quant_label_disagreement=float(np.mean(sp!=qp)))
                            record(dict(**common,mode="spike",steps=t,**patch_metrics(sp,y),**stats))
                        finally:
                            conv.forward=original
                print(f"Development {i}/{len(dev)} complete",flush=True)
        assert len(rows)==36*(1+2*len(STEPS))
        fields=sorted(set().union(*(r.keys() for r in rows)))
        with (a.out/"patch_metrics.csv").open("w") as f:
            w=csv.DictWriter(f,fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        summary=summarize(rows)
        (a.out/"summary.json").write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary,indent=2))
        print("SUCCESS: S1 diagnostic patch pilot, not full-volume validation:",a.out)


if __name__=="__main__":
    main()
