"""Read-only S4 error decomposition and source acquisition metadata, no model inference.
Private, score-blind source-only review sample (all small-patient cases + random controls).
"""
import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

SPLIT_SHA = "da5a95ee5f05445a79897e68a77f08a2051e75f397d187145be1a35b08119219"
S4_SHA = "0c1cc5b2e688f4d790b8c5ef386f7a8a6f2f8cd47c489e83398a19bb3b5fbca2"
C2_SHA = "0c9b3008789923d7abb74e7fff90d0cd94cc45be875a07c06bc6b8c6139f93ac"
SEED = 20270101
SIDES = ("left", "right")
ARMS = ("c2", "qat_spike")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean(xs):
    return statistics.fmean(xs) if xs else None


def positive_number(s):
    try:
        f = float(s)
        return f if math.isfinite(f) and f > 0 else None
    except (TypeError, ValueError):
        return None


def thickness_bin(t):
    if t is None:
        return "unknown"
    if t <= 1.25:
        return "le_1p25mm"
    if t <= 2.5:
        return "1p25_to_2p5mm"
    return "gt_2p5mm"


def volume_bin(v):
    return "lt1500" if v < 1500 else "1500_to_3000" if v < 3000 else "ge3000"


def gland_metric(g):
    nr, npred, tp, fp, fn = (int(g[k]) for k in ("ref_voxels","pred_voxels","tp","fp","fn"))
    require(nr > 0 and min(npred,tp,fp,fn) >= 0 and tp+fp==npred and tp+fn==nr, "invalid voxel counts")
    dice = 2*tp/(nr+npred)
    require(abs(dice-float(g["dice"]))<1e-10, "Dice mismatch")
    v = float(g["ref_mm3"])
    require(math.isfinite(v) and v>0, "bad gland volume")
    require(abs(float(g["pred_mm3"])/v-npred/nr)<1e-8, "volume ratio mismatch")
    if npred == 0:
        error = "empty"
    elif tp == 0:
        error = "no_overlap_nonempty"
    elif fp > 2*fn:
        error = "fp_dominant"
    elif fn > 2*fp:
        error = "fn_dominant"
    else:
        error = "mixed_or_no_error"
    return dict(ref_mm3=v,volume_bin=volume_bin(v),dice=dice,
                precision=tp/npred if npred else None, recall=tp/nr,
                volume_ratio=npred/nr,fp_over_ref=fp/nr,fn_over_ref=fn/nr,error=error)


def summarize(rows):
    poor = [r for r in rows if r["dice"] < .75]
    ratios = [r["volume_ratio"] for r in rows]
    return dict(n_glands=len(rows),n_patients=len({r["case_id"] for r in rows}),
                mean_dice=mean([r["dice"] for r in rows]),
                mean_precision_nonempty=mean([r["precision"] for r in rows if r["precision"] is not None]),
                precision_defined=sum(r["precision"] is not None for r in rows),
                mean_recall=mean([r["recall"] for r in rows]),
                median_pred_ref_volume_ratio=statistics.median(ratios) if ratios else None,
                mean_fp_over_ref=mean([r["fp_over_ref"] for r in rows]),
                mean_fn_over_ref=mean([r["fn_over_ref"] for r in rows]),
                n_dice_lt075=len(poor),error_counts_dice_lt075=dict(Counter(r["error"] for r in poor)))


def group(rows,key,summary):
    return {k:summary([r for r in rows if r[key]==k]) for k in sorted({r[key] for r in rows})}


def patient_summary(rows):
    return dict(n_patients=len(rows),n_small_patients=sum(r["small_patient"] for r in rows),
                c2_mean=mean([r["c2"] for r in rows]),snn_mean=mean([r["qat_spike"] for r in rows]))


def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def review_selection(patients):
    small=sorted(r["case_id"] for r in patients if r["small_patient"])
    other=sorted(r["case_id"] for r in patients if not r["small_patient"])
    require(len(small)==32 and len(other)==126, "size inventory changed")
    rng=random.Random(SEED)
    chosen=small+rng.sample(other,32)
    rng.shuffle(chosen)
    return chosen


def run(a):
    split_path=a.pre/"splits_final.json"
    require(sha(split_path)==SPLIT_SHA, "split hash mismatch")
    split=read(split_path)[0]
    train,val=sorted(split["train"]),sorted(split["val"])
    require(len(train)==1095 and len(val)==158 and len(set(train+val))==1253, "split membership mismatch")
    require(all(c.startswith("tsv3_") for c in val), "expected all-TS development")
    plan=read(a.plan)
    require(plan["dataset_id"]==702 and set(plan["fold0_train_ids"])==set(train)
            and set(plan["fold0_val_ids"])==set(val), "frozen plan mismatch")
    root=Path(plan["source_paths"]["totalseg_source"])
    meta_path=root/"meta.csv"
    require(sha(meta_path)==plan["sha256_sources"]["totalseg_meta_csv"],"frozen source meta.csv hash mismatch")
    ts_ids={c.removeprefix("tsv3_") for c in train+val if c.startswith("tsv3_")}
    meta={}
    with meta_path.open(newline="",encoding="utf-8-sig") as f:
        reader=csv.DictReader(f,delimiter=";")
        require({"image_id","slice_thickness","split"}.issubset(reader.fieldnames or []),"metadata fields missing")
        for r in reader:
            cid=r["image_id"].strip()
            if cid not in ts_ids:
                continue
            require(cid not in meta and r["split"].strip().lower()=="train","TS metadata membership error")
            meta[cid]=positive_number(r["slice_thickness"])
    require(set(meta)==ts_ids and len(meta)==1053,"metadata incomplete")
    def thickness(cid):
        return thickness_bin(meta[cid.removeprefix("tsv3_")])
    train_ts=[c for c in train if c.startswith("tsv3_")]
    require(len(train_ts)==895,"TS training count drift")
    require(sha(a.s4/"summary.json")==S4_SHA, "S4 summary hash mismatch")
    summary=read(a.s4/"summary.json")
    require(summary["advance"] and summary["n_cases"]==158,"S4 not accepted")
    manifests=[read(a.s4/"manifests"/f"shard_{i}.json") for i in range(8)]
    m=manifests[0]
    require(all(x==m for x in manifests) and m["split_sha256"]==SPLIT_SHA and
            m["c2_checkpoint_sha256"]==C2_SHA and set(m["cases"])==set(val),"S4 manifests mismatch")
    files={p.stem:p for p in (a.s4/"cases").glob("*.json")}
    require(set(files)==set(val),"S4 case inventory mismatch")
    rows=[];patients=[]
    for cid in val:
        r=read(files[cid])
        require(r["case_id"]==cid and r["s3_weights_sha256"]==m["s3_weights_sha256"],"record mismatch")
        v=[float(r["arms"]["c2"][k]["ref_mm3"]) for k in SIDES]
        p=dict(case_id=cid,small_patient=min(v)<1500,thickness_bin=thickness(cid),
               acquisition_size_group=("small" if min(v)<1500 else "not_small")+":"+thickness(cid))
        for arm in ARMS:
            bilateral=[]
            for side,ref_mm3 in zip(SIDES,v):
                g=gland_metric(r["arms"][arm][side])
                require(abs(g["ref_mm3"]-ref_mm3)<1e-8,"arm reference changed")
                bilateral.append(g["dice"])
                rows.append(dict(case_id=cid,side=side,arm=arm,thickness_bin=thickness(cid),**g))
            p[arm]=mean(bilateral)
            require(abs(p[arm]-r["arms"][arm]["bilateral_dice"])<1e-10,"patient score mismatch")
        patients.append(p)
    require(sum(r["small_patient"] for r in patients)==32,"small-patient count drift")
    for arm in ARMS:
        require(abs(mean([p[arm] for p in patients])-summary["scores"][arm]["bilateral_mean"])<1e-10,"S4 aggregate drift")
        require(sum(r["volume_bin"]=="lt1500" for r in rows if r["arm"]==arm)==48,"small-gland count drift")
    chosen=review_selection(patients)
    review=[];key=[]
    for i,cid in enumerate(chosen,1):
        code=f"QC{i:03d}"
        folder=root/cid.removeprefix("tsv3_")
        r=dict(case_id=code,split="development",
               image_path=str(folder/"ct.nii.gz"),
               left_label_path=str(folder/"segmentations/adrenal_gland_left.nii.gz"),
               right_label_path=str(folder/"segmentations/adrenal_gland_right.nii.gz"),
               review_status="UNREVIEWED",laterality_check="",boundary_check="",
               complete_gland_check="",review_reason="",reviewer="",review_date="")
        require(all(Path(r[k]).is_file() for k in ("image_path","left_label_path","right_label_path")),"source QC files missing")
        review.append(r); key.append(dict(review_id=code,case_id=cid))
    result=dict(n_train_ts=len(train_ts),n_dev=len(val),s4_summary_sha256=S4_SHA,
                split_sha256=SPLIT_SHA,metadata_sha256=sha(meta_path),
                acquisition_thickness_ts_train=dict(sorted(Counter(thickness(c) for c in train_ts).items())),
                acquisition_thickness_ts_dev=dict(sorted(Counter(thickness(c) for c in val).items())),
                dev_patient_by_thickness=group(patients,"thickness_bin",patient_summary),
                dev_patient_by_size_and_thickness=group(patients,"acquisition_size_group",patient_summary),
                errors_by_arm_and_gland_volume={arm:group([r for r in rows if r["arm"]==arm],"volume_bin",summarize) for arm in ARMS},
                review_plan=dict(n=64,n_small_patients=32,n_controls=32,seed=SEED,review_status="UNREVIEWED"),
                note="Descriptive, not causal. Thickness metadata is not released voxel spacing. FP/FN against supplied reference, not clinical truth. Error type for Dice<.75: empty, nonempty no overlap, FP>2*FN, FN>2*FP, otherwise mixed. Precision excludes empty predictions; recall includes zero. Glands within patients correlated. Sample uses reference size only; no prediction scores for review selection. No patient-specific files for public sharing.")
    a.out.mkdir(parents=True,exist_ok=False,mode=0o700)
    write_csv(a.out/"gland_errors_private.csv",rows)
    write_csv(a.out/"patients_private.csv",patients)
    write_csv(a.out/"review_plan_private.csv",review)
    write_csv(a.out/"review_key_private.csv",key)
    (a.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("C3 FAILURE AUDIT",json.dumps(result,indent=2,allow_nan=False),flush=True)
    print("SUCCESS: reference-only review plan and failure audit",a.out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pre","plan","s4","out"):
        p.add_argument("--"+k,required=True,type=Path)
    run(p.parse_args())
