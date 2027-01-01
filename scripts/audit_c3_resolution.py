"""Read-only Dataset702 spacing / S4 error audit. No inference or holdout access."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SPLIT_SHA = "da5a95ee5f05445a79897e68a77f08a2051e75f397d187145be1a35b08119219"
C2_SHA = "0c9b3008789923d7abb74e7fff90d0cd94cc45be875a07c06bc6b8c6139f93ac"
SIDES = ("left", "right")

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def spacing(affine):
    a = np.asarray(affine, dtype=float)
    require(a.shape == (4, 4) and np.isfinite(a).all(), "invalid affine")
    s = np.linalg.norm(a[:3, :3], axis=0)
    require(np.all(s > 0) and abs(np.linalg.det(a[:3, :3])) > 0, "invalid spacing")
    return s

def spacing_bin(x):
    if x <= 1.00001:
        return "max_le_1mm"
    if x <= 1.50001:
        return "max_1_to_1p5mm"
    if x <= 2.50001:
        return "max_1p5_to_2p5mm"
    return "max_gt_2p5mm"

def describe(values):
    if not len(values):
        return None
    a = np.asarray(values, dtype=float)
    require(np.isfinite(a).all(), "nonfinite values")
    return {k: float(v) for k, v in zip(("min", "p25", "median", "p75", "max"),
                                              np.percentile(a, [0, 25, 50, 75, 100]))}

def avg(values):
    return float(np.mean(values)) if len(values) else None

def score_group(rows):
    return dict(n_patients=len(rows),
                n_small_patients=sum(r["small_patient"] for r in rows),
                c2_mean=avg([r["c2"] for r in rows]),
                snn_mean=avg([r["snn"] for r in rows]),
                paired_delta=avg([r["snn"]-r["c2"] for r in rows]),
                c2_below_half=sum(r["c2"] < .5 for r in rows),
                snn_loss_gt_003=sum(r["snn"]-r["c2"] < -.03 for r in rows))

def grouped(rows, key, func):
    return {v: func([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}

def header_summary(rows):
    return dict(n=len(rows), source_max_mm=describe([r["source_max_mm"] for r in rows]),
                prepared_max_mm=describe([r["prepared_max_mm"] for r in rows]),
                source_min_mm=describe([r["source_min_mm"] for r in rows]),
                source_anisotropy=describe([r["source_anisotropy"] for r in rows]),
                source_spacing_bins={b: sum(r["source_bin"] == b for r in rows) for b in
                  ("max_le_1mm", "max_1_to_1p5mm", "max_1p5_to_2p5mm", "max_gt_2p5mm")},
                source_grid_changed=sum(r["grid_changed"] for r in rows),
                prepared_voxel_count_multiplier_1mm_over_1p5mm=3.375)

def run(args):
    import nibabel as nib
    split_path = args.pre / "splits_final.json"
    require(sha(split_path) == SPLIT_SHA, "frozen split hash mismatch")
    split = read(split_path)[0]
    train, val = sorted(split["train"]), sorted(split["val"])
    require(len(train)==1095 and len(val)==158 and len(set(train+val))==1253, "split mismatch")
    geom = read(args.raw/"geometry_manifest.json")
    require(geom["status"]=="COMPLETE" and geom["dataset_id"]==702, "geometry manifest mismatch")
    ts = {r["model_case_id"]:r for r in geom["cases"]}
    require(set(ts)=={c for c in train+val if c.startswith("tsv3_")}, "TS case mismatch")
    manifests=[read(args.s4/"manifests"/f"shard_{i}.json") for i in range(8)]
    m=manifests[0]
    require(all(x==m for x in manifests) and m["split_sha256"]==SPLIT_SHA
            and m["c2_checkpoint_sha256"]==C2_SHA and set(m["cases"])==set(val), "S4 manifests mismatch")
    summary=read(args.s4/"summary.json")
    require(summary["n_cases"]==158 and summary["advance"] and all(summary["criteria"].values()), "S4 result mismatch")
    files={p.stem:p for p in (args.s4/"cases").glob("*.json")}
    require(set(files)==set(val), "S4 case inventory mismatch")
    rows=[]
    scores=[]
    glands=[]
    for cohort, ids in (("train",train),("dev",val)):
        for cid in ids:
            image=nib.load(str(args.raw/"imagesTr"/(cid+"_0000.nii.gz")))
            require(len(image.shape)==3, "CT must be 3D")
            require(image.header.get_xyzt_units()[0] in ("mm","unknown"), "unexpected spatial units")
            prep=spacing(image.affine)
            if cid in ts:
                g=ts[cid]
                require(np.allclose(image.affine,g["prepared_affine"],rtol=1e-5,atol=1e-4), "prepared affine mismatch")
                source=spacing(g["original_affine"])
                changed=not (tuple(image.shape)==tuple(g["source_shape"]) and
                             np.allclose(image.affine,g["original_affine"],rtol=1e-5,atol=1e-4))
                dataset="TotalSegmentator"
            else:
                require(cid.startswith("am_"), "unknown source")
                source=prep
                changed=False
                dataset="AMOS"
            row=dict(case_id=cid,cohort=cohort,dataset=dataset,
                     spatial_units=image.header.get_xyzt_units()[0],
                     source_min_mm=float(source.min()),source_max_mm=float(source.max()),
                     source_anisotropy=float(source.max()/source.min()),
                     prepared_max_mm=float(prep.max()),source_bin=spacing_bin(source.max()),
                     grid_changed=changed)
            rows.append(row)
            if cohort!="dev":
                continue
            r=read(files[cid])
            require(r["case_id"]==cid and r["s3_weights_sha256"]==m["s3_weights_sha256"], "S4 record mismatch")
            c,s=r["arms"]["c2"],r["arms"]["qat_spike"]
            v=[float(c[k]["ref_mm3"]) for k in SIDES]
            require(all(x>0 for x in v) and all(c[k]["ref_mm3"]==s[k]["ref_mm3"] for k in SIDES), "reference mismatch")
            patient=dict(row,c2=float(c["bilateral_dice"]),snn=float(s["bilateral_dice"]),
                         min_gland_mm3=min(v),small_patient=min(v)<1500,
                         volume_spacing_group=("small" if min(v)<1500 else "not_small")+":"+row["source_bin"],
                         fresh110=not r["previously_screened"])
            scores.append(patient)
            for k,x in zip(SIDES,v):
                glands.append(dict(case_id=cid,side=k,ref_mm3=x,source_bin=row["source_bin"],
                                   volume_bin="lt1500" if x<1500 else "1500_to_3000" if x<3000 else "ge3000",
                                   c2=float(c[k]["dice"]),snn=float(s[k]["dice"])))
    require(sum(r["small_patient"] for r in scores)==32 and sum(g["ref_mm3"]<1500 for g in glands)==48, "small subset drift")
    for arm,key in (("c2","c2"),("qat_spike","snn")):
        require(abs(avg([r[key] for r in scores])-summary["scores"][arm]["bilateral_mean"])<1e-10, "summary score drift")
    result=dict(n_train=len(train),n_dev=len(val),split_sha256=SPLIT_SHA,
                parent_s4_job=args.s4.name,s4_summary_sha256=sha(args.s4/"summary.json"),
                s4_code_commit=m["code_commit"],geometry_manifest_sha256=sha(args.raw/"geometry_manifest.json"),
                header_by_cohort=grouped(rows,"cohort",header_summary),
                header_train_by_source=grouped([r for r in rows if r["cohort"]=="train"],"dataset",header_summary),
                unknown_spatial_units=sum(r["spatial_units"]=="unknown" for r in rows),
                dev_by_source_max_spacing=grouped(scores,"source_bin",score_group),
                dev_by_size_and_spacing=grouped(scores,"volume_spacing_group",score_group),
                dev_glands_by_volume=grouped(glands,"volume_bin",lambda g:dict(
                    n_glands=len(g),n_patients=len({x["case_id"] for x in g}),
                    c2_mean=avg([x["c2"] for x in g]),snn_mean=avg([x["snn"] for x in g]))),
                note="Exploratory descriptive strata; source NIfTI grid spacing (not scanner slice thickness); AMOS uses linked prepared CT, TS original affine from geometry manifest; unknown units presumed mm as in S4. Patient-level groups, gland-level means descriptive and correlated. No causal resolution effect or label-quality diagnosis.")
    args.out.mkdir(parents=True,exist_ok=False)
    for name, data in (("headers_private.csv",rows),("dev_patient_private.csv",scores),("dev_gland_private.csv",glands)):
        with (args.out/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("C3 RESOLUTION AUDIT",json.dumps(result,indent=2,allow_nan=False),flush=True)
    print("SUCCESS: read-only resolution audit",args.out,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("raw","pre","s4","out"):
        p.add_argument("--"+k,type=Path,required=True)
    run(p.parse_args())
