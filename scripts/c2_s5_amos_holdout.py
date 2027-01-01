#!/usr/bin/env python3
"""S5 frozen AMOS100 historical holdout comparison. No training or model selection."""
import argparse
import copy
import csv
import json
import math
import os
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
import numpy as np
from c2_s4_full_volume import ARMS, MARGIN, SMALL_MM3, N_SHARDS, sha, read, write, ci, surface_metrics

S4_SHA="0c1cc5b2e688f4d790b8c5ef386f7a8a6f2f8cd47c489e83398a19bb3b5fbca2"
SPLIT_SHA="da5a95ee5f05445a79897e68a77f08a2051e75f397d187145be1a35b08119219"
C2_SHA="0c9b3008789923d7abb74e7fff90d0cd94cc45be875a07c06bc6b8c6139f93ac"


def locked_cohort(a):
    assert sha(a.s4/"summary.json")==S4_SHA
    s4=read(a.s4/"summary.json")
    assert s4["advance"] and all(s4["criteria"].values()) and s4["n_cases"]==158
    manifests=[read(a.s4/"manifests"/f"shard_{i}.json") for i in range(N_SHARDS)]
    locked=manifests[0]
    assert all(m==locked for m in manifests)
    assert locked["code_commit"]=="bc1e3128f0ba891a1c2324b2a4931b14fec8ba31"
    assert locked["split_sha256"]==SPLIT_SHA==sha(a.pre/"splits_final.json")
    assert locked["c2_checkpoint_sha256"]==C2_SHA==sha(a.model/"fold_0/checkpoint_final.pth")
    for key,path in (("plans_sha256",a.model/"plans.json"),("dataset_sha256",a.model/"dataset.json"),
                     ("s3_weights_sha256",a.s3/"decoder_final.pt"),
                     ("s3_manifest_sha256",a.s3/"manifest.json"),("s3_summary_sha256",a.s3/"summary.json")):
        assert locked[key]==sha(path),"S4 artifact changed: "+key
    split=read(a.pre/"splits_final.json")[0]
    assert len(split["train"])==1095 and len(split["val"])==158 and len(set(split["train"]+split["val"]))==1253
    plan=read(a.plan)
    assert plan["dataset_id"]==702 and set(plan["fold0_train_ids"])==set(split["train"]) and set(plan["fold0_val_ids"])==set(split["val"])
    root=Path(plan["source_paths"]["amos_dataset701"])
    assert sha(root/"split_manifest.json")==plan["sha256_sources"]["amos_split_manifest"]
    old=read(root/"split_manifest.json")
    ids=sorted(old["heldout_cases"])
    assert len(ids)==len(set(ids))==100 and len(set(old["train_cases"]))==200
    assert not set(ids)&set(old["train_cases"])
    assert set(ids)==set(plan["original_amos_test_case_ids_RESERVED_NOT_IN_DATASET"])
    assert {"am_"+x for x in old["train_cases"]}=={x for x in split["train"] if x.startswith("am_")}
    assert not {"am_"+x for x in ids}&set(split["train"]+split["val"])
    assert {p.name.removesuffix("_0000.nii.gz") for p in (root/"imagesTs").glob("*_0000.nii.gz")}==set(ids)
    assert {p.name.removesuffix(".nii.gz") for p in (root/"labelsTs").glob("*.nii.gz")}==set(ids)
    return ids,root,locked


def holdout_metrics(pred,truth,spacing,vox):
    """Use S4 overlap and surface definitions, with explicit empty-reference convention."""
    assert pred.shape==truth.shape and np.isin(pred,[0,1,2]).all() and np.isin(truth,[0,1,2]).all()
    result={}
    for label,side in ((1,"left"),(2,"right")):
        p=pred==label;t=truth==label
        nr,npred=int(t.sum()),int(p.sum());tp=int(np.count_nonzero(p&t))
        hd,nsd=surface_metrics(p,t,spacing) if nr and npred else (None,0. if nr or npred else None)
        result[side]=dict(dice=2*tp/(nr+npred) if nr+npred else 1.,
                          iou=tp/(nr+npred-tp) if nr+npred else 1.,
                          ref_voxels=nr,pred_voxels=npred,tp=tp,fp=npred-tp,fn=nr-tp,
                          ref_mm3=nr*vox,pred_mm3=npred*vox,hd95_mm=hd,nsd2mm=nsd)
    result["bilateral_dice"]=(result["left"]["dice"]+result["right"]["dice"])/2
    return result

def evaluate(a):
    import importlib.metadata as md
    import nibabel as nib
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
    from nnunetv2.inference.sliding_window_prediction import compute_steps_for_sliding_window
    from c2_s3_qat_recovery import TARGETS,T,targets,ste_self_test
    from c2_s2_layer_screen import quant_stats
    from c2_spiking_bottleneck_pilot import matched_conv,self_test
    torch.set_num_threads(1)
    self_test()
    ste_self_test()
    assert torch.cuda.is_available()
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    assert md.version("nnunetv2")=="2.8.1", "S4 audited against nnU-Net 2.8.1"
    s3=read(a.s3/"summary.json")
    m3=read(a.s3/"manifest.json")
    ck=a.s3/"decoder_final.pt"
    assert s3["advance"] is True and all(s3["criteria"].values())
    assert s3["steps_per_arm"]==512
    weights=torch.load(ck,map_location="cpu",weights_only=True)
    assert weights["steps_per_arm"]==512 and tuple(weights["targets"])==TARGETS
    assert set(weights["weights"])=={"dense_ft","qat"}
    scales={p:tuple(map(float,weights["scales"][p])) for p in TARGETS}
    assert scales=={p:tuple(map(float,m3["scales"][p])) for p in TARGETS}
    total=int(m3["total_dense_valid_conv_macs_per_patch"])
    td=int(m3["target_dense_valid_conv_macs_per_patch"])
    assert total==460832245504 and 0<td<total
    ids,root,locked=locked_cohort(a)
    assert 0<=a.shard<N_SHARDS
    class FP32Predictor(nnUNetPredictor):
        def _internal_maybe_mirror_and_predict(self,x):
            # nnU-Net opens autocast in the outer sliding-window function.
            # Disable it for ALL network forwards, including mirrored tiles.
            with torch.autocast("cuda",enabled=False):
                return super()._internal_maybe_mirror_and_predict(x.float())
    predictor=FP32Predictor(tile_step_size=.5,use_gaussian=True,use_mirroring=True,
                             device=torch.device("cuda"),perform_everything_on_device=True,
                             verbose=False,allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(a.model),use_folds=(0,),
                                                    checkpoint_name="checkpoint_final.pth")
    teacher=predictor.network.to("cuda").eval()
    teacher.load_state_dict(predictor.list_of_parameters[0],strict=True)
    teacher.requires_grad_(False)
    assert sum(p.numel() for p in teacher.parameters())==31196399
    models={"c2":teacher,"frozen_quant":teacher}
    for k in ("dense_ft","qat"):
        n=copy.deepcopy(teacher).eval()
        for p,m in targets(n).items():
            m.load_state_dict(weights["weights"][k][p],strict=True)
        n.requires_grad_(False)
        models[k]=n
    models["qat_quant"]=models["qat_spike"]=models["qat"]
    pm,cm,lm=predictor.plans_manager,predictor.configuration_manager,predictor.label_manager
    assert tuple(cm.patch_size)==(128,128,128)
    assert not lm.has_regions and lm.ignore_label is None and list(lm.foreground_labels)==[1,2]
    assert cm.previous_stage_name is None
    mirror=tuple(predictor.allowed_mirroring_axes or ())
    manifest=dict(code_commit=os.environ.get("S5_GIT_COMMIT","unknown"),
                  c2_checkpoint_sha256=sha(a.model/"fold_0/checkpoint_final.pth"),
                  split_sha256=sha(a.pre/"splits_final.json"),
                  plans_sha256=sha(a.model/"plans.json"),
                  dataset_sha256=sha(a.model/"dataset.json"),
                  historical_summary_sha256=sha(a.model/"fold_0/validation/summary.json"),
                  s3_weights_sha256=sha(ck),s3_manifest_sha256=sha(a.s3/"manifest.json"),
                  s3_summary_sha256=sha(a.s3/"summary.json"),arms=list(ARMS),
                  nnunet=md.version("nnunetv2"),torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(0),scales=scales,steps=T,
                  total_valid_conv_macs=total,target_valid_conv_macs=td,
                  tile_step=.5,gaussian=True,mirror_axes=list(mirror),
                  fp32_forwards=True,aggregation="nnU-Net default float16",
                  cases=ids, cohort="AMOS100_historical_holdout",
                  source_split_sha256=sha(root/"split_manifest.json"),
                  parent_s4_summary_sha256=sha(a.s4/"summary.json"))
    for k in ("c2_checkpoint_sha256","split_sha256","plans_sha256","dataset_sha256",
              "s3_weights_sha256","s3_manifest_sha256","s3_summary_sha256","nnunet","torch",
              "gpu","scales","steps","arms","total_valid_conv_macs","target_valid_conv_macs",
              "tile_step","gaussian","mirror_axes","fp32_forwards","aggregation"):
        assert json.loads(json.dumps(manifest[k]))==locked[k], "S4 locked setting drift: "+k
    out=a.out
    (out/"cases").mkdir(parents=True,exist_ok=True)
    (out/"manifests").mkdir(exist_ok=True)
    # Use JSON canonicalization so tuples/lists compare identically on requeue.
    manifest=json.loads(json.dumps(manifest))
    mp=out/"manifests"/f"shard_{a.shard}.json"
    if mp.exists():
        assert read(mp)==manifest,"manifest changed since prior run"
    else:
        write(mp,manifest)
    selected=ids[a.shard::N_SHARDS]
    preprocessor=cm.preprocessor_class(verbose=False)
    rw=pm.image_reader_writer_class()
    ending=predictor.dataset_json["file_ending"]
    for k in ARMS:
        (out/"predictions"/k).mkdir(parents=True,exist_ok=True)
    print(f"S5 shard {a.shard}/{N_SHARDS} | {len(selected)} cases | mirror {mirror}",flush=True)

    @contextmanager
    def converted(net,mode):
        mods=targets(net)
        originals={p:m.forward for p,m in mods.items()}
        counts={p:dict(calls=0,synops=0.,dense_macs=0.,
                       firing_rate_sum=0.,clipped_fraction_sum=0.,
                       max_layer_abs_error=0.) for p in TARGETS}
        try:
            for p,m in mods.items():
                pos,neg=scales[p]
                def forward(z,p=p,m=m,pos=pos,neg=neg):
                    assert z.dtype==torch.float32
                    if mode=="quant":
                        y,s=quant_stats(m,z,T,pos,neg)
                    else:
                        y,s=matched_conv(m,z,T,pos,neg,"spike")
                    c=counts[p]
                    c["calls"]+=1
                    c["synops"]+=s["synops"]
                    c["dense_macs"]+=s["dense_macs"]
                    c["firing_rate_sum"]+=s["firing_rate"]
                    c["clipped_fraction_sum"]+=s["clipped_fraction"]
                    c["max_layer_abs_error"]=max(c["max_layer_abs_error"],s.get("layer_max_abs_error",0.))
                    return y
                m.forward=forward
            yield counts
        finally:
            for p,m in mods.items():
                m.forward=originals[p]

    with torch.inference_mode():
        for i,cid in enumerate(selected,1):
            dest=out/"cases"/f"{cid}.json"
            if dest.exists():
                old=read(dest)
                assert old["case_id"]==cid and old["s3_weights_sha256"]==manifest["s3_weights_sha256"]
                assert set(old["arms"])==set(ARMS)
                assert old["image_sha256"]==sha(root/"imagesTs"/(cid+"_0000"+ending))
                assert old["reference_sha256"]==sha(root/"labelsTs"/(cid+ending))
                print(f"Shard {a.shard} {i}/{len(selected)} {cid}: already complete",flush=True)
                continue
            image=root/"imagesTs"/(cid+"_0000"+ending)
            ref=root/"labelsTs"/(cid+ending)
            image_sha,ref_sha=sha(image),sha(ref)
            data,_,props=preprocessor.run_case([str(image)],None,pm,cm,predictor.dataset_json)
            x=torch.from_numpy(np.array(data[:],dtype=np.float32,copy=True))
            del data
            assert x.ndim==4 and x.shape[0]==1
            padded=[max(n,p) for n,p in zip(x.shape[1:],cm.patch_size)]
            tiles=math.prod(len(v) for v in compute_steps_for_sliding_window(padded,cm.patch_size,.5))
            expected=tiles*(2**len(mirror))
            # Only input CT/features enter predictor. Native reference is
            # retrieved exclusively for evaluation.
            im_header,ref_header=nib.load(str(image)),nib.load(str(ref))
            assert im_header.shape==ref_header.shape and np.allclose(im_header.affine,ref_header.affine,atol=1e-3,rtol=0), "AMOS reference grid mismatch"
            gt,gt_props=rw.read_seg(str(ref))
            gt=np.asarray(gt)
            assert gt.ndim==4 and gt.shape[0]==1 and np.isin(gt,[0,1,2]).all()
            gt=gt[0].astype(np.uint8,copy=False)
            spacing=tuple(map(float,gt_props["spacing"]))
            assert len(spacing)==3 and all(v>0 for v in spacing)
            affine=nib.load(str(ref)).affine
            vox=float(abs(np.linalg.det(affine[:3,:3])))
            assert vox>0
            gram=affine[:3,:3].T@affine[:3,:3]
            off=gram-np.diag(np.diag(gram))
            shear=bool(np.max(np.abs(off))/max(np.max(np.diag(gram)),1e-12)>1e-3)
            record=dict(case_id=cid,s3_weights_sha256=manifest["s3_weights_sha256"],
                        tiles=tiles,forwards_per_arm=expected,
                        native_shape=list(gt.shape),spacing_mm=spacing,
                        voxel_volume_mm3=vox,nonorthogonal_affine=shear,
                        image_sha256=image_sha,reference_sha256=ref_sha,arms={})
            q_native=None
            for arm in ARMS:
                net=models[arm]
                predictor.network=net
                mode="spike" if arm=="qat_spike" else "quant" if arm in ("frozen_quant","qat_quant") else None
                since=time.monotonic()
                with converted(net,mode) if mode else nullcontext(None) as counters:
                    raw=predictor.predict_sliding_window_return_logits(x).cpu()
                assert torch.isfinite(raw).all()
                pred=convert_predicted_logits_to_segmentation_with_correct_shape(
                    raw,pm,cm,lm,props,return_probabilities=False,num_threads_torch=4)
                del raw
                pred=np.asarray(pred,dtype=np.uint8)
                assert pred.shape==gt.shape
                met=holdout_metrics(pred,gt,spacing,vox)
                met["elapsed_seconds"]=time.monotonic()-since
                if counters:
                    assert all(c["calls"]==expected for c in counters.values()),"unexpected/retried TTA calls"
                    dense=sum(c["dense_macs"] for c in counters.values())
                    assert abs(dense-td*expected)<max(1.,td*expected*1e-5)
                    synops=sum(c["synops"] for c in counters.values())
                    met.update(synops=synops,dense_conv_macs=total*expected,
                               target_dense_macs=td*expected,
                               model_conv_saving=(td*expected-synops)/(total*expected),
                               layer_stats=counters)
                if arm=="qat_quant":
                    q_native=pred
                if arm=="qat_spike":
                    assert q_native is not None
                    differing=int(np.count_nonzero(q_native!=pred))
                    union=int(np.count_nonzero((q_native!=0)|(pred!=0)))
                    record["quant_spike_agreement"]=dict(differing_voxels=differing,
                            total_voxels=int(pred.size),foreground_union_voxels=union,
                            fraction=differing/pred.size,
                            foreground_fraction=differing/max(1,union),
                            bil_dice_abs_diff=abs(met["bilateral_dice"]-record["arms"]["qat_quant"]["bilateral_dice"]))
                    del q_native
                rw.write_seg(pred,str(out/"predictions"/arm/(cid+ending)),props)
                record["arms"][arm]=met
                print(f"  {cid} {arm}: {met['bilateral_dice']:.5f} | {met['elapsed_seconds']:.1f}s",flush=True)
                del pred
            write(dest,record)
            print(f"Shard {a.shard} {i}/{len(selected)} complete | windows={tiles}",flush=True)
            del x,gt
    print(f"SUCCESS: S5 shard {a.shard} | {len(selected)} cases",flush=True)


def summary(a):
    expected,root,locked=locked_cohort(a)
    manifests=[read(a.out/"manifests"/f"shard_{i}.json") for i in range(N_SHARDS)]
    assert all(m==manifests[0] for m in manifests),"shard manifests differ"
    m=manifests[0]
    assert m["cases"]==expected
    assert m["s3_weights_sha256"]==locked["s3_weights_sha256"]==sha(a.s3/"decoder_final.pt")
    assert m["source_split_sha256"]==sha(root/"split_manifest.json")
    assert m["parent_s4_summary_sha256"]==sha(a.s4/"summary.json")
    files=sorted((a.out/"cases").glob("*.json"))
    assert [p.stem for p in files]==expected, "missing/extra case records"
    rows=[read(f) for f in files]
    for r,c in zip(rows,expected):
        assert r["case_id"]==c and set(r["arms"])==set(ARMS)
        assert r["s3_weights_sha256"]==m["s3_weights_sha256"]
        assert r["image_sha256"]==sha(root/"imagesTs"/(c+"_0000.nii.gz"))
        assert r["reference_sha256"]==sha(root/"labelsTs"/(c+".nii.gz"))
    volumes=np.array([[r["arms"]["c2"][k]["ref_mm3"] for k in ("left","right")] for r in rows])
    present=volumes>0
    small=(volumes<SMALL_MM3)&present
    small_patient=small.any(1)
    masks={"all":np.ones(len(rows),dtype=bool),"bilateral_reference_present":present.all(1),
           "small_patient":small_patient,"not_small_patient":~small_patient}
    arr={a:np.array([[r["arms"][a][k]["dice"] for k in ("left","right")] for r in rows]) for a in ARMS}
    report={}
    for arm in ARMS:
        dice=arr[arm]
        bil=dice.mean(1)
        s=dict(bilateral_mean=float(bil.mean()),ci95=ci(bil),median=float(np.median(bil)),
               left_mean=float(dice[:,0].mean()),right_mean=float(dice[:,1].mean()),
               left_zero=int((dice[:,0]==0).sum()),right_zero=int((dice[:,1]==0).sum()),
               below_half=int((bil<.5).sum()),at_least_09=int((bil>=.9).sum()),
               small_gland_mean=float(dice[small].mean()) if small.any() else None,
               reference_present_gland_mean=float(dice[present].mean()) if present.any() else None,
               subsets={k:dict(n=int(v.sum()),mean=float(bil[v].mean()) if v.any() else None,
                              ci95=ci(bil[v])) for k,v in masks.items()})
        if arm in ARMS:
            glands=[r["arms"][arm][k] for r in rows for k in ("left","right")]
            hd=[g["hd95_mm"] for g in glands if g["hd95_mm"] is not None]
            ns=[g["nsd2mm"] for g in glands if g["nsd2mm"] is not None]
            s.update(mean_iou=float(np.mean([g["iou"] for g in glands])),
                     mean_nsd2mm=float(np.mean(ns)) if ns else None, nsd_n_defined=len(ns),
                     mean_hd95_mm_nonempty=float(np.mean(hd)) if hd else None,
                     hd95_n_defined=len(hd),hd95_n_undefined=len(glands)-len(hd),
                     mean_abs_volume_error_mm3=float(np.mean([abs(g["pred_mm3"]-g["ref_mm3"]) for g in glands])),
                     empty_pred=int(sum(g["pred_voxels"]==0 for g in glands)))
            if "synops" in rows[0]["arms"][arm]:
                syn=sum(r["arms"][arm]["synops"] for r in rows)
                dense=sum(r["arms"][arm]["dense_conv_macs"] for r in rows)
                td=sum(r["arms"][arm]["target_dense_macs"] for r in rows)
                s.update(model_conv_saving=(td-syn)/dense,target_synop_mac_ratio=syn/td,
                         total_modeled_synops=syn,total_dense_conv_macs=dense)
        report[arm]=s
    pairs={}
    for x,y in (("dense_ft","c2"),("frozen_quant","c2"),("qat_quant","qat_spike"),
                ("qat_spike","c2"),("qat_spike","dense_ft"),("qat_spike","frozen_quant")):
        d=(arr[x]-arr[y]).mean(1)
        pair=dict(mean_delta=float(d.mean()),ci95=ci(d),worst_case=float(d.min()),
                  n_loss_gt_003=int((d<-.03).sum()),mean_abs_delta=float(np.abs(d).mean()),
                  max_abs_delta=float(np.abs(d).max()),
                  small_gland_delta=float((arr[x]-arr[y])[small].mean()) if small.any() else None,
                  subsets={k:dict(n=int(v.sum()),mean_delta=float(d[v].mean()) if v.any() else None,
                                  ci95=ci(d[v])) for k,v in masks.items()})
        pairs[f"{x}_vs_{y}"]=pair
    agr=[r["quant_spike_agreement"] for r in rows]
    agreements=dict(total_differing_voxels=sum(z["differing_voxels"] for z in agr),
                    global_disagreement=sum(z["differing_voxels"] for z in agr)/sum(z["total_voxels"] for z in agr),
                    max_case_disagreement=max(z["fraction"] for z in agr),
                    max_case_foreground_disagreement=max(z["foreground_fraction"] for z in agr),
                    max_case_bil_dice_diff=max(z["bil_dice_abs_diff"] for z in agr))
    criteria=dict(dice_ci_vs_c2=pairs["qat_spike_vs_c2"]["ci95"][0]>-MARGIN,
                  dice_ci_vs_dense_ft=pairs["qat_spike_vs_dense_ft"]["ci95"][0]>-MARGIN,
                  saving_gate=report["qat_spike"]["model_conv_saving"]>=.05,
                  agreement_gate=agreements["max_case_disagreement"]<=1e-5 and agreements["max_case_bil_dice_diff"]<=.001)
    result=dict(n_cases=len(rows),n_small_patients=int(small_patient.sum()),
                n_small_glands=int(small.sum()),n_reference_absent_glands=int((~present).sum()),
                n_nonorthogonal_affines=sum(r["nonorthogonal_affine"] for r in rows),
                scores=report,paired=pairs,quant_spike_agreement=agreements,
                criteria={k:bool(v) for k,v in criteria.items()},advance=bool(all(criteria.values())),
                note="AMOS historical holdout, excluded from Dataset702 fitting, earlier C0 results inspected; NOT a genuinely fresh independent confirmatory cohort. Frozen comparison, no tuning. Modeled conv ops only. HD95 undefined on empty masks; NSD 0 if one empty, undefined if both empty; Dice 1 if both empty. Nonorthogonal boundary distances approximate.")
    write(a.out/"summary.json",result)
    with (a.out/"patient_metrics.csv").open("w",newline="") as f:
        fields=["case_id","arm","bilateral_dice","left_dice","right_dice",
                "left_ref_mm3","right_ref_mm3","left_hd95_mm","right_hd95_mm",
                "left_nsd2mm","right_nsd2mm","model_conv_saving"]
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        for r in rows:
            for arm in ARMS:
                g=r["arms"][arm]
                w.writerow(dict(case_id=r["case_id"],arm=arm,
                    bilateral_dice=g["bilateral_dice"],left_dice=g["left"]["dice"],right_dice=g["right"]["dice"],
                    left_ref_mm3=g["left"]["ref_mm3"],right_ref_mm3=g["right"]["ref_mm3"],
                    left_hd95_mm=g["left"]["hd95_mm"],right_hd95_mm=g["right"]["hd95_mm"],
                    left_nsd2mm=g["left"]["nsd2mm"],right_nsd2mm=g["right"]["nsd2mm"],
                    model_conv_saving=g.get("model_conv_saving")))
    print("S5 RESULT",json.dumps(result,indent=2),flush=True)
    print("SUCCESS: S5 100-patient AMOS heldout comparison",a.out,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("evaluate","summarize"))
    for x in ("model","pre","s3","s4","plan","out"):
        p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--shard",type=int,default=-1)
    a=p.parse_args()
    if a.action=="evaluate":
        evaluate(a)
    else:
        summary(a)


if __name__=="__main__":
    main()
