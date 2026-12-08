"""Post-hoc analysis over retained checkpoints and persisted diagnostics only."""
from __future__ import annotations
import argparse,csv,hashlib,json,math
from pathlib import Path

def _rows(path):
    if not path.exists(): return []
    with path.open(newline="",encoding="utf-8") as f: return list(csv.DictReader(f))

def _number(value):
    try:
        x=float(value)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError): return None

def analyze(input_dir,out_dir,studies=("E3","E6","E7")):
    src=Path(input_dir); out=Path(out_dir); out.mkdir(parents=True,exist_ok=True); rows=[]; selected=[]
    for run_dir in sorted((src/"runs").glob("*")):
        if not run_dir.is_dir(): continue
        meta_path=run_dir/"config_resolved.json"; status_path=run_dir/"status.json"
        if not meta_path.exists() or not status_path.exists(): continue
        meta=json.loads(meta_path.read_text(encoding="utf-8")); status=json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("status")!="ok": continue
        checkpoint_dir=run_dir/"checkpoints"
        checkpoints=sorted(checkpoint_dir.glob("epoch_*.pt")) if checkpoint_dir.exists() else []
        if not checkpoints and (run_dir/"checkpoint.pt").exists(): checkpoints=[run_dir/"checkpoint.pt"]
        credit=_rows(run_dir/"credit.csv"); layers=_rows(run_dir/"layer.csv"); steps=_rows(run_dir/"steps.csv"); interventions=_rows(run_dir/"interventions.csv"); spectral=_rows(run_dir/"spectral.csv")
        for cp in checkpoints:
            state=__import__("torch").load(cp,map_location="cpu",weights_only=False)
            if int(state.get("epoch",-1))<0: raise ValueError(f"checkpoint lacks epoch metadata: {cp}")
            digest=hashlib.sha256(cp.read_bytes()).hexdigest()
            epoch=int(state["epoch"]); c=[r for r in credit if int(r.get("epoch",-1))==epoch]
            l=[r for r in layers if int(r.get("epoch",-1))==epoch]
            s=[r for r in steps if int(r.get("epoch",-1))==epoch]
            iv=[r for r in interventions if int(r.get("epoch",-1))==epoch]
            sp=[r for r in spectral if int(r.get("epoch",-1))==epoch]
            finite_cue=[_number(r.get("CUE")) for r in c]; finite_cue=[v for v in finite_cue if v is not None]
            elc=[_number(r.get("ELC")) for r in c]; elc=[v for v in elc if v is not None]
            ranks=[_number(r.get("applied_participation_rank")) for r in sp]; ranks=[v for v in ranks if v is not None]
            rows.append({"study":",".join(studies),"run_id":run_dir.name,"seed":meta.get("seed"),"epoch":epoch,"checkpoint":str(cp.resolve()),"checkpoint_sha256":digest,"experiment_config_id":meta.get("experiment_config_id"),"architecture":meta.get("architecture",meta.get("resolved_architecture")),"physical_block_count":meta.get("physical_block_count",meta.get("depth")),"horizon":meta.get("horizon",1),"spectral_rho":meta.get("spectral_rho",0.),"n_probe_rows":sum(1 for r in c if r.get("diag_batch_id","").startswith("probe_")),"n_layer_rows":len(l),"mean_CUE":sum(finite_cue)/len(finite_cue) if finite_cue else None,"mean_ELC":sum(elc)/len(elc) if elc else None,"matched_step_rows":len(s),"intervention_rows":len(iv),"spectral_parameter_rows":len(sp),"mean_applied_spectral_rank":sum(ranks)/len(ranks) if ranks else None,"status":"checkpoint_verified"})
            selected.append({"run_id":run_dir.name,"epoch":epoch,"path":str(cp.resolve()),"sha256":digest})
    if rows:
        with (out/"checkpoint_analysis.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out/"selected_checkpoints.json").write_text(json.dumps(selected,indent=2),encoding="utf-8")
    summary={"status":"ok","mode":"checkpoint_only_no_retraining","studies":list(studies),"checkpoints_analyzed":len(rows),"runs":len({r["run_id"] for r in rows}),"out":str(out.resolve())}
    (out/"analysis_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",required=True); ap.add_argument("--out",required=True); ap.add_argument("--studies",default="E3,E6,E7"); a=ap.parse_args()
    print(json.dumps(analyze(a.input,a.out,tuple(v.strip() for v in a.studies.split(",") if v.strip())),indent=2))
if __name__=="__main__": main()
