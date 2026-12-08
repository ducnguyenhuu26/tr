from __future__ import annotations
import argparse,csv,json,zipfile,math,hashlib
from pathlib import Path
import numpy as np

def read_rows(root,name):
    rows=[]
    for p in Path(root).rglob(name):
        if "report" in p.parts: continue
        with p.open(newline="") as f: rows.extend(csv.DictReader(f))
    return rows
def report(input_dir,out_dir):
    src=Path(input_dir); out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    training=read_rows(src,"training.csv"); credit=read_rows(src,"credit.csv"); layers=read_rows(src,"layer.csv")
    steps=read_rows(src,"steps.csv"); interventions=read_rows(src,"interventions.csv")
    for name,rows in (("training.csv",training),("credit.csv",credit),("layer.csv",layers),("steps.csv",steps),("interventions.csv",interventions)):
        if rows:
            with (out/name).open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    statuses=[]
    for p in src.rglob("status.json"):
        if "report" in p.parts: continue
        try: statuses.append(json.loads(p.read_text()))
        except Exception: pass
    (out/"run_status.json").write_text(json.dumps(statuses,indent=2))
    # Seed is the replication unit: first average repeated checkpoints in a run.
    run_meta={}
    for p in src.rglob("config_resolved.json"):
        if "report" in p.parts: continue
        try: run_meta[p.parent.name]=json.loads(p.read_text())
        except Exception: pass
    statuses_by_run={s.get("run_id"):s for s in statuses if s.get("run_id")}
    def is_complete(rid):
        meta=run_meta.get(rid,{}); state=statuses_by_run.get(rid,{})
        try: return state.get("status")=="ok" and int(state.get("completed_epochs",-1))>=int(meta["epochs"])
        except (KeyError,TypeError,ValueError): return False
    def number(v):
        try:
            q=float(v)
            return q if math.isfinite(q) else None
        except (TypeError,ValueError): return None
    run_values={}
    def base_key(meta):
        exp_id=meta.get("experiment_config_id")
        if exp_id is None:
            exp_id=hashlib.sha256(json.dumps({k:meta.get(k) for k in ("protocol","dataset","method","depth","width","epochs","batch_size","lr","base_lr","threshold","lr_scaling","experiment_config")},sort_keys=True,default=str).encode()).hexdigest()[:16]
        return (exp_id,meta.get("protocol"),meta.get("dataset"),meta.get("method"),meta.get("depth"),meta.get("width"),meta.get("epochs"),meta.get("batch_size"),meta.get("lr"),meta.get("base_lr"),meta.get("threshold"),meta.get("lr_scaling","fixed"))
    def add_run_values(rows,metrics,condition_fn):
        for rid in {r.get("run_id") for r in rows}:
            if not is_complete(rid): continue
            rr=[r for r in rows if r.get("run_id")==rid]; meta=run_meta.get(rid,{})
            if meta.get("seed") is None: continue
            base=base_key(meta)
            for condition,subset in condition_fn(rr):
                for metric in metrics:
                    vals=[number(r.get(metric)) for r in subset]; vals=[v for v in vals if v is not None]
                    if vals: run_values.setdefault((base,condition,metric),{})[rid]=(meta.get("seed"),float(np.mean(vals)),len(vals))
    def step_conditions(rows):
        groups={}
        for row in rows:
            condition=f"{row.get('direction')}@alpha_mult={float(row.get('alpha_multiplier',0)):g}"
            groups.setdefault(condition,[]).append(row)
        return list(groups.items())
    def intervention_conditions(rows):
        groups={}
        for row in rows: groups.setdefault(row.get("treatment"),[]).append(row)
        return list(groups.items())
    add_run_values(credit,("CUE","D","O","B","Q","V","X","ELC","ELC_per_layer"),lambda rr:[("credit_checkpoints",rr)])
    for rid in {r.get("run_id") for r in training}:
        if not is_complete(rid): continue
        rr=[r for r in training if r.get("run_id")==rid]
        meta=run_meta.get(rid,{})
        if not rr or meta.get("seed") is None: continue
        final=[max(rr,key=lambda r:int(r.get("epoch",-1)))]
        base=base_key(meta)
        for metric in ("val_acc","val_loss"):
            value=number(final[0].get(metric))
            if value is not None: run_values.setdefault((base,"final_validation",metric),{})[rid]=(meta.get("seed"),value,1)
    add_run_values(steps,("actual_reduction","predicted_reduction","curvature"),step_conditions)
    add_run_values(interventions,("CUE","D","O","B","Q","V","X"),intervention_conditions)
    seed_rows=[]; bootstrap_rng=np.random.default_rng(20261208)
    for ((exp_id,protocol,dataset,method,depth,width,epochs,batch_size,lr,base_lr,threshold,scaling),condition,metric),per_run in sorted(run_values.items(),key=str):
        # Duplicate completed runs with the same seed are one statistical unit.
        by_seed={}
        for seed,value,count in per_run.values(): by_seed.setdefault(seed,[]).append((value,count))
        observations=sorted(((seed,float(np.mean([v for v,_ in vals])),sum(c for _,c in vals)) for seed,vals in by_seed.items()),key=lambda v:str(v[0]))
        values=np.asarray([v for _,v,_ in observations],dtype=float); n=len(values)
        boot=np.asarray([bootstrap_rng.choice(values,size=n,replace=True).mean() for _ in range(2000)]) if n>1 else np.asarray([])
        seed_rows.append({"experiment_config_id":exp_id,"protocol":protocol,"dataset":dataset,"method":method,"depth":depth,"width":width,"epochs":epochs,"batch_size":batch_size,"lr":lr,"base_lr":base_lr,"threshold":threshold,"lr_scaling":scaling,"condition":condition,"metric":metric,"n_seeds":n,"seed_ids":json.dumps([s for s,_,_ in observations]),"mean":float(values.mean()) if n else None,"std":float(values.std(ddof=1)) if n>1 else None,"bootstrap_95_low":float(np.quantile(boot,.025)) if n>1 else None,"bootstrap_95_high":float(np.quantile(boot,.975)) if n>1 else None,"observations_before_seed_aggregation":sum(count for _,_,count in observations)})
    if seed_rows:
        with (out/"seed_statistics.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(seed_rows[0])); w.writeheader(); w.writerows(seed_rows)
    plots=[]
    try:
        import matplotlib.pyplot as plt
        if credit:
            fig,axs=plt.subplots(1,2,figsize=(10,4)); methods={}
            for r in credit:
                key=(r.get("run_id"),int(r["epoch"])); methods.setdefault(key[0],[]).append((int(r["epoch"]),number(r.get("B_over_O")),number(r.get("Q_over_O")),number(r.get("V_over_O")),number(r.get("X_over_O"))))
            for rid,rs in methods.items():
                rs.sort(); axs[0].plot([r[0] for r in rs],[np.nan if r[2] is None else r[2] for r in rs],alpha=.65,label=rid[:8]); axs[1].plot([r[0] for r in rs],[np.nan if r[3] is None else r[3] for r in rs],alpha=.65,label=rid[:8])
            axs[0].set(title="Q/O by epoch",xlabel="Epoch",ylabel="Q/O"); axs[1].set(title="Signed V/O by epoch",xlabel="Epoch",ylabel="V/O")
            for ax in axs: ax.legend(fontsize=6)
            fig.tight_layout();
            for ext in ("pdf","svg","png"):
                p=out/f"credit_balance.{ext}"; fig.savefig(p,dpi=180); plots.append(str(p))
            plt.close(fig)
        if training:
            fig,ax=plt.subplots()
            for r in training:
                value=number(r.get("val_acc"))
                if value is not None: ax.plot([int(r["epoch"])],[value],"o",alpha=.7)
            ax.set(title="Full validation accuracy",xlabel="Epoch",ylabel="Accuracy"); fig.tight_layout()
            for ext in ("pdf","svg","png"):
                p=out/f"validation_loss.{ext}"; fig.savefig(p,dpi=180); plots.append(str(p))
            plt.close(fig)
    except ImportError: pass
    (out/"summary.md").write_text("# Credit coordination run summary\n\n"+f"- Runs with status records: {len(statuses)}\n- Training observations: {len(training)}\n- Credit diagnostic observations: {len(credit)}\n- Layer diagnostic observations: {len(layers)}\n- Matched-step observations: {len(steps)}\n- Metric-intervention observations: {len(interventions)}\n- Seed-level summary groups: {len(seed_rows)}\n- Failed/OOM/pending statuses: {sum(s.get('status')!='ok' for s in statuses)}\n\n`seed_statistics.csv` selects final validation metrics, averages repeated diagnostics/steps within each run and condition, then bootstraps over run-level seed units. It reports seed and raw observation counts separately. Missing diagnostic values remain missing.\n")
    return {"runs":len(statuses),"training_rows":len(training),"credit_rows":len(credit),"layer_rows":len(layers),"step_rows":len(steps),"intervention_rows":len(interventions),"seed_statistics_rows":len(seed_rows),"plots":plots,"out":str(out)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",required=True); ap.add_argument("--out",required=True); ap.add_argument("--archive",action="store_true"); ap.add_argument("--campaign"); a=ap.parse_args()
    r=report(a.input,a.out)
    if a.archive:
        z=Path(a.out).parent/("credit_results_"+(a.campaign or Path(a.out).parent.name)+".zip")
        with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as f:
            src=Path(a.input).resolve(); report_dir=Path(a.out).resolve(); archive=z.resolve()
            for p in src.rglob("*"):
                if not p.is_file() or p.resolve()==archive: continue
                try: p.resolve().relative_to(report_dir)
                except ValueError: pass
                else: continue
                f.write(p,p.relative_to(src))
        r["archive"]=str(z)
    print(json.dumps(r,indent=2))
if __name__=="__main__": main()

