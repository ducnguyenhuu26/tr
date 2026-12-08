from __future__ import annotations
import argparse,csv,json,zipfile,math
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
    for name,rows in (("training.csv",training),("credit.csv",credit),("layer.csv",layers)):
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
    def number(v):
        try:
            q=float(v)
            return q if math.isfinite(q) else None
        except (TypeError,ValueError): return None
    run_values={}
    for rid in {r.get("run_id") for r in credit}:
        rr=[r for r in credit if r.get("run_id")==rid]
        meta=run_meta.get(rid,{})
        key=(meta.get("method"),meta.get("depth"),meta.get("lr_scaling","fixed"))
        for metric in ("CUE","D","O","B","Q","V","X","ELC","ELC_per_layer"):
            vals=[number(r.get(metric)) for r in rr]
            vals=[v for v in vals if v is not None]
            if vals: run_values.setdefault((key,metric),[]).append((meta.get("seed"),float(np.mean(vals))))
    seed_rows=[]; bootstrap_rng=np.random.default_rng(20261208)
    for ((method,depth,scaling),metric),observations in sorted(run_values.items(),key=str):
        values=np.asarray([v for _,v in observations],dtype=float); n=len(values)
        boot=np.asarray([bootstrap_rng.choice(values,size=n,replace=True).mean() for _ in range(2000)]) if n else np.asarray([])
        seed_rows.append({"method":method,"depth":depth,"lr_scaling":scaling,"metric":metric,"n_seeds":n,"seed_ids":json.dumps([s for s,_ in observations]),"mean":float(values.mean()) if n else None,"std":float(values.std(ddof=1)) if n>1 else None,"bootstrap_95_low":float(np.quantile(boot,.025)) if n else None,"bootstrap_95_high":float(np.quantile(boot,.975)) if n else None,"observations_before_seed_aggregation":sum(1 for r in credit if run_meta.get(r.get("run_id"),{}).get("method")==method and run_meta.get(r.get("run_id"),{}).get("depth")==depth and r.get(metric) not in (None,""))})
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
    (out/"summary.md").write_text("# Credit coordination run summary\n\n"+f"- Runs with status records: {len(statuses)}\n- Training observations: {len(training)}\n- Credit diagnostic observations: {len(credit)}\n- Layer diagnostic observations: {len(layers)}\n- Seed-level summary groups: {len(seed_rows)}\n- Failed/OOM/pending statuses: {sum(s.get('status')!='ok' for s in statuses)}\n\n`seed_statistics.csv` aggregates checkpoints within each run, then bootstraps across training seeds. It reports seed and raw observation counts separately. Missing diagnostic values remain missing.\n")
    return {"runs":len(statuses),"training_rows":len(training),"credit_rows":len(credit),"layer_rows":len(layers),"seed_statistics_rows":len(seed_rows),"plots":plots,"out":str(out)}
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

