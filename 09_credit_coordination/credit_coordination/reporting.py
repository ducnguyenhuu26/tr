from __future__ import annotations
import argparse,csv,json,zipfile
from pathlib import Path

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
    plots=[]
    try:
        import matplotlib.pyplot as plt
        if credit:
            fig,axs=plt.subplots(1,2,figsize=(10,4)); methods={}
            for r in credit:
                key=(r.get("run_id"),int(r["epoch"])); methods.setdefault(key[0],[]).append((int(r["epoch"]),float(r["B_over_O"] or 0),float(r["Q_over_O"] or 0),float(r["V_over_O"] or 0),float(r["X_over_O"] or 0)))
            for rid,rs in methods.items():
                rs.sort(); axs[0].plot([r[0] for r in rs],[r[2] for r in rs],alpha=.65,label=rid[:8]); axs[1].plot([r[0] for r in rs],[r[3] for r in rs],alpha=.65,label=rid[:8])
            axs[0].set(title="Q/O by epoch",xlabel="Epoch",ylabel="Q/O"); axs[1].set(title="Signed V/O by epoch",xlabel="Epoch",ylabel="V/O")
            for ax in axs: ax.legend(fontsize=6)
            fig.tight_layout();
            for ext in ("pdf","svg","png"):
                p=out/f"credit_balance.{ext}"; fig.savefig(p,dpi=180); plots.append(str(p))
            plt.close(fig)
        if training:
            fig,ax=plt.subplots()
            for r in training: ax.plot([int(r["epoch"])],[float(r["val_loss"])],"o",alpha=.7)
            ax.set(title="Validation task loss observations",xlabel="Epoch",ylabel="Pair-ranking loss"); fig.tight_layout()
            for ext in ("pdf","svg","png"):
                p=out/f"validation_loss.{ext}"; fig.savefig(p,dpi=180); plots.append(str(p))
            plt.close(fig)
    except ImportError: pass
    (out/"summary.md").write_text("# Credit coordination run summary\n\n"+f"- Runs with status records: {len(statuses)}\n- Training observations: {len(training)}\n- Credit diagnostic observations: {len(credit)}\n- Layer diagnostic observations: {len(layers)}\n- Failed/OOM/pending statuses: {sum(s.get('status')!='ok' for s in statuses)}\n\nDiagnostic CSVs retain raw values. Seed-level inference and publication claims require the completed campaign; this compact report does not treat rows, layers or epochs as independent samples.\n\n## Unsupported report families\n\nMatched-norm step/HVP curves, spectral/locality interventions, native CNN/ResNet comparison, and held-out-seed association analyses are not emitted because those adapters are not implemented.\n")
    return {"runs":len(statuses),"training_rows":len(training),"credit_rows":len(credit),"layer_rows":len(layers),"plots":plots,"out":str(out)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",required=True); ap.add_argument("--out",required=True); ap.add_argument("--archive",action="store_true"); a=ap.parse_args()
    r=report(a.input,a.out)
    if a.archive:
        z=Path(a.out).parent/("credit_results_"+Path(a.out).parent.name+".zip")
        with zipfile.ZipFile(z,"w",zipfile.ZIP_DEFLATED) as f:
            for p in Path(a.out).rglob("*"):
                if p.is_file(): f.write(p,p.relative_to(a.out))
        r["archive"]=str(z)
    print(json.dumps(r,indent=2))
if __name__=="__main__": main()

