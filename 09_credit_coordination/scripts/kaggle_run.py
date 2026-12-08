"""Kaggle orchestration helper. Code/data inputs are read-only; results live in working."""
from __future__ import annotations
import argparse,shutil,subprocess,sys,zipfile
from pathlib import Path
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--zip",required=True); ap.add_argument("--profile",choices=("smoke","gpu_smoke","pilot","paper_core"),default="smoke"); ap.add_argument("--data-root"); ap.add_argument("--out",default="/kaggle/working/credit_results"); ap.add_argument("--max-hours",type=float); ap.add_argument("--resume",action="store_true"); ap.add_argument("--seeds"); ap.add_argument("--depths"); a=ap.parse_args()
    root=Path("/kaggle/working/credit-coordination"); out=Path(a.out); root.mkdir(parents=True,exist_ok=True); out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.zip) as z: z.extractall(root)
    package=root/"09_credit_coordination"
    if not (package/"credit_coordination").is_dir(): raise SystemExit("Attached ZIP has no 09_credit_coordination package root")
    print(subprocess.check_output([sys.executable,"-c","import torch,torchvision,shutil,sys;print({'python':sys.version,'torch':torch.__version__,'torchvision':torchvision.__version__,'cuda':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'disk':shutil.disk_usage('/kaggle/working')})"],text=True))
    req=package/"requirements-extra.txt"
    subprocess.run([sys.executable,"-m","pip","install","-r",str(req)],check=True)
    subprocess.run([sys.executable,"-m","pytest","-q","tests"],cwd=package,check=True)
    subprocess.run([sys.executable,"-m","credit_coordination.verification","--device","cpu","--dtype","float64","--out",str(out/"verification")],cwd=package,check=True)
    config=package/"configs"/(a.profile+".json"); plan=subprocess.run([sys.executable,"-m","credit_coordination.experiments","plan","--config",str(config),"--out",str(out)],cwd=package,check=True)
    cmd=[sys.executable,"-m","credit_coordination.experiments","run","--config",str(config),"--out",str(out),"--device","cuda"]
    if a.data_root: cmd += ["--data-root",a.data_root]
    if a.max_hours is not None: cmd += ["--max-hours",str(a.max_hours)]
    if a.resume: cmd += ["--resume"]
    if a.seeds: cmd += ["--seeds",a.seeds]
    if a.depths: cmd += ["--depths",a.depths]
    subprocess.run(cmd,cwd=package,check=True)
    subprocess.run([sys.executable,"-m","credit_coordination.reporting","--input",str(out),"--out",str(out/"report"),"--archive"],cwd=package,check=True)
if __name__=="__main__": main()

