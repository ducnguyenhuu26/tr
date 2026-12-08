import csv
import torch
from credit_coordination.experiments import make_jobs,run_id,schedule_jobs,execute_job

def _config():
    return {"protocol":"smoke","dataset":"synthetic","smoke_examples":40,"methods":["ranking_ffa"],"depths":[2],"seeds":[11,12],"epochs":1,"width":4,"batch_size":8,"lr":.001,"diagnostic_per_class":1,"initial_goodness_target":4.}

def _jobs(cfg):
    jobs=make_jobs(cfg)
    for j in jobs: j["run_id"]=run_id(j,"fixed-test-source",cfg)
    return jobs

def test_sequential_and_parallel_cpu_workers_are_seed_reproducible(tmp_path):
    torch.set_num_threads(1); cfg=_config(); jobs=_jobs(cfg)
    seq=tmp_path/"seq"; par=tmp_path/"par"
    assert [s["status"] for s in schedule_jobs(jobs,cfg,None,seq,["cpu"])]==["ok","ok"]
    assert [s["status"] for s in schedule_jobs(jobs,cfg,None,par,["cpu","cpu"])]==["ok","ok"]
    for job in jobs:
        a=torch.load(seq/"runs"/job["run_id"] / "checkpoint.pt",map_location="cpu",weights_only=False)
        b=torch.load(par/"runs"/job["run_id"] / "checkpoint.pt",map_location="cpu",weights_only=False)
        assert all(torch.equal(a["model"][k],b["model"][k]) for k in a["model"])
        assert [(r["epoch"],r["train_loss"],r["val_loss"],r["val_acc"]) for r in a["rows"]]==[(r["epoch"],r["train_loss"],r["val_loss"],r["val_acc"]) for r in b["rows"]]
        assert (seq/"runs"/job["run_id"] / "diagnostic_samples.json").read_bytes()==(par/"runs"/job["run_id"] / "diagnostic_samples.json").read_bytes()
    # Verified complete jobs are skipped on resume, retaining their checkpoints and metrics.
    before=(par/"runs"/jobs[0]["run_id"] / "training.csv").read_bytes()
    resumed=schedule_jobs(jobs,cfg,None,par,["cpu","cpu"],resume=True)
    assert [s["status"] for s in resumed]==["ok","ok"]
    assert before==(par/"runs"/jobs[0]["run_id"] / "training.csv").read_bytes()

def test_interrupted_epoch_boundary_resume_matches_uninterrupted(tmp_path):
    torch.set_num_threads(1)
    cfg={**_config(),"seeds":[3],"epochs":2,"smoke_examples":20}
    job=_jobs(cfg)[0]; job["run_id"]="resume"
    out=tmp_path/"resumed"
    first=execute_job(job,cfg,None,out,"cpu",max_hours=.0001)
    assert first["status"]=="pending_budget" and first["completed_epochs"]==1
    second=execute_job(job,cfg,None,out,"cpu",resume=True)
    assert second["status"]=="ok" and second["completed_epochs"]==2
    complete=tmp_path/"complete"; job2=dict(job,run_id="complete")
    assert execute_job(job2,cfg,None,complete,"cpu")["status"]=="ok"
    a=torch.load(out/"runs"/"resume"/"checkpoint.pt",map_location="cpu",weights_only=False)
    b=torch.load(complete/"runs"/"complete"/"checkpoint.pt",map_location="cpu",weights_only=False)
    assert all(torch.equal(a["model"][k],b["model"][k]) for k in a["model"])
    with (out/"runs"/"resume"/"training.csv").open(newline="") as f: epochs=[int(r["epoch"]) for r in csv.DictReader(f)]
    assert epochs==[0,1,2]

def test_execution_paths_do_not_change_job_identity():
    cfg=_config(); job=_jobs(cfg)[0]
    other={**job,"device":"cuda:1","data_root":"/different/input","out":"/different/output"}
    from credit_coordination.experiments import run_id
    assert run_id(job,"source",cfg)==run_id(other,"source",{**cfg,"device":"cuda:1","data_root":"/different/input"})
