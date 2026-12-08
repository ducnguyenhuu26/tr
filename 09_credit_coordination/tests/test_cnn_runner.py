import csv
import torch
from credit_coordination.cnn_runner import run
from credit_coordination.experiments import make_jobs,load_config,execute_job,schedule_jobs
from credit_coordination.diagnostics import grouped_cnn_diagnostics,goodness_gram
from credit_coordination.cnn_v2 import RankingCNN
import torch.nn.functional as F

def test_cnn_runner_updates_and_resumes(tmp_path):
    torch.set_num_threads(1)
    cfg={"protocol":"smoke","dataset":"synthetic","classes":3,"examples":12,"seed":3,"architecture":"cnn3","width_multiplier":.125,"method":"ranking_ffa","batch_size":4,"lr":.001,"epochs":1}
    result=run(cfg,tmp_path)
    assert result["status"]=="ok" and not result["official_test_evaluated"]
    saved=torch.load(tmp_path/"checkpoint.pt",map_location="cpu",weights_only=False)
    assert saved["epoch"]==1 and saved["optimizer"]["param_groups"]
    assert run(cfg,tmp_path,resume=True)["status"]=="ok"
    with (tmp_path/"training.csv").open(newline="") as f: rows=list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in rows]==[0,1] and int(rows[-1]["validation_examples"])==3

def test_common_experiment_job_dispatches_registered_cnn(tmp_path):
    cfg={"protocol":"smoke","dataset":"synthetic","classes":3,"examples":12,"seed":3,"architecture":"cnn3","width_multiplier":.125,"methods":["ranking_ffa"],"depths":[3],"seeds":[3],"epochs":1,"width":8,"batch_size":4,"lr":.001}
    job=make_jobs(cfg)[0]
    assert job["architecture"]=="cnn3"
    job["run_id"]="cnn-integration-test"
    status=execute_job(job,cfg,None,tmp_path,"cpu")
    assert status["status"]=="ok" and (tmp_path/"runs"/job["run_id"] / "checkpoint.pt").is_file()
    from credit_coordination.reporting import report
    summary=report(tmp_path,tmp_path/"report")
    assert summary["seed_statistics_rows"]>0

def test_two_cpu_device_workers_claim_and_finish_jobs(tmp_path):
    torch.set_num_threads(1)
    cfg={"protocol":"smoke","dataset":"synthetic","classes":3,"examples":12,"architecture":"cnn3","width_multiplier":.0625,"methods":["ranking_ffa"],"depths":[3],"seeds":[4,5],"epochs":1,"width":8,"batch_size":4,"lr":.001,"diagnostic_per_class":1}
    jobs=make_jobs(cfg)
    for i,job in enumerate(jobs): job["run_id"]=f"parallel-{i}"
    statuses=schedule_jobs(jobs,cfg,None,tmp_path,["cpu","cpu"])
    assert [s["status"] for s in statuses]==["ok","ok"]
    assert all(not (tmp_path/"runs"/job["run_id"] / "worker.lock").exists() for job in jobs)

def test_grouped_cnn12_horizons_emit_executed_metrics_and_gradient_reach(tmp_path):
    torch.set_num_threads(1)
    x=torch.randn(2,3,8,8); y=torch.tensor([0,1]); n=torch.tensor([1,0])
    for h in (1,2,3,4,6,12):
        cfg={"protocol":"smoke","dataset":"synthetic","classes":2,"examples":6,"seed":2,"architecture":"cnn12","width_multiplier":.0625,"method":"ranking_ffa","batch_size":2,"lr":.001,"epochs":1,"horizon":h,"diagnostic_per_class":1,"diagnostic_probe_batches":1,"goodness_gram_pairs":1}
        result=run(cfg,tmp_path/f"h{h}")
        assert result["status"]=="ok"
        with (tmp_path/f"h{h}"/"credit.csv").open(newline="") as f: rows=list(csv.DictReader(f))
        probe=next(r for r in rows if r["epoch"]=="1" and r["diag_batch_id"]=="probe_0")
        assert probe["CUE"] and probe["ELC"] and probe["gradient_kind"]=="executed_grouped_local"
        if h==1: assert probe["B"] and probe["balance_error_scaled"]
        else: assert probe["B"]=="" and "not asserted" in probe["balance_reason"]
        model=RankingCNN("cnn12",classes=2,width_multiplier=.0625).eval()
        # Reach is tested from the actual last local loss in a group; a block before the
        # group boundary has no path, while earlier blocks inside the group do.
        if h>1:
            group_start=0; group_end=h-1
            outputs=model.forward_chain(x,y,horizon=h)
            target=F.softplus(-model.goodness(outputs[group_end])).mean()
            grad=torch.autograd.grad(target,model.block_parameters(group_start),allow_unused=True)
            assert any(g is not None and torch.count_nonzero(g) for g in grad)
    assert len({1,2,3,4,6,12})==6

def test_batched_goodness_gram_matches_scalar_reference():
    torch.set_num_threads(1)
    model=torch.nn.Linear(3,2,bias=False); x=torch.randn(4,3); score=model(x).square().sum(1)
    fast=goodness_gram(score,[model.weight],retain_graph=True,chunk_size=2)
    rows=[]
    for i in range(score.numel()): rows.append(torch.autograd.grad(score[i],model.weight,retain_graph=i+1<score.numel())[0].flatten().double())
    gram=torch.stack(rows)@torch.stack(rows).T; vals=torch.linalg.eigvalsh(gram)
    assert torch.allclose(torch.tensor(fast["eigenvalues"],dtype=torch.float64),vals,atol=1e-10,rtol=1e-10)

def test_spectral_endpoints_log_actual_update_spectrum_and_alignment():
    from credit_coordination.spectral_v2 import spectral_optimizer_step
    torch.set_num_threads(1)
    for rho in (0.,1.):
        model=torch.nn.Conv2d(2,3,3,bias=True); opt=torch.optim.SGD(model.parameters(),lr=.1)
        model.weight.grad=torch.randn_like(model.weight); model.bias.grad=torch.randn_like(model.bias)
        task_grad=torch.randn_like(model.weight); old=model.weight.detach().clone(); old_bias=model.bias.detach().clone(); grad_bias=model.bias.grad.detach().clone()
        expected_raw=model.weight.grad.detach().clone(); raw_delta=-.1*expected_raw
        logs=spectral_optimizer_step(opt,model.parameters(),rho,[task_grad],collect=True)
        assert len(logs)==1 and abs(logs[0]["raw_norm"]-logs[0]["applied_norm"])<1e-5
        assert logs[0]["update_match_abs_error"]<1e-6 and "applied_task_alignment" in logs[0]
        assert "participation_rank" in logs[0]["raw_spectrum"] and "numerical_rank" in logs[0]["applied_spectrum"]
        assert torch.allclose(model.bias.detach(),old_bias-.1*grad_bias,atol=1e-6,rtol=1e-6)
        if rho==0: assert torch.allclose(model.weight-old,raw_delta,atol=1e-6,rtol=1e-6)

def test_e4_four_spectral_conditions_persist_raw_and_applied_metrics(tmp_path):
    torch.set_num_threads(1)
    for horizon in (1,3):
        for rho in (0.,1.):
            cfg={"protocol":"smoke","dataset":"synthetic","classes":2,"examples":6,"seed":7,"architecture":"cnn3","width_multiplier":.0625,"method":"ranking_ffa","batch_size":2,"lr":.001,"epochs":1,"horizon":horizon,"spectral_rho":rho,"spectral_diagnostics":True,"spectral_diagnostic_epochs":[1],"diagnostic_per_class":1,"diagnostic_probe_batches":1}
            out=tmp_path/f"h{horizon}_rho{rho}"
            assert run(cfg,out)["status"]=="ok"
            with (out/"spectral.csv").open(newline="") as f: rows=list(csv.DictReader(f))
            assert rows and all(float(r["norm_relative_error"])<=float(r["norm_relative_tolerance"]) for r in rows)
            assert all(float(r["update_match_abs_error"])<1e-6 for r in rows)
            with (out/"layer.csv").open(newline="") as f: layer_rows=list(csv.DictReader(f))
            assert layer_rows and any(r.get("error_effective_rank") for r in layer_rows)

def test_seed_free_statistics_group_complete_matching_scientific_configs(tmp_path):
    import json
    from credit_coordination.reporting import report
    root=tmp_path/"inputs"; (root/"runs").mkdir(parents=True)
    specs=[(0,1,0.),(1,1,0.),(2,2,0.),(3,1,1.)]
    for seed,horizon,rho in specs:
        rid=f"r{seed}"; rd=root/"runs"/rid; rd.mkdir()
        cfg={"run_id":rid,"protocol":"theory_aligned","dataset":"cifar10","method":"ranking_ffa","architecture":"cnn3","physical_block_count":3,"width":128,"width_multiplier":1.,"horizon":horizon,"spectral_rho":rho,"objective":"ranking loss","optimizer":"SGD","lr":.001,"epochs":2,"batch_size":128,"seed":seed,"data_split":"90/10","source_commit":"src"}
        (rd/"config_resolved.json").write_text(json.dumps(cfg))
        (rd/"status.json").write_text(json.dumps({"run_id":rid,"status":"ok","completed_epochs":2}))
        with (rd/"training.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["run_id","epoch","val_acc","val_loss"]); w.writeheader(); w.writerow({"run_id":rid,"epoch":2,"val_acc":.5+seed*.01,"val_loss":1.})
    result=report(root,tmp_path/"report")
    with (tmp_path/"report"/"seed_statistics.csv").open(newline="") as f: rows=list(csv.DictReader(f))
    finals=[r for r in rows if r["metric"]=="val_acc"]
    assert len(finals)==3
    same=next(r for r in finals if r["horizon"]=="1" and r["spectral_rho"]=="0.0")
    assert int(same["n_seeds"])==2 and same["seed_ids"]=="[0, 1]"
    assert {(int(r["horizon"]),float(r["spectral_rho"])) for r in finals}=={(1,0.),(2,0.),(1,1.)}
