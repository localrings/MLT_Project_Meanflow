"""Run preflight, the balanced 18-job queue, and shared evaluations."""
import argparse
import gc
import math
import os
import platform
import subprocess
import sys
import time
import traceback

from core import *
import evaluation as ev
from setup_model import REV
from precision_profile import amp, MICRO

def name(job):
    return '%s_%s_seed%d'%job

def preflight(teacher,data):
    g=rng(112)
    z=torch.randn(2,3,32,32,generator=g).cuda()
    t=torch.tensor([.44,.64],device='cuda');r=t-.28
    student=Student(teacher,0)
    report={}
    for endpoint in (0.,1.):
        tt=torch.full_like(t,endpoint)
        with torch.no_grad():
            v=velocity(teacher,z,tt)
            assert torch.isfinite(v).all()
            torch.testing.assert_close(student(z,tt,tt),v,atol=1e-6,rtol=1e-6)
            torch.testing.assert_close(residual(student,teacher,z,tt,tt,'EMD'),
                                       residual(student,teacher,z,tt,tt,'LMD'),atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(student(z,r,t),velocity(teacher,z,t))
    # Verify nonzero gradient of the zero-contribution duration adapter at initialization.
    student(z,r,t).square().mean().backward()
    assert student.interval.weight.grad.norm().item()>0
    student.zero_grad(set_to_none=True)
    # Perturb only the disposable checker so that the r derivative is nontrivial.
    with torch.no_grad():student.interval.weight.normal_(std=.02)
    for ident in ('EMD','LMD'):
        vec=(velocity(teacher,z,t),torch.zeros_like(r),torch.ones_like(t)) if ident=='EMD' else (
            torch.zeros_like(z),torch.ones_like(r),torch.zeros_like(t))
        args=(z,r,t)
        with torch.no_grad():
            _,du=torch.func.jvp(student,args,vec)
            errors=[]
            for h in ((.0005,.0002,.0001) if ident=='EMD' else (.01,.005,.002,.001)):
                fd=(student(*(a+h*b for a,b in zip(args,vec)))-student(*(a-h*b for a,b in zip(args,vec))))/(2*h)
                errors.append(((fd-du).norm()/du.norm().clamp_min(1e-8)).item())
            if min(errors)>.08:raise RuntimeError(f'{ident} directional derivative mismatch: {errors}')
            report[ident+'_fd_relative_errors']=errors
    end=z-wide(t-r)*student(z,r,t)
    spatial=torch.autograd.grad(velocity(teacher,end,r).square().mean(),student.interval.weight)[0].norm().item()
    assert math.isfinite(spatial) and spatial>0
    assert not any(p.requires_grad for p in teacher.parameters())
    report['teacher_input_gradient_norm']=spatial
    for ident in ('EMD','LMD'):
        student.zero_grad(set_to_none=True)
        residual(student,teacher,z,r,t,ident).square().mean().backward()
        full=student.interval.weight.grad.clone()
        student.zero_grad(set_to_none=True)
        for j in range(len(z)):
            part=residual(student,teacher,z[j:j+1],r[j:j+1],t[j:j+1],ident)
            (part.square().mean()/len(z)).backward()
        ratio=((student.interval.weight.grad-full).norm()/full.norm().clamp_min(1e-10)).item()
        if not ratio<.005:raise RuntimeError(f'{ident} accumulation mismatch: {ratio}')
        report[ident+'_accumulation_relative_error']=ratio
    del student,end
    gc.collect();torch.cuda.empty_cache()
    for micro in (16,8,4,2,1):
        try:
            profiles={}
            for ident in ('EMD','LMD'):
                student=Student(teacher,0)
                opt=torch.optim.Adam(student.parameters(),lr=1e-4)
                batch=draw(data,rng(124),'uniform',micro)
                torch.cuda.reset_peak_memory_stats()
                start=clock()
                loss=residual(student,teacher,*batch,ident).square().mean()
                loss.backward()
                assert torch.isfinite(loss) and torch.isfinite(student.interval.weight.grad).all()
                opt.step()
                profiles[ident]=dict(seconds_per_micro=clock()-start,
                    peak_GiB=torch.cuda.max_memory_allocated()/2**30,loss=loss.item())
                if ident=='LMD':
                    path=BIG/'resume_smoke.pt'
                    gen=rng(882)
                    save(path,dict(student=student.state_dict(),optimizer=opt.state_dict(),rng=gen.get_state(),step=1))
                    probe=student(*batch).detach()
                    state=torch.load(path,map_location='cpu',weights_only=True)
                    student.load_state_dict(state['student'])
                    opt.load_state_dict(state['optimizer'])
                    restored=rng(0);restored.set_state(state['rng'])
                    torch.testing.assert_close(student(*batch),probe)
                    assert torch.equal(torch.rand(4,generator=gen),torch.rand(4,generator=restored))
                    assert state['step']==1 and all(st['step'].item()==1 for st in opt.state.values())
                    del probe,state
                    path.unlink()
                del loss,opt,student,batch
                gc.collect();torch.cuda.empty_cache()
            break
        except torch.OutOfMemoryError:
            report.setdefault('oom_micro',[]).append(micro)
            if micro==1:raise
            student=opt=loss=batch=None
            gc.collect();torch.cuda.empty_cache()
    else:raise RuntimeError('No common microbatch fit')
    report['profile']=profiles
    report['estimated_training_gpu_hours']=sum(p['seconds_per_micro'] for p in profiles.values())*(BATCH/micro)*NSTEP*9/3600
    dump(OUT/'gradient_checks.json',report)
    return micro

def prepare():
    OUT.mkdir(exist_ok=True)
    assert VOLUME.is_dir() and os.access(VOLUME,os.W_OK)
    cfgfile=OUT/'protocol.json'
    if cfgfile.exists():
        cfg=read(cfgfile)
        assert cfg['teacher_sha256']==sha(BIG/'teacher.pth')
        assert cfg['sources']=={p.name:sha(p) for p in HERE.glob('*.py')}
        return
    teacher=load_teacher()
    data=images()
    profile={i:read(OUT/f'profile_5k_{i}.json') for i in ('EMD','LMD')}
    precision='fp32'
    micro=preflight(teacher,data)
    assert micro==MICRO
    inc=ev.feature_net()
    torch.testing.assert_close(torch.tensor(ev.features(inc,normalize(data[:2]))).isfinite().all(),torch.tensor(True))
    ev.prepare_fid(inc)
    ev.prepare(teacher)
    ref=ev.reference()
    check=ev.map_mse(Student(teacher,0),dict(noise=ref['noise'][:16],oracle=ref['oracle'][:16]))
    assert math.isfinite(check)
    dump(cfgfile,dict(revision=REV,teacher_sha256=sha(BIG/'teacher.pth'),
        inception_sha256=sha(Path(torch.hub.get_dir())/'checkpoints/pt_inception-2015-12-05-6726825d.pth'),
        reference_sha256=sha(BIG/'reference_5k_128.pt'),fid_stats_sha256=sha(BIG/'real_stats.npz'),
        micro=micro,effective_batch=BATCH,steps=NSTEP,lr=.0001,seeds=[0,1,2],jobs=JOBS,
        optimizer='Adam defaults',precision=precision,eval_precision='fp32',student_dropout='eval',
        measured_seconds_per_update={i:v[precision]['seconds_per_update'] for i,v in profile.items()},
        velocity='negative official EMA output at 999*(1-t), exact endpoints',
        data='verified CIFAR-10 train; [-1,1]; paired random horizontal flips; sampling with replacement',
        evaluation='1-NFE coordinate Map MSE every 500; 1-NFE FID-5K only at 5000; no multistep or grid',
        checkpoint_every=1000,reference_samples=128,
        teacher_notes='Official solver starts at tau=.001; positional network accepts 0..999. Project integrates full [1,0].',
        parameter_count=sum(p.numel() for p in Student(teacher,0).parameters()),
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
        python=platform.python_version(),sources={p.name:sha(p) for p in HERE.glob('*.py')}))

def train(job,teacher,data,inc,real,ref,cfg):
    ident,s,seed=job
    out=OUT/name(job);out.mkdir(exist_ok=True)
    if (out/'done.json').exists():return
    cp=BIG/'budget10k_fp32'/name(job)/'latest.pt'
    checkpoints=[cp if k==NSTEP else cp.with_name(f'step_{k:05d}.pt') for k in range(1000,NSTEP+1,1000)]
    model=Student(teacher,seed)
    assert cfg['precision']=='fp32' and all(p.dtype==torch.float32 for p in model.parameters())
    opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'])
    gen=rng(19000+seed)
    step=0; history=[];train_time=eval_time=cp_time=0.
    protocol_sha=sha(OUT/'protocol.json')
    resume=next((p for p in reversed(checkpoints) if p.exists()),None)
    from_parent = resume is None
    if from_parent:
        resume=BIG/'budget5k_fp32'/name(job)/'latest.pt'
    if resume is not None:
        state=torch.load(resume,map_location='cpu',weights_only=True)
        expected=cfg['parents']['beta' if s.startswith('beta_') else 'base'] if from_parent else protocol_sha
        assert state['job']==job and state['protocol']==expected
        assert state['step']==5000 if from_parent else state['step']>=6000
        print(name(job),'restoring checkpoint step',state['step'],flush=True)
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        gen.set_state(state['rng']);torch.set_rng_state(state['global_cpu_rng'])
        torch.cuda.set_rng_state(state['global_cuda_rng'])
        step,history,train_time,eval_time,cp_time=[state[k] for k in ('step','history','train_time','eval_time','cp_time')]
        del state
    if from_parent:
        parent=HERE/('beta5k/results' if s.startswith('beta_') else 'results')
        saved=read(parent/name(job)/'history.json')
        assert [r['map_mse'] for r in saved]==[r['map_mse'] for r in history]
        history=saved
    torch.cuda.reset_peak_memory_stats()
    micro=cfg['micro']
    loss_sum=torch.zeros((),device='cuda')
    start=clock()
    for step in range(step+1,NSTEP+1):
        z,r,t=draw(data,gen,s,BATCH)
        opt.zero_grad(set_to_none=True)
        for zz,rr,tt in zip(z.split(micro),r.split(micro),t.split(micro)):
            with amp(False):
                err=residual(model,teacher,zz,rr,tt,ident)
                loss=err.float().square().mean()*(len(zz)/BATCH)
                if step==1:
                    assert err.dtype==torch.float32 and not torch.is_autocast_enabled('cuda')
            loss.backward()
            loss_sum+=loss.detach()
        opt.step()
        if step==5001:
            print(name(job),'completed update 5001',flush=True)
        if step==1:
            assert all(p.grad.dtype==torch.float32 for p in model.parameters() if p.grad is not None)
            print(name(job),'first Adam update complete: FP32 parameters, residual and gradients; autocast disabled',flush=True)
        if step%50==0:
            val=loss_sum.item()/50
            if not math.isfinite(val): raise FloatingPointError((job,step,val))
            print(name(job),step,'loss',val,flush=True);loss_sum.zero_()
        if step%500==0:
            train_time+=clock()-start
            start=clock()
            row=dict(step=step,images=step*BATCH,train_seconds=train_time,
                     gpu_hours=train_time/3600,loss_last50=val,map_mse=ev.map_mse(model,ref),
                     peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            history.append(row)
            dump(out/'history.json',history)
            eval_time+=clock()-start
            start=clock()
            if step%1000==0:
                save(checkpoints[step//1000-1],dict(job=job,protocol=protocol_sha,model=model.state_dict(),optimizer=opt.state_dict(),
                    rng=gen.get_state(),global_cpu_rng=torch.get_rng_state(),global_cuda_rng=torch.cuda.get_rng_state(),
                    step=step,history=history,train_time=train_time,eval_time=eval_time,cp_time=cp_time))
            cp_time+=clock()-start
            start=clock()
    start=clock();scores={}
    scores['1']=ev.quality(lambda x:ev.sample(model,x,1),inc,real,ref,5000,1,out/'images.png')
    assert scores['1']['fid_n']==5000
    history[-1]['fid5k']=scores['1']['fid']
    dump(out/'history.json',history)
    dump(out/'done.json',dict(identity=ident,sampler=s,seed=seed,updates=step,images=step*BATCH,
         quality=scores,train_seconds=train_time,seconds_per_update=train_time/step,
         train_gpu_hours=train_time/3600,eval_seconds=eval_time+clock()-start,
         checkpoint_seconds=cp_time,peak_GiB=torch.cuda.max_memory_allocated()/2**30))

def worker(number):
    cfg=read(OUT/'protocol.json');teacher=load_teacher()
    data=images();inc=ev.feature_net();real=ev.real_stats();ref=ev.reference()
    failures=[]
    for j,job in enumerate(JOBS):
        if (j+job[2])%2!=number:continue
        try:train(job,teacher,data,inc,real,ref,cfg)
        except Exception:
            msg=traceback.format_exc();print(msg,flush=True)
            dump(OUT/name(job)/'failure.json',dict(traceback=msg,job=job))
            failures.append(name(job))
        gc.collect();torch.cuda.empty_cache()
    if failures:raise RuntimeError(f'Failed units: {failures}')

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','worker','baseline'])
    p.add_argument('--gpu',type=int);a=p.parse_args();setup()
    if a.mode=='prepare':prepare()
    elif a.mode=='worker':worker(a.gpu)
    else:ev.baselines(load_teacher(),ev.feature_net(),ev.reference(),ev.real_stats())

if __name__=='__main__':
    main()
