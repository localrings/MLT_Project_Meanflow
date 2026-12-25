"""Paired full-gradient precision audit with the frozen official velocity field."""
import gc
import math
import statistics
import sys
import traceback
import torch
import core as c

MICRO=16
LIMITS=dict(jvp_relative=.1,gradient_relative=.1,min_cosine=.99,loss_relative=.05)

def amp(bf):
    return torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf,cache_enabled=False)

def measurements(st,teacher,batch,ident,bf):
    z,r,t=batch
    st.zero_grad(set_to_none=True)
    with amp(bf):
        v=c.velocity(teacher,z,t)
        vec=(v,torch.zeros_like(r),torch.ones_like(t)) if ident=='EMD' else (
            torch.zeros_like(z),torch.ones_like(r),torch.zeros_like(t))
        u,du=torch.func.jvp(st,(z,r,t),vec)
        d=c.wide(t-r)
        if ident=='EMD':
            err=u+d*du-v
            spatial_norm=None
        else:
            end=z-d*u
            vr=c.velocity(teacher,end,r)
            spatial=torch.autograd.grad(vr.float().square().mean(),st.interval.weight,retain_graph=True)[0]
            spatial_norm=float(spatial.norm())
            assert math.isfinite(spatial_norm) and spatial_norm>0
            err=u-d*du-vr
        loss=err.float().square().mean()
    loss.backward()
    grads=torch.cat([p.grad.detach().float().flatten() for p in st.parameters()])
    assert torch.isfinite(grads).all() and torch.isfinite(du).all() and torch.isfinite(loss)
    return du.detach().float(),grads,float(loss.detach()),spatial_norm

def timing(teacher,data,ident,bf):
    model=c.Student(teacher,11)
    opt=torch.optim.Adam(model.parameters(),lr=.0001)
    gen=c.rng(852)
    timings=[]; losses=[]
    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        start=c.clock()
        batch=c.draw(data,gen,'uniform',c.BATCH)
        opt.zero_grad(set_to_none=True)
        value=0.
        for z,r,t in zip(*(v.split(MICRO) for v in batch)):
            with amp(bf):
                loss=c.residual(model,teacher,z,r,t,ident).float().square().mean()*(MICRO/c.BATCH)
            loss.backward()
            value=value+loss.detach()
        opt.step()
        timings.append(c.clock()-start);losses.append(value.item())
    assert all(map(math.isfinite,losses))
    return dict(seconds_per_update=statistics.median(timings[1:]),timings=timings,
                peak_GiB=torch.cuda.max_memory_allocated()/2**30,losses=losses)

def main(ident):
    c.setup();teacher=c.load_teacher();data=c.images()
    st=c.Student(teacher,0)
    # Nonzero interval sensitivity away from the common initialization.
    with torch.no_grad():st.interval.weight.normal_(std=.02)
    gen=c.rng(219)
    z=torch.randn(4,3,32,32,generator=gen).cuda()
    r=torch.tensor([.08,.12,.25,.35],device='cuda')
    t=torch.tensor([.54,.61,.72,.83],device='cuda')
    batch=(z,r,t)
    a,g,l,sp=measurements(st,teacher,batch,ident,False)
    report=dict(identity=ident,limits=LIMITS,fp32_loss=l,spatial_gradient_fp32=sp,
                fp32_grad_norm=g.norm().item())
    try:
        b,h,m,sq=measurements(st,teacher,batch,ident,True)
        jerr=((a-b).norm()/a.norm().clamp_min(1e-12)).item()
        gerr=((g-h).norm()/g.norm().clamp_min(1e-12)).item()
        cos=(torch.dot(g,h)/(g.norm()*h.norm())).item()
        lerr=abs(m-l)/max(abs(l),1e-12)
        report.update(jvp_relative=jerr,gradient_relative=gerr,gradient_cosine=cos,
                      loss_relative=lerr,spatial_gradient_bf16=sq,
                      numerical_pass=jerr<=LIMITS['jvp_relative'] and gerr<=LIMITS['gradient_relative']
                      and cos>=LIMITS['min_cosine'] and lerr<=LIMITS['loss_relative'])
        del b,h
    except (RuntimeError,AssertionError):
        report.update(numerical_pass=False,bf16_error=traceback.format_exc())
    del a,g,st
    gc.collect();torch.cuda.empty_cache()
    report['fp32']=timing(teacher,data,ident,False)
    try:
        report['bf16']=timing(teacher,data,ident,True)
    except (RuntimeError,AssertionError):
        report.update(numerical_pass=False,bf16_timing_error=traceback.format_exc())
    c.dump(c.OUT/f'profile_5k_{ident}.json',report)
    print(report,flush=True)

if __name__=='__main__':main(sys.argv[1])
