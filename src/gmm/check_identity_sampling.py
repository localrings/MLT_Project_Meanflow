"""Preflight for the sampling-by-identity experiment; no research runs."""
import json
import tempfile
from pathlib import Path

import torch
from torch.func import jvp

import identity_sampling as study
import toy


def close(x, y, **kw):
    torch.testing.assert_close(x,y,**kw)


def check():
    torch.manual_seed(41)
    draws=torch.rand(100000,4,dtype=torch.float64)
    length,location,mask,tau=draws.T
    off=mask>=.5
    quantiles={}
    for s in study.STRATEGIES:
        r,t=study.times(draws,s)
        r,t=r[:,0],t[:,0]
        assert ((0<=r)&(r<=t)&(t<=1)).all()
        close(r[~off],tau[~off])
        close(t[~off],tau[~off])
        close((t-r)[off],length[off])
        loc=r[off]/(1-length[off])
        if s=='data': assert (r[off]==0).all()
        if s=='noise': assert (t[off]==1).all()
        if s=='uniform': close(loc,location[off])
        if s.startswith('beta'):
            quantiles[s]=loc
            for q in (.2,.5,.8):
                cdf=1-(1-q)**5 if s=='beta_left' else q**5
                assert abs((loc<=q).double().mean().item()-cdf)<.007
    close(sum(quantiles.values()),torch.ones_like(loc))
    assert abs(off.double().mean().item()-.5)<.007
    g=toy.GMM('cpu',dtype=torch.float64)
    model=toy.MeanFlow(16).double()
    z=torch.randn(16,2,dtype=torch.float64)
    r=torch.rand(16,1,dtype=torch.float64)*.4
    t=r+.5
    close(g.velocity(z,0),-z)
    close(g.velocity(z,1),z-g.centers.mean(0))
    # Independent density-based posterior and Gaussian conditional mean.
    var=(1-t).square()*g.sigma**2+t.square()
    displacement=z[:,None,:]-(1-t[:,None])*g.centers
    gaussian=torch.distributions.Normal((1-t[:,None])*g.centers,var.sqrt()[:,None])
    logp=gaussian.log_prob(z[:,None,:]).sum(-1)
    weights=(logp-torch.logsumexp(logp,-1,keepdim=True)).exp()
    x_cond=g.centers+(1-t[:,None])*g.sigma**2/var[:,None]*displacement
    close(g.velocity(z,t),((z[:,None,:]-x_cond)*weights[:,:,None]).sum(1)/t)
    h=1e-5
    diagnostics={}
    for ident in study.IDENTITIES:
        tangent=(g.velocity(z,t),torch.zeros_like(r),torch.ones_like(t)) if ident=='EMD' else (
            torch.zeros_like(z),torch.ones_like(r),torch.zeros_like(t))
        x=(z,r,t)
        u,deriv=jvp(model,x,tangent)
        fd=(model(*(v+h*d for v,d in zip(x,tangent)))-
            model(*(v-h*d for v,d in zip(x,tangent))))/(2*h)
        close(deriv,fd,rtol=1e-6,atol=2e-8)
        close(study.residual(model,g,ident,z,t,t),model(z,t,t)-g.velocity(z,t))
        def loss():
            return study.residual(model,g,ident,z,r,t).square().mean()
        params=tuple(model.parameters())
        direction=[torch.randn_like(p)/p.numel()**.5 for p in params]
        grad=torch.autograd.grad(loss(),params)
        analytical=sum((v*d).sum() for v,d in zip(grad,direction))
        with torch.no_grad():
            original=[p.clone() for p in params]
            vals=[]
            for sign in (1,-1):
                for p,v,d in zip(params,original,direction):p.copy_(v+sign*h*d)
                vals.append(loss())
            for p,v in zip(params,original):p.copy_(v)
        close(analytical,(vals[0]-vals[1])/(2*h),rtol=2e-6,atol=1e-8)
        diagnostics[ident]=dict(jvp_max_error=float((deriv-fd).abs().max().detach()),
            parameter_gradient_error=abs(float(analytical-(vals[0]-vals[1])/(2*h))))
    v=g.velocity(z-(t-r)*model(z,r,t),r)
    assert torch.autograd.grad(v.sum(),model.net[-1].bias)[0].norm()>1e-5
    return diagnostics


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    result=check()
    ref=study.reference(study.REFERENCE,'cuda:0')
    with tempfile.TemporaryDirectory(dir=study.ROOT) as tmp:
        root=Path(tmp)
        for ident in study.IDENTITIES:
            params=(ident,'uniform',17,ref,{})
            opts=dict(steps=50,every=25,batch=32)
            study.run(root/'whole'/ident,*params,**opts)
            study.run(root/'split'/ident,*params,stop=25,**opts)
            study.run(root/'split'/ident,*params,**opts)
            a,b=[torch.load(root/i/ident/'last.pt',weights_only=False) for i in ('whole','split')]
            for key in a['model']:
                close(a['model'][key],b['model'][key],rtol=1e-6,atol=1e-7)
            for key in ('dr','tr'): assert torch.equal(a[key],b[key])
            assert a['step']==b['step']==50
            assert len(b['history'])==2
            # Independent eager Adam steps, with the same random blocks as the graph.
            torch.manual_seed(17)
            eager=toy.MeanFlow().cuda()
            opt=torch.optim.Adam(eager.parameters(),lr=.0003,fused=True,capturable=True)
            gmm=toy.GMM('cuda:0')
            dr,tr=toy.generator(10017,'cuda:0'),toy.generator(20017,'cuda:0')
            for _ in range(2):
                n=25*32
                x=gmm.sample(n,dr)
                eps=torch.randn(n,2,device='cuda:0',generator=dr)
                r,t=study.times(torch.rand(n,4,device='cuda:0',generator=tr),'uniform')
                values=torch.cat(((1-t)*x+t*eps,r,t),dim=1).reshape(25,32,4)
                for block in values:
                    zz,rr,tt=block.split((2,1,1),dim=1)
                    opt.zero_grad(set_to_none=True)
                    study.residual(eager,gmm,ident,zz,rr,tt).square().mean().backward()
                    opt.step()
            for key,value in eager.state_dict().items():
                close(value,a['model'][key],rtol=1e-6,atol=1e-7)
            result[ident]['eager_vs_graph_50_steps']='passed'
    result['smoke']='Both identities passed CUDA graph training, split resume, final evaluation and finite checks.'
    result['rk_halfstep_per_coordinate_mse']=ref['rk_halfstep_mse']
    toy.atomic_json(study.ROOT/'checks.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    study.ROOT.mkdir(exist_ok=True,parents=True)
    main()
