import torch


def flow_loss(model, x0, coords=None, valid=None):
    t = torch.rand(x0.shape[0],device=x0.device)
    noise = torch.randn_like(x0)
    if valid is not None:
        noise = noise.masked_fill(~valid[...,None],0)
        x0 = x0.masked_fill(~valid[...,None],0)
    tau = t.reshape((-1,)+(1,)*(x0.ndim-1))
    xt = (1-tau)*x0+tau*noise
    v = model(xt,t) if valid is None else model(xt,t,coords,valid)
    err = (v-(noise-x0)).square()
    return err.mean() if valid is None else err[valid].mean()


@torch.no_grad()
def euler_sample(model, x, steps=50, coords=None, valid=None):
    if steps < 1:
        raise ValueError('steps must be positive')
    for i in range(steps):
        t = x.new_full((x.shape[0],),1-i/steps)
        v = model(x,t) if valid is None else model(x,t,coords,valid)
        x = x-v/steps
        if valid is not None:
            x = x.masked_fill(~valid[...,None],0)
    return x
