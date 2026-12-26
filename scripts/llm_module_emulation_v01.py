"""Gradient emulation of a training job of the language-model module (draft; frozen with the formal design).

emulate() is train() of the frozen pilot runner (scripts/run_llm_module_pilot_v01.py) with one difference: the parameters
of the model are never updated. Every step takes the gradient of the batch at the unchanged parameters (same loss, same
passes of 2, same mode of the model, same clipping at 1.0), and the AdamW update that the training would apply is
accumulated in a separate set of tensors, the displacement. With weight decay 0 the AdamW update depends on the gradients
only, so the optimizer of PyTorch is run on the displacement tensors with the gradients of the model attached to them
(the same tensors, not copies): same optimizer class, arguments and schedule as train().
The emulated model is the model plus the displacement (apply_displacement). No model is trained.
On the device this holds five tensors of the size of the parameters: parameters, gradients, the two AdamW moments and
the displacement (a training job holds four).
"""
import math

import run_llm_module_pilot_v01 as R


def emulate(torch, model, batches, lr, total_steps, force_nonfinite=False):
    """(displacement, log, None) or (displacement, log, record of the non-finite value). displacement: one tensor per
    parameter of model.parameters(), in that order. log entries as train(): (loss, gradient norm before clipping, lr)."""
    params = list(model.parameters())
    delta = [torch.nn.Parameter(torch.zeros_like(p)) for p in params]
    opt = torch.optim.AdamW(delta, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, foreach=False, fused=False)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, (total_steps - s) / total_steps))
    model.train()
    log, bad = [], None
    for step, seqs in enumerate(batches):
        for d in delta:
            d.grad = None
        model.zero_grad(set_to_none=True)
        loss = R.batch_loss(torch, model, seqs)
        if force_nonfinite and step == 1:
            loss = float('nan')
        if not math.isfinite(loss):
            bad = dict(stage='loss', step=step, value=repr(loss))
            break
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False))
        if not math.isfinite(norm):
            bad = dict(stage='gradient', step=step, value=repr(norm), loss=loss)
            break
        for d, p in zip(delta, params):
            d.grad = p.grad                      # the gradient of the model at its unchanged parameters; None stays None
        log.append((loss, norm, sched.get_last_lr()[0]))
        opt.step()
        sched.step()
    for d in delta:
        d.grad = None
    model.zero_grad(set_to_none=True)
    model.eval()
    return [d.detach() for d in delta], log, bad


def apply_displacement(torch, model, delta):
    """The emulated model, in place: parameters + displacement."""
    with torch.no_grad():
        for p, d in zip(model.parameters(), delta):
            p.add_(d.to(p.device))


def compare_displacements(torch, trained, emulated):
    """Two displacements (lists of tensors in parameter order) compared in float64: norms, cosine, relative L2 difference,
    and the share of parameters that one moved and the other did not."""
    s = dict(tt=0.0, ee=0.0, te=0.0, dd=0.0)
    n = unmoved_t = unmoved_e = 0
    for t, e in zip(trained, emulated):
        t, e = t.double(), e.to(t.device).double()
        s['tt'] += float((t * t).sum()); s['ee'] += float((e * e).sum()); s['te'] += float((t * e).sum()); s['dd'] += float(((t - e) ** 2).sum())
        n += t.numel()
        unmoved_t += int(((t == 0) & (e != 0)).sum()); unmoved_e += int(((e == 0) & (t != 0)).sum())
    return dict(norm_trained=math.sqrt(s['tt']), norm_emulated=math.sqrt(s['ee']), cosine=s['te'] / math.sqrt(s['tt'] * s['ee']) if s['tt'] > 0 and s['ee'] > 0 else None,
                relative_l2_difference=math.sqrt(s['dd'] / s['tt']) if s['tt'] > 0 else None, parameters=n,
                share_unmoved_in_training_only=unmoved_t / n, share_unmoved_in_emulation_only=unmoved_e / n)
