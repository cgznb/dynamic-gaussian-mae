"""Explicit transport_score objective; never uses legacy cell log probability."""
import torch


def total_count_objective(aux, args, baseline_state):
    if aux.get("policy_estimator") != "total_only_score":
        raise ValueError("transport_score requires an explicitly total-only probability")
    reconstruction = aux["reconstruction_loss_per_image"].float()
    logp = aux["total_log_prob"].float()
    expected = aux["expected_count"].float()
    if (any(x.ndim != 1 or not torch.isfinite(x).all() for x in (reconstruction, logp, expected))
            or reconstruction.shape != logp.shape or reconstruction.shape != expected.shape):
        raise FloatingPointError("invalid per-image transport objective inputs")
    reward = reconstruction.detach()
    baseline = ((reward.sum()-reward)/(len(reward)-1) if len(reward) > 1
                else reward.new_full(reward.shape, baseline_state["value"]))
    policy = ((reward-baseline.detach())*logp).mean()
    penalty = args.count_cost * expected.mean() / args.reference_budget
    diagnostics = dict(reconstruction_loss=reconstruction.mean(), policy_loss=policy,
        cardinality_penalty=penalty, expected_count=expected.mean(),
        raw_expected_count=aux["raw_expected_count"].float().mean(),
        sampled_count_mean=aux["counts"].float().mean(),
        sampled_count_min=aux["counts"].min(), sampled_count_max=aux["counts"].max())
    for key in ("cdf_residual_max", "conditional_weight_error_max"):
        diagnostics[key] = aux[key].max()
    diagnostics["minimum_pdf"] = aux["minimum_pdf"].min()
    diagnostics["coordinate_boundary_fraction"] = aux["coordinate_boundary_fraction"].mean()
    diagnostics["padding_fraction"] = aux["padding_fraction"]
    diagnostics["kpad_max"] = reconstruction.new_tensor(aux["positions"].shape[1])
    return reconstruction.mean()+policy+penalty, diagnostics


def rate_gradient_norms(aux, args, baseline_state):
    """Diagnostic derivatives at S1's output, before the ordinary backward."""
    rec = aux["reconstruction_loss_per_image"].float()
    reward = rec.detach()
    baseline = ((reward.sum()-reward)/(len(reward)-1) if len(reward) > 1
                else reward.new_full(reward.shape, baseline_state["value"]))
    policy = ((reward-baseline)*aux["total_log_prob"]).mean()
    norms = {}
    for name, loss in (("position_rate_grad_norm", rec.mean()), ("total_rate_grad_norm", policy)):
        derivative = torch.autograd.grad(loss, aux["rates"], retain_graph=True, allow_unused=True)[0]
        norms[name] = float(derivative.detach().float().norm()) if derivative is not None else 0.0
    return norms
