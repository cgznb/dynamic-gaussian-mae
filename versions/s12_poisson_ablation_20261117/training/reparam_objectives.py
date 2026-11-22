"""Explicit continuous-density objectives; never use legacy cell likelihoods."""
import torch


def policy_terms(aux, baseline_state):
    """Score samples are held fixed; rewards/baselines cannot backpropagate."""
    reconstruction = aux["reconstruction_loss_per_image"].float()
    reward = reconstruction.detach()
    baseline = ((reward.sum()-reward)/(len(reward)-1) if len(reward) > 1
                else reward.new_full(reward.shape, baseline_state["value"]))
    zero = reconstruction.new_zeros(())
    estimator = aux.get("policy_estimator")
    if estimator == "no_score":
        return zero, zero
    key = {"total_only_score": "total_log_prob", "spatial_only_score": "spatial_log_prob"}.get(estimator)
    if key is None:
        raise ValueError("continuous objective requires an explicit score estimator")
    logp = aux[key].float()
    if logp.shape != reconstruction.shape or not torch.isfinite(logp).all():
        raise FloatingPointError("invalid per-image score log probability/density")
    policy = ((reward-baseline.detach())*logp).mean()
    return (policy, zero) if estimator == "total_only_score" else (zero, policy)


def continuous_objective(aux, args, baseline_state):
    reconstruction = aux["reconstruction_loss_per_image"].float()
    expected = aux["expected_count"].float()
    if (any(x.ndim != 1 or not torch.isfinite(x).all() for x in (reconstruction, expected))
            or reconstruction.shape != expected.shape):
        raise FloatingPointError("invalid per-image continuous objective inputs")
    if aux.get("policy_estimator") in {"no_score", "spatial_only_score"} and args.count_cost != 0:
        raise ValueError("fixed-count continuous ablations require count_cost=0")
    total_policy, spatial_policy = policy_terms(aux, baseline_state)
    policy = total_policy + spatial_policy
    penalty = args.count_cost * expected.mean() / args.reference_budget
    diagnostics = dict(reconstruction_loss=reconstruction.mean(), policy_loss=policy,
        total_policy_loss=total_policy, spatial_policy_loss=spatial_policy,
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


def total_count_objective(aux, args, baseline_state):
    """Compatibility entry for the original dynamic-B checks."""
    if aux.get("policy_estimator") != "total_only_score":
        raise ValueError("transport_score requires an explicitly total-only probability")
    return continuous_objective(aux, args, baseline_state)


def rate_gradient_norms(aux, args, baseline_state):
    """Diagnostic derivatives at S1's output, before the ordinary backward."""
    rec = aux["reconstruction_loss_per_image"].float()
    total_policy, spatial_policy = policy_terms(aux, baseline_state)
    norms = {}
    for name, loss in (("position_rate_grad_norm", rec.mean()), ("total_rate_grad_norm", total_policy),
                       ("spatial_score_rate_grad_norm", spatial_policy)):
        derivative = (torch.autograd.grad(loss, aux["rates"], retain_graph=True, allow_unused=True)[0]
                      if loss.requires_grad else None)
        norms[name] = float(derivative.detach().float().norm()) if derivative is not None else 0.0
    return norms
