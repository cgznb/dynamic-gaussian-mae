"""Configuration and independent sampling streams for the S12 B variant."""
import torch

from src.continuous_density import DensityConfig


DEFAULTS = dict(poisson_mode="legacy_joint_score", density_bandwidth_cells=0.65,
    density_uniform_mix=0.001, inverse_cdf_iterations=32, eval_position_seed=2044,
    val_random_draws=1, sampling_gradient_every=1000)


def set_defaults(args):
    for key, value in DEFAULTS.items():
        if not hasattr(args, key):
            setattr(args, key, value)


def density_config(args):
    return DensityConfig(args.density_bandwidth_cells, args.density_uniform_mix,
                         args.inverse_cdf_iterations, args.eval_position_seed)


def validate_configuration(args):
    set_defaults(args)
    if args.poisson_mode not in {"legacy_joint_score", "transport_score"}:
        raise ValueError("unsupported Poisson mode")
    density_config(args)
    if (isinstance(args.val_random_draws, bool) or not isinstance(args.val_random_draws, int)
            or args.val_random_draws < 0):
        raise ValueError("val random draws must be a nonnegative integer")
    if (isinstance(args.sampling_gradient_every, bool) or not isinstance(args.sampling_gradient_every, int)
            or args.sampling_gradient_every < 1):
        raise ValueError("sampling gradient interval must be a positive integer")
    if args.poisson_mode == "transport_score":
        if args.model_stage != "dual_ca" or getattr(args, "fixed_gaussians", None) is not None:
            raise ValueError("transport_score requires dual_ca and fixed_gaussians=None")
        if not getattr(args, "joint_s12_from_scratch", False):
            raise ValueError("transport_score requires --joint-s12-from-scratch, also on its own resume")
        if any(getattr(args, key, None) for key in ("init_from", "transfer_from", "continue_from")):
            raise ValueError("transport_score supports random joint initialization or its own resume only")


def sampling_metadata(args):
    active = args.poisson_mode == "transport_score"
    return dict(mode=args.poisson_mode, density_active=active,
        basis_version="truncated_gaussian_separable_v1" if active else None,
        density_bandwidth_cells=args.density_bandwidth_cells if active else None,
        density_uniform_mix=args.density_uniform_mix if active else None,
        inverse_cdf_iterations=args.inverse_cdf_iterations if active else None,
        position_sequence="sobol_scrambled_xy_v1" if active else "legacy_within_cell",
        eval_position_seed=args.eval_position_seed if active else None,
        val_random_draws=args.val_random_draws if active else 0,
        gradient_estimator="position_pathwise_plus_total_score" if active else "joint_count_score",
        first_order_only=active)


class SamplingGenerators:
    def __init__(self, device, seed):
        self.count = torch.Generator(device=device).manual_seed(seed + 100003)
        self.position = torch.Generator(device=device).manual_seed(seed + 200003)

    def kwargs(self):
        return dict(count_generator=self.count, position_generator=self.position)

    def state_dict(self):
        return dict(format_version=1, count=self.count.get_state().clone(),
                    position=self.position.get_state().clone())

    def load_state_dict(self, state):
        if state is None or set(state) != {"format_version", "count", "position"} or state["format_version"] != 1:
            raise ValueError("missing/incompatible count and position RNG state")
        self.count.set_state(state["count"].cpu())
        self.position.set_state(state["position"].cpu())
