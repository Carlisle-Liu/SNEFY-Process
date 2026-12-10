"""Lightweight, optional Weights & Biases (W&B) integration.

Every helper here is a safe no-op unless W&B is turned on for the run
(``config.use_wandb``) *and* the ``wandb`` package is importable. This lets the
rest of the codebase call these functions unconditionally without adding a hard
dependency on W&B or changing behaviour when tracking is disabled.
"""
import math

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:  # wandb is optional.
    wandb = None
    _WANDB_AVAILABLE = False


def wandb_enabled(config):
    """True only when tracking is requested and the package is available."""
    return bool(getattr(config, "use_wandb", False)) and _WANDB_AVAILABLE \
        and wandb is not None and wandb.run is not None


def init_wandb(config):
    """Initialise a W&B run from ``config``. Returns the run, or ``None``.

    The run name defaults to ``<model>_<dataset>_<exp_name>_seed<seed>`` so that
    a seed sweep produces one clearly labelled run per seed.
    """
    if not getattr(config, "use_wandb", False):
        return None
    if not _WANDB_AVAILABLE:
        print("[wandb] --use_wandb was set but the 'wandb' package is not "
              "installed; continuing without experiment tracking.")
        return None

    run_name = getattr(config, "wandb_run_name", None)
    if not run_name:
        run_name = "{}_{}_{}_seed{}".format(
            config.model, config.dataset_name, config.exp_name, config.seed)

    run = wandb.init(
        project=getattr(config, "wandb_project", "SNEFY-Process"),
        entity=getattr(config, "wandb_entity", None),
        name=run_name,
        mode=getattr(config, "wandb_mode", "online"),
        config=vars(config),
    )
    return run


def wandb_log(config, data, step=None):
    """Log a dict of metrics if a W&B run is active; otherwise do nothing."""
    if not wandb_enabled(config):
        return
    if step is None:
        wandb.log(data)
    else:
        wandb.log(data, step=step)


def wandb_summary(config, data):
    """Write run-level summary values (e.g. final metrics, NaN flags)."""
    if not wandb_enabled(config):
        return
    for key, value in data.items():
        wandb.run.summary[key] = value


def finish_wandb(config):
    """Close the active W&B run, if any."""
    if wandb_enabled(config):
        wandb.finish()


def is_bad(x):
    """True if ``x`` is NaN or +/- infinity (a diverged/crashed loss)."""
    try:
        return not math.isfinite(float(x))
    except (TypeError, ValueError):
        return False
