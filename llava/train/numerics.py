"""FP32 master parameters and coordinated non-finite checks for DDP training."""

from typing import Dict, Iterable, Tuple

import torch
import torch.distributed as dist
from transformers import TrainerCallback


def promote_trainable_parameters(model: torch.nn.Module) -> int:
    """Promote before optimizer/DDP creation, preserving Parameter attributes."""
    count = 0
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.is_floating_point() and parameter.dtype != torch.float32:
            parameter.data = parameter.data.float()
            if parameter.grad is not None:
                parameter.grad.data = parameter.grad.data.float()
            count += parameter.numel()
    return count


def require_finite(checks: Dict[str, torch.Tensor], device: torch.device, context: str) -> None:
    """Make every rank fail together, including ranks whose local values are finite."""
    statuses = (
        torch.stack([value.detach().to(device=device, dtype=torch.bool) for value in checks.values()])
        if checks
        else (torch.ones(0, device=device, dtype=torch.bool))
    )
    bad = (~statuses.all()).to(dtype=torch.int32)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    if bad.item():
        failed = [name for name, finite in zip(checks, statuses.cpu().tolist()) if not finite]
        details = ", ".join(failed) if failed else "another distributed rank (local values are finite)"
        raise FloatingPointError(f"Non-finite values during {context}: {details}. Training aborted.")


def check_named_tensors(values: Iterable[Tuple[str, torch.Tensor]], device: torch.device, context: str) -> None:
    require_finite({name: torch.isfinite(value.detach()).all() for name, value in values}, device, context)


def check_gradient_norm(model: torch.nn.Module, device: torch.device, step: int, checks=None) -> torch.Tensor:
    gradients = [(name, parameter.grad) for name, parameter in model.named_parameters() if parameter.grad is not None]
    if not gradients:
        total_norm = torch.zeros((), device=device)
        require_finite(
            {**(checks or {}), "gradient_total_norm": torch.isfinite(total_norm)}, device, f"backward at step {step}"
        )
        return total_norm
    norms = torch.stack([torch.linalg.vector_norm(gradient.detach().float()) for _, gradient in gradients])
    total_norm = torch.linalg.vector_norm(norms)
    checks = {
        **(checks or {}),
        **{f"gradient:{name}": torch.isfinite(norm) for (name, _), norm in zip(gradients, norms)},
    }
    checks["gradient_total_norm"] = torch.isfinite(total_norm)
    require_finite(checks, device, f"backward at step {step}")
    return total_norm.detach()


class FiniteParametersCallback(TrainerCallback):
    """Catch corrupt updates before Trainer can save a checkpoint."""

    def on_train_begin(self, args, state, control, model=None, optimizer=None, **kwargs):
        self.on_step_end(args, state, control, model=model)
        if optimizer is not None:
            tensors = (
                (f"optimizer:{index}:{key}", value)
                for index, values in enumerate(optimizer.state.values())
                for key, value in values.items()
                if torch.is_tensor(value)
            )
            check_named_tensors(tensors, args.device, f"optimizer initialization at step {state.global_step}")

    def on_step_end(self, args, state, control, model=None, **kwargs):
        tensors = ((name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad)
        check_named_tensors(tensors, args.device, f"parameter update at step {state.global_step}")
