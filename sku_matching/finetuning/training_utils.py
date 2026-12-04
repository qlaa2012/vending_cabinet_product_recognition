"""Shared LoRA checkpoint helpers for SKU training scripts."""

from pathlib import Path

import torch


def adapter_state(model):
    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if "lora_" in name
    }


def parse_checkpoints(value, end_step, start_step=0):
    checkpoints = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not checkpoints or checkpoints[-1] != end_step:
        raise ValueError("checkpoints must include the final global step")
    if any(step <= start_step or step > end_step for step in checkpoints):
        raise ValueError("checkpoints must be greater than start_step and <= end_step")
    return checkpoints


def save_adapter(state, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {name: tensor.detach().cpu() for name, tensor in state.items()},
        output / "lora_increment.pt",
    )
