"""Training plan shared by the CPU manifest and GPU executor."""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

@dataclass
class RunSpec:
    run_id: str
    stage: str
    group: str
    dataset: str
    model_family: str
    model_cfg: Dict[str, Any]
    seed: int
    lr: float
    weight_decay: float
    epochs: int
    batch_size: int = 128
    augment: bool = True
    permutation: str = "none"
    data_fraction: float = 1.0
    total_steps: Optional[int] = None
    eval_every_steps: Optional[int] = None
    select_checkpoint: str = "best_val"  # "best_val" or "last"
    precision: str = "bf16"              # "bf16" or "fp32"
    log_grad_norms: bool = False
    grad_log_epochs: List[int] = field(default_factory=list)
    save_checkpoint: bool = True
    eval_shifts: bool = False
    optional_prunable: bool = False
    notes: str = ""


