"""Member 3: Dynamic Budget Policy (PPO + Lagrangian, command-aware corridor prior).

Modules (docs/m3/design.md):
    geometry          SimLingo camera, crop and token-region grids; M2 / M5 index conversions
    command_prior     vision-only spatial prior from ego speed and the navigation command
    corridor_projector route-only corridor (Phase-2 ablation), corrected SimLingo camera
    conditioning      command / kinematic conditioning around M2's SplitDecisionHead
    budget_policy     actor-critic over 56 px regions, decision modes, region encoders
    token_assembly    mixed 28 / 56 px tokens from a keep mask in M2's quadtree order
    ppo_lagrangian    PPO loss, budget-indexed Lagrangian, configuration
    trainer           PPO-Lagrangian training loop
    rewards           tasks: SimLingo waypoint drift (GPU) and synthetic hazards (CPU)
    hazards           small-hazard ground truth from SimLingo boxes
    baselines         matched-budget selection baselines (uniform, APT entropy, random, prior)
    metrics, evaluate budget error, small-hazard recall, waypoint drift, bootstrap CIs
    m5_bridge         run SimLingo with policy merges inside M5's harness
    checkpoint        config-driven construction, save / load
    drivesplit_model  registered ``drivesplit`` vision module (Integration Rule 1)
"""

from drivesplit.policy.budget_policy import BudgetPolicy, PixelStatsRegionEncoder, PolicyOutput
from drivesplit.policy.command_prior import CommandPriorConfig, build_command_prior, build_route_prior
from drivesplit.policy.conditioning import CommandConditionedDecisionHead
from drivesplit.policy.corridor_projector import CorridorConfig, project_stopping_corridor
from drivesplit.policy.drivesplit_model import DriveSPLITVision
from drivesplit.policy.geometry import CameraModel, RegionGrid
from drivesplit.policy.ppo_lagrangian import (
    BinnedLagrangian,
    LagrangianBudgetController,
    PPOLagrangianConfig,
)

__all__ = [
    "BinnedLagrangian",
    "BudgetPolicy",
    "CameraModel",
    "CommandConditionedDecisionHead",
    "CommandPriorConfig",
    "CorridorConfig",
    "DriveSPLITVision",
    "LagrangianBudgetController",
    "PPOLagrangianConfig",
    "PixelStatsRegionEncoder",
    "PolicyOutput",
    "RegionGrid",
    "build_command_prior",
    "build_route_prior",
    "project_stopping_corridor",
]
