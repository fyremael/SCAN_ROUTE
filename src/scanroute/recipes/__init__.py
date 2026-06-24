"""Production-oriented PyTorch recipes for scanroute."""

from .core import (
    VALID_RECIPE_IDS,
    no_unpack_chain,
    prepare_dispatch,
    resolve_routes,
    schedule_reuse_step,
    token_to_expert_dispatch_restore,
)
from .modules import (
    GroupedLinearExpertBlock,
    PackedChainBlock,
    RecipeModuleConfig,
    RoutedExpertBlock,
    ScheduleReuseExpertBlock,
)
from .runner import RecipeCase, build_recipe_case, env_fingerprint, run_recipe_case, run_recipe_cases
from .types import PreparedDispatch, RecipeConfig, RecipeOutput

__all__ = [
    "PreparedDispatch",
    "RecipeConfig",
    "RecipeOutput",
    "RecipeCase",
    "RecipeModuleConfig",
    "GroupedLinearExpertBlock",
    "RoutedExpertBlock",
    "PackedChainBlock",
    "ScheduleReuseExpertBlock",
    "VALID_RECIPE_IDS",
    "resolve_routes",
    "prepare_dispatch",
    "token_to_expert_dispatch_restore",
    "no_unpack_chain",
    "schedule_reuse_step",
    "build_recipe_case",
    "run_recipe_case",
    "run_recipe_cases",
    "env_fingerprint",
]
