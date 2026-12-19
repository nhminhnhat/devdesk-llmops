"""Offline unit tests for `backend/core/routing.py` fail-fast config and classifiers."""

import copy
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from backend.core.config import render_system_prompt
from backend.core.routing import (
    HeuristicRouteClassifier,
    RoutingConfig,
    StaticRouteClassifier,
    guess_route_heuristic,
    load_routing_config,
    parse_route_decision,
    resolve_route_target,
    resolve_router_target,
)
from backend.models.chat import ChatMessage


def test_load_routing_config_matches_prompts_yaml() -> None:
    """Real routing_config.yaml loads cleanly and renders identical prompts from prompts.yaml."""
    cfg, rendered = load_routing_config()
    assert set(rendered) == {"sql_copilot", "python_code"}

    prompts_doc = yaml.safe_load(Path(cfg.prompt_config_file).read_text(encoding="utf-8"))
    for skill in ("sql_copilot", "python_code"):
        assert rendered[skill] == render_system_prompt(prompts_doc["skills"][skill])


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("default_provider", "ghost"),
        lambda d: d["router"].__setitem__("provider", "ghost"),
        lambda d: d["router"].__setitem__("default_route", "unknown_route"),
        lambda d: d["routes"]["sql_copilot"].__setitem__("provider", "modal_vlm"),
        lambda d: d.__setitem__("unexpected_field", 123),
    ],
)
def test_routing_config_fail_fast_validation(mutator) -> None:
    """Reject broken cross-references and extra fields at startup."""
    cfg, _ = load_routing_config()
    bad = copy.deepcopy(cfg.model_dump())
    mutator(bad)
    with pytest.raises(ValidationError):
        RoutingConfig.model_validate(bad)


def test_load_routing_config_rejects_unknown_prompt_skill(tmp_path: Path) -> None:
    """Fail fast when routing_config.yaml references a missing skill in prompts.yaml."""
    cfg, _ = load_routing_config()
    bad_dict = copy.deepcopy(cfg.model_dump())
    bad_dict["routes"]["sql_copilot"]["prompt_skill"] = "sql_v999"
    bad_yaml = tmp_path / "bad_routing.yaml"
    bad_yaml.write_text(yaml.safe_dump(bad_dict), encoding="utf-8")

    with pytest.raises(ValueError, match="unknown prompt_skill 'sql_v999'"):
        load_routing_config(bad_yaml)


def test_resolve_targets_and_model_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Modal keeps per-route LoRAs while Ollama overrides to qwen3:1.7b and ignores blank env."""
    cfg, _ = load_routing_config()

    p_name, p_cfg, model = resolve_route_target(cfg, "sql_copilot")
    assert (p_name, model) == ("modal_vllm", "sql-copilot-lora")
    assert p_cfg.supports_guided_json is True

    monkeypatch.setenv("OLLAMA_BASE_URL", "   ")
    o_name, o_cfg, o_model = resolve_route_target(
        cfg, "sql_copilot", active_provider="ollama_local"
    )
    assert (o_name, o_model) == ("ollama_local", "qwen3:1.7b")
    assert o_cfg.supports_guided_json is False
    assert o_cfg.resolve_base_url() == "http://127.0.0.1:11434/v1"

    _, _, router_modal = resolve_router_target(cfg)
    _, _, router_ollama = resolve_router_target(cfg, active_provider="ollama_local")
    assert (router_modal, router_ollama) == ("qwen3-4b-base", "qwen3:1.7b")

    with pytest.raises(ValueError, match="Unknown active_provider"):
        resolve_route_target(cfg, "sql_copilot", active_provider="typo_provider")


def test_parse_route_decision_and_heuristic_rules() -> None:
    """Strip markdown fences, fall back safely on junk, match multiline SQL, skip system msgs."""
    sql_msgs = [ChatMessage(role="user", content="Fetch rows:\nSELECT id\nFROM users")]
    py_msgs = [
        ChatMessage(role="system", content="You handle SQL and Python."),
        ChatMessage(role="user", content="Write a function to reverse a list"),
    ]

    assert parse_route_decision('{"route": "sql_copilot"}', messages=py_msgs) == "sql_copilot"
    assert (
        parse_route_decision('```json\n{"route": "python_code"}\n```', messages=sql_msgs)
        == "python_code"
    )
    assert parse_route_decision("not valid json", messages=sql_msgs) == "sql_copilot"
    assert parse_route_decision('{"route": "auto"}', messages=py_msgs) == "python_code"
    assert guess_route_heuristic(py_msgs) == "python_code"


@pytest.mark.asyncio
async def test_protocol_classifiers_async() -> None:
    """Static and heuristic classifiers work offline through the async RouteClassifier contract."""
    msgs = [ChatMessage(role="user", content="SELECT COUNT(*) FROM orders")]
    assert await StaticRouteClassifier("python_code").classify(msgs) == "python_code"
    assert await HeuristicRouteClassifier().classify(msgs) == "sql_copilot"
