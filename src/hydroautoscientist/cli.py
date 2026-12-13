"""
CLI entry point for HydroAutoScientist.

Provides command-line interface with form-based task creation and real-time progress display.
"""

import asyncio
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import sys
import time
import webbrowser
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Mapping

import click
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.prompt import Prompt, Confirm
from rich.table import Table
from rich.text import Text
from rich.layout import Layout
from rich.markup import escape

from hydroautoscientist.artifacts import ArtifactPaths, write_task_manifest
from hydroautoscientist.domain.architecture_semantics import (
    canonical_component_token,
    component_identity,
    physics_formula_token,
)
from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.data.dataset_capabilities import DatasetCapabilityStore
from hydroautoscientist.domain.task import Task, TaskConfig, DataConfig, SUPPORTED_TASK_TYPES
from hydroautoscientist.domain.workflow import AgentName, AgentStateStatus, WorkflowState
from hydroautoscientist.experimentation.protocol import protocol_constraints_payload
from hydroautoscientist.memory.prompting import summarize_memory_evidence_for_prompt
from hydroautoscientist.agents.navigator import NavigatorAgent


console = Console()


@dataclass
class TensorBoardSession:
    """TensorBoard process metadata for a task run."""

    url: str
    logdir: Path
    process: subprocess.Popen
    log_path: Path


def _tensorboard_registry_path(settings: Any, task_workspace: Optional[Path] = None) -> Path:
    """Return the registry used to stop TensorBoard after the launching CLI exits."""
    workspace_path = getattr(settings, "workspace_path", None)
    if workspace_path:
        return Path(workspace_path) / "tensorboard_sessions.json"

    tasks_path = getattr(settings, "tasks_path", None)
    if tasks_path and Path(tasks_path).is_absolute():
        return Path(tasks_path).parent / "tensorboard_sessions.json"

    if task_workspace is not None:
        task_workspace = Path(task_workspace)
        if task_workspace.parent.name == "tasks":
            return task_workspace.parent.parent / "tensorboard_sessions.json"
        return task_workspace / "tensorboard_sessions.json"

    return Path("workspace") / "tensorboard_sessions.json"


def _load_tensorboard_sessions(settings: Any) -> list[dict[str, Any]]:
    registry_path = _tensorboard_registry_path(settings)
    if not registry_path.exists():
        return []
    try:
        data = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def _save_tensorboard_sessions(settings: Any, sessions: list[dict[str, Any]]) -> None:
    registry_path = _tensorboard_registry_path(settings)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(sessions, indent=2), encoding="utf-8")


def _record_tensorboard_session(settings: Any, session: TensorBoardSession) -> None:
    pid = getattr(session.process, "pid", None)
    if pid is None:
        return

    registry_path = _tensorboard_registry_path(settings, session.logdir)
    existing = []
    if registry_path.exists():
        try:
            data = json.loads(registry_path.read_text(encoding="utf-8"))
            existing = data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            existing = []

    logdir = str(session.logdir.resolve())
    sessions = [
        item for item in existing
        if _tensorboard_session_pid(item) != int(pid) and str(item.get("logdir", "")) != logdir
    ]
    sessions.append({
        "pid": int(pid),
        "url": session.url,
        "logdir": logdir,
        "log_path": str(session.log_path.resolve()),
        "started_at": datetime.now().isoformat(timespec="seconds"),
    })
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(sessions, indent=2), encoding="utf-8")


def _tensorboard_session_pid(session: dict[str, Any]) -> Optional[int]:
    try:
        return int(session.get("pid"))
    except (TypeError, ValueError):
        return None


def _is_process_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return str(pid) in result.stdout
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _terminate_process(pid: int, timeout: float = 5.0) -> bool:
    """Terminate a process by pid, escalating only if it remains alive."""
    if not _is_process_running(pid):
        return True

    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T"], capture_output=True, text=True, check=False)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not _is_process_running(pid):
                return True
            time.sleep(0.2)
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True, check=False)
        return not _is_process_running(pid)

    os.kill(pid, signal.SIGTERM)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not _is_process_running(pid):
            return True
        time.sleep(0.2)
    os.kill(pid, signal.SIGKILL)
    return not _is_process_running(pid)


def _find_available_port(preferred_port: int, host: str = "127.0.0.1", max_tries: int = 20) -> int:
    """Find an available local port, starting at the configured TensorBoard port."""
    for port in range(preferred_port, preferred_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex((host, port)) != 0:
                return port
    raise RuntimeError(f"No available TensorBoard port found from {preferred_port}")


def _tensorboard_command(settings: Any, logdir: Path, host: str, port: int, reload_interval: int) -> list[str]:
    tensorboard_exe = shutil.which("tensorboard")
    if tensorboard_exe:
        command = [tensorboard_exe]
    else:
        python_executable = getattr(settings, "nh_python_executable", None) or sys.executable
        command = [str(python_executable), "-m", "tensorboard.main"]

    command.extend([
        "--logdir",
        str(logdir),
        "--host",
        host,
        "--port",
        str(port),
        "--reload_interval",
        str(reload_interval),
    ])
    return command


def _start_tensorboard_for_task(
    task_workspace: Path,
    settings: Any,
    host: str = "127.0.0.1",
    port: int = 6006,
    auto_open: bool = True,
    reload_interval: int = 5,
) -> Optional[TensorBoardSession]:
    """Start TensorBoard for one task workspace and open the browser."""
    display_host = "localhost" if host in {"127.0.0.1", "0.0.0.0"} else host
    port = _find_available_port(port, host="127.0.0.1" if host == "0.0.0.0" else host)
    task_workspace.mkdir(parents=True, exist_ok=True)
    log_path = task_workspace / "tensorboard.log"
    command = _tensorboard_command(settings, task_workspace, host, port, reload_interval)

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    log_file = log_path.open("a", encoding="utf-8")
    try:
        process = subprocess.Popen(
            command,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    except Exception as exc:
        log_file.close()
        console.print(f"[yellow]TensorBoard could not be started: {exc}[/yellow]")
        return None
    finally:
        if not log_file.closed:
            log_file.close()

    time.sleep(0.5)
    if process.poll() is not None:
        console.print(f"[yellow]TensorBoard exited early. See {log_path}[/yellow]")
        return None

    url = f"http://{display_host}:{port}/"

    if auto_open:
        try:
            webbrowser.open(url)
        except Exception as exc:
            console.print(f"[yellow]TensorBoard started, but browser could not be opened: {exc}[/yellow]")

    console.print(f"[dim]TensorBoard: {url}[/dim]")
    session = TensorBoardSession(
        url=url,
        logdir=task_workspace,
        process=process,
        log_path=log_path,
    )
    _record_tensorboard_session(settings, session)
    return session


def _latest_task_workspace(settings: Any) -> Optional[Path]:
    """Return the most recently modified task workspace."""
    tasks_path = Path(settings.tasks_path)
    if not tasks_path.exists():
        return None
    candidates = [path for path in tasks_path.iterdir() if path.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _select_choice(label: str, choices: list[str], default: Optional[str] = None) -> str:
    """Select an enum-like value with arrow keys when an interactive terminal is available."""
    normalized_choices = [str(choice) for choice in choices if str(choice)]
    if not normalized_choices:
        raise ValueError("choices must not be empty")
    default_value = default if default in normalized_choices else normalized_choices[0]

    if os.name != "nt" or not sys.stdin.isatty() or not console.is_interactive:
        return Prompt.ask(label, choices=normalized_choices, default=default_value)

    import msvcrt

    selected = normalized_choices.index(default_value)

    def render() -> Panel:
        table = Table.grid(padding=(0, 1))
        for index, choice in enumerate(normalized_choices):
            marker = ">" if index == selected else " "
            style = "bold cyan reverse" if index == selected else ""
            table.add_row(marker, Text(choice, style=style))
        return Panel(
            table,
            title=label,
            subtitle="Use Up/Down and Enter",
            border_style="cyan",
        )

    with Live(render(), console=console, refresh_per_second=12, transient=True) as live:
        while True:
            key = msvcrt.getwch()
            if key in ("\x00", "\xe0"):
                arrow = msvcrt.getwch()
                if arrow == "H":
                    selected = (selected - 1) % len(normalized_choices)
                elif arrow == "P":
                    selected = (selected + 1) % len(normalized_choices)
                live.update(render())
                continue
            if key in ("\r", "\n"):
                break
            if key.lower() == "k":
                selected = (selected - 1) % len(normalized_choices)
                live.update(render())
            elif key.lower() == "j":
                selected = (selected + 1) % len(normalized_choices)
                live.update(render())
            elif key == "\x1b":
                return Prompt.ask(label, choices=normalized_choices, default=default_value)

    selected_value = normalized_choices[selected]
    console.print(f"{label}: [bold cyan]{selected_value}[/bold cyan]")
    return selected_value


def _run_profiles(settings=None) -> dict[str, dict[str, Any]]:
    """Return configured run profiles with conservative built-in fallbacks."""
    settings = settings or get_settings()
    profile_path_value = os.environ.get("HAS_PROFILES_PATH")
    if profile_path_value:
        profile_path = Path(profile_path_value).expanduser()
        if not profile_path.is_absolute():
            profile_path = Path.cwd() / profile_path
        if not profile_path.is_file():
            raise FileNotFoundError(f"HAS_PROFILES_PATH does not exist: {profile_path}")
        from ruamel.yaml import YAML

        payload = YAML(typ="safe").load(profile_path.read_text(encoding="utf-8"))
        configured = payload.get("profiles") if isinstance(payload, dict) else None
        if not isinstance(configured, dict) or not configured:
            raise ValueError(f"HAS_PROFILES_PATH contains no profiles: {profile_path}")
        return {str(key): dict(value or {}) for key, value in configured.items()}
    get_project_config = getattr(settings, "get_project_config", None)
    profiles = get_project_config("profiles", default={}) if callable(get_project_config) else {}
    if isinstance(profiles, dict) and profiles:
        return {str(key): dict(value or {}) for key, value in profiles.items()}
    fallback_marker = "FALLBACK:CLI_BUILTIN_PROFILES"
    return {
        "full": {"description": "Full default experiment settings.", "fallback_marker": fallback_marker},
        "dev": {
            "description": "Shorter run for development checks.",
            "fallback_marker": fallback_marker,
            "data": {"basin_file": "basins/10_basins.txt"},
            "navigator": {"max_iterations": 10},
            "hyperparameters": {"epochs": 10, "hidden_size": 64, "batch_size": 256, "seq_length": 180},
            "experiment": {
                "validate_every": 2,
                "validate_n_random_basins": 5,
                "log_tensorboard": False,
                "save_weights_every": 10,
            },
        },
        "smoke": {
            "description": "Fast smoke test for code/config validation.",
            "fallback_marker": fallback_marker,
            "data": {"basin_file": "basins/10_basins.txt"},
            "navigator": {"max_iterations": 1},
            "hyperparameters": {"epochs": 3, "hidden_size": 32, "batch_size": 256, "seq_length": 90},
            "experiment": {
                "validate_every": 1,
                "validate_n_random_basins": 2,
                "log_tensorboard": False,
                "save_weights_every": 3,
            },
        },
    }


def _profile_constraints(profile_name: str, profile: dict[str, Any]) -> dict[str, Any]:
    constraints: dict[str, Any] = {"run_profile": profile_name}
    memory = profile.get("memory") if isinstance(profile.get("memory"), dict) else {}
    strict_memory = _profile_bool(memory.get("strict_basin_memory", True), default=True)
    constraints["strict_basin_memory"] = "true" if strict_memory else "false"
    if profile.get("fallback_marker"):
        constraints["run_profile_fallback_marker"] = str(profile["fallback_marker"])
    navigator = profile.get("navigator") if isinstance(profile.get("navigator"), dict) else {}
    for key in (
        "max_iterations",
        "max_search_rounds",
        "max_training_runs",
        "closeout_iterations",
    ):
        if navigator.get(key) not in (None, ""):
            constraints[key] = str(navigator.get(key))
    legacy_search_steps = navigator.get("max_search_steps")
    if constraints.get("max_search_rounds") is None and legacy_search_steps not in (None, ""):
        constraints["max_search_rounds"] = str(legacy_search_steps)

    for key, value in (profile.get("hyperparameters") or {}).items():
        if value not in (None, ""):
            constraints[f"{key}_override"] = str(value)
    for key, value in (profile.get("experiment") or {}).items():
        if value not in (None, ""):
            constraints[f"{key}_override"] = str(value)
    experiment_budget = profile.get("experiment_budget")
    constraints["experiment_budget"] = (
        dict(experiment_budget)
        if isinstance(experiment_budget, dict) and experiment_budget
        else {"level": "static_check"}
    )
    protocol = profile.get("experiment_protocol")
    if not isinstance(protocol, dict):
        protocol = profile.get("protocol")
    if isinstance(protocol, dict):
        constraints.update(protocol_constraints_payload(protocol))
    basin_representation = profile.get("basin_representation")
    if isinstance(basin_representation, dict):
        constraints["basin_representation"] = dict(basin_representation)
    return constraints


def _profile_bool(value: Any, *, default: bool) -> bool:
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _apply_profile_to_data_config(data_config: DataConfig, profile: dict[str, Any]) -> DataConfig:
    profile_data = profile.get("data") if isinstance(profile.get("data"), dict) else {}
    updates: dict[str, Any] = {}
    if profile_data.get("dataset") not in (None, ""):
        updates["dataset"] = str(profile_data["dataset"])
    if profile_data.get("data_dir") not in (None, ""):
        updates["data_dir"] = Path(str(profile_data["data_dir"]))
    if profile_data.get("basin_file") not in (None, ""):
        updates["basin_file"] = Path(str(profile_data["basin_file"]))
    # Fixed-architecture counterfactual profiles may pin the primary neural
    # forcings shared by a parent and a mechanism treatment.  Keeping this in
    # ``data`` (rather than an architecture-specific override) ensures that
    # both arms generate the same primary input contract; any raw ``*_copy1``
    # physical inputs remain treatment-only implementation details.
    if isinstance(profile_data.get("dynamic_inputs"), list):
        updates["dynamic_inputs"] = [
            str(value).strip()
            for value in profile_data["dynamic_inputs"]
            if str(value).strip()
        ]
    if isinstance(profile_data.get("static_attributes"), list):
        updates["static_attributes"] = [
            str(value).strip()
            for value in profile_data["static_attributes"]
            if str(value).strip()
        ]
    return data_config.model_copy(update=updates) if updates else data_config


def _create_thread_safe_progress_callback(progress_display, loop, live_holder=None):
    """Create a progress callback that only mutates display state on the main event loop."""

    def apply_update(state: WorkflowState):
        snapshot = state.model_copy(deep=True) if hasattr(state, "model_copy") else state
        progress_display.update(snapshot)
        if live_holder is not None:
            live_holder["external_output_active"] = bool(
                getattr(snapshot, "external_output_active", False)
            )

    def progress_callback(state: WorkflowState):
        if threading.current_thread() is threading.main_thread():
            apply_update(state)
        else:
            loop.call_soon_threadsafe(apply_update, state)

    return progress_callback


@click.group()
@click.version_option(version="0.1.0", prog_name="has")
def main():
    """
    HydroAutoScientist - AI Scientist for Hydrological Model Design.

    A multi-agent system for automatic architecture search in the
    hybrid space of mechanistic and data-driven rainfall-runoff models.
    """
    pass


@main.group(name="tensorboard")
def tensorboard_cmd():
    """Start TensorBoard for task workspaces."""
    pass


@main.group(name="dataset")
def dataset_cmd():
    """Analyze dataset-level capabilities."""
    pass


@dataset_cmd.command("analyze")
@click.option("--dataset", default=None, help="Dataset name. Defaults to project config.")
@click.option("--data-dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="Dataset directory. Defaults to configured data path.")
@click.option("--forcing", "forcings", multiple=True, help="Forcing product to inspect. Can be passed multiple times.")
@click.option("--refresh", is_flag=True, help="Refresh the cached dataset summary.")
def dataset_analyze(dataset: Optional[str], data_dir: Optional[Path], forcings: tuple[str, ...], refresh: bool):
    """Analyze a full dataset directory and cache its capability summary."""
    settings = get_settings()
    store = DatasetCapabilityStore(settings=settings)
    dataset_name = str(dataset or settings.default_dataset).strip().lower()
    resolved_data_dir = store.resolve_data_dir(data_dir)
    forcing_list = list(forcings) or list(settings.default_forcings or [])

    summary = store.get_or_analyze(
        dataset=dataset_name,
        data_dir=resolved_data_dir,
        forcings=forcing_list,
        config_dynamic_inputs=settings.get_project_config("defaults", "data", "dynamic_inputs", default=[]),
        config_static_attributes=settings.get_project_config("defaults", "data", "static_attributes", default=[]),
        refresh=refresh,
    )
    cache_path = store.cache_path(dataset_name, resolved_data_dir, forcing_list)

    table = Table(title="Dataset Capability Summary")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Dataset", str(summary.get("dataset") or ""))
    table.add_row("Data Dir", str(summary.get("data_dir") or ""))
    table.add_row("Forcings", ", ".join(summary.get("forcings") or []) or "none")
    table.add_row("Dynamic Inputs", ", ".join(summary.get("dynamic_inputs") or []) or "none")
    table.add_row("Static Attributes", str(len(summary.get("static_attributes") or [])))
    table.add_row("Static Features", ", ".join(sorted((summary.get("static_feature_capabilities") or {}).keys())) or "none")
    table.add_row("Targets", ", ".join(summary.get("target_variables") or []) or "none")
    table.add_row("Basin Count", str(summary.get("basin_count") or 0))
    table.add_row("Status", str(summary.get("status") or ""))
    table.add_row("Issues", ", ".join(summary.get("issues") or []) or "none")
    console.print(table)
    console.print(f"[dim]Cached summary: {cache_path}[/dim]")


@tensorboard_cmd.command("latest")
@click.option("--port", default=6006, type=int, help="Preferred TensorBoard port.")
@click.option("--host", default="127.0.0.1", help="TensorBoard host.")
@click.option("--reload-interval", default=5, type=int, help="TensorBoard reload interval in seconds.")
@click.option("--no-open", is_flag=True, help="Start TensorBoard without opening a browser.")
def tensorboard_latest(port: int, host: str, reload_interval: int, no_open: bool):
    """Start TensorBoard for the most recently modified task directory."""
    settings = get_settings()
    task_workspace = _latest_task_workspace(settings)
    if task_workspace is None:
        console.print(f"[red]No task directories found in {settings.tasks_path}[/red]")
        sys.exit(1)

    session = _start_tensorboard_for_task(
        task_workspace,
        settings,
        host=host,
        port=port,
        reload_interval=reload_interval,
        auto_open=not no_open,
    )
    if session is None:
        sys.exit(1)
    console.print(f"[dim]Logdir: {task_workspace}[/dim]")


@tensorboard_cmd.command("task")
@click.argument("task_name")
@click.option("--port", default=6006, type=int, help="Preferred TensorBoard port.")
@click.option("--host", default="127.0.0.1", help="TensorBoard host.")
@click.option("--reload-interval", default=5, type=int, help="TensorBoard reload interval in seconds.")
@click.option("--no-open", is_flag=True, help="Start TensorBoard without opening a browser.")
def tensorboard_task(task_name: str, port: int, host: str, reload_interval: int, no_open: bool):
    """Start TensorBoard for a named task directory."""
    settings = get_settings()
    task_workspace = settings.tasks_path / task_name
    if not task_workspace.exists():
        console.print(f"[red]Task '{task_name}' not found: {task_workspace}[/red]")
        sys.exit(1)

    session = _start_tensorboard_for_task(
        task_workspace,
        settings,
        host=host,
        port=port,
        reload_interval=reload_interval,
        auto_open=not no_open,
    )
    if session is None:
        sys.exit(1)
    console.print(f"[dim]Logdir: {task_workspace}[/dim]")


@tensorboard_cmd.command("stop")
@click.argument("task_name", required=False)
@click.option("--pid", "target_pid", type=int, help="Stop a specific TensorBoard process id.")
@click.option("--all", "stop_all", is_flag=True, help="Stop all TensorBoard sessions started by HAS.")
def tensorboard_stop(task_name: Optional[str], target_pid: Optional[int], stop_all: bool):
    """Stop TensorBoard sessions previously started by HAS."""
    settings = get_settings()
    sessions = _load_tensorboard_sessions(settings)
    if not sessions:
        console.print("[yellow]No recorded TensorBoard sessions found.[/yellow]")
        sys.exit(1)

    selected: list[dict[str, Any]]
    if stop_all:
        selected = list(sessions)
    elif target_pid is not None:
        selected = [item for item in sessions if _tensorboard_session_pid(item) == target_pid]
    elif task_name:
        task_workspace = (Path(settings.tasks_path) / task_name).resolve()
        selected = [
            item for item in sessions
            if Path(str(item.get("logdir", ""))).resolve() == task_workspace
        ]
    else:
        selected = [max(sessions, key=lambda item: str(item.get("started_at", "")))]

    if not selected:
        console.print("[yellow]No matching TensorBoard sessions found.[/yellow]")
        sys.exit(1)

    stopped_pids: set[int] = set()
    failed_pids: set[int] = set()
    selected_ids = {id(item) for item in selected}
    remaining: list[dict[str, Any]] = []

    for item in sessions:
        pid = _tensorboard_session_pid(item)
        if id(item) not in selected_ids:
            remaining.append(item)
            continue
        if pid is None:
            continue
        if _terminate_process(pid):
            stopped_pids.add(pid)
        else:
            failed_pids.add(pid)
            remaining.append(item)

    _save_tensorboard_sessions(settings, remaining)

    if stopped_pids:
        pid_list = ", ".join(str(pid) for pid in sorted(stopped_pids))
        console.print(f"[green]Stopped TensorBoard process(es): {pid_list}[/green]")
    if failed_pids:
        pid_list = ", ".join(str(pid) for pid in sorted(failed_pids))
        console.print(f"[red]Could not stop TensorBoard process(es): {pid_list}[/red]")
        sys.exit(1)


@main.command()
@click.argument("task_name", required=False)
@click.option("--wizard", "-w", is_flag=True, help="Detailed wizard mode with more options")
def run(task_name: Optional[str] = None, wizard: bool = False):
    """
    Run a modeling task with form-based input and real-time progress.

    TASK_NAME: Optional existing task name to run. If not provided,
    creates a new task through interactive form.
    """
    asyncio.run(_async_run(task_name, wizard))


async def _async_run(task_name: Optional[str], wizard: bool):
    """Async implementation of run command."""
    settings = get_settings()

    try:
        navigator = NavigatorAgent(settings=settings)
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        console.print("Set DEEPSEEK_API_KEY environment variable before starting.")
        sys.exit(1)

    # If task_name provided, check if it exists
    if task_name:
        task_path = settings.tasks_path / task_name
        if not task_path.exists():
            console.print(f"[red]Task '{task_name}' not found[/red]")
            console.print(f"[dim]Available tasks:[/dim]")
            _list_tasks(settings)
            sys.exit(1)

        # Load existing task config
        config_path = task_path / "task_config.yaml"
        if config_path.exists():
            from ruamel.yaml import YAML
            yaml = YAML()
            with open(config_path, encoding="utf-8") as f:
                config_data = yaml.load(f)
            task_config = _parse_existing_config(config_data)
            console.print(f"[green]Loaded task config from {task_name}[/green]")
        else:
            console.print(f"[yellow]No config found, using defaults[/yellow]")
            task_config = TaskConfig(task_type="runoff_prediction")
    else:
        # Collect task config through form
        console.print(Panel.fit(
            "[bold cyan]HydroAutoScientist - Task Configuration[/bold cyan]\n"
            "Fill in the required fields to create a modeling task.",
            title="New Task",
        ))
        task_name, task_config = _collect_task_config(wizard)

    # Show summary and confirm
    _show_config_summary(task_name, task_config)

    if not Confirm.ask("\n[bold]Ready to start task?[/bold]", default=True):
        console.print("[yellow]Task cancelled.[/yellow]")
        return

    # Run workflow with progress display
    console.print("\n[bold cyan]Starting workflow...[/]\n")

    # Create progress display
    progress_display = ProgressDisplay(task_name)
    loop = asyncio.get_running_loop()
    live_holder = {"live": None, "external_output_active": False}
    progress_callback = _create_thread_safe_progress_callback(progress_display, loop, live_holder=live_holder)
    navigator.set_progress_callback(progress_callback)

    task = None
    results = None
    try:
        with Live(progress_display, refresh_per_second=4, console=console) as live:
            live_holder["live"] = live
            task, results = await navigator.run_workflow(
                task_config=task_config,
                task_name=task_name,
                progress_callback=progress_callback,
            )
    except KeyboardInterrupt:
        console.print("\n[yellow]Workflow interrupted by user[/yellow]")
        partial = navigator.build_partial_results(
            status="interrupted",
            error="Workflow interrupted by user",
        )
        if partial is not None:
            task, results = partial
            _show_final_results(results)
            _save_summary_if_possible(task, results)
        await navigator.shutdown()
        return

    # Show final results
    if results is not None:
        _show_final_results(results)
        _save_summary_if_possible(task, results)

    await navigator.shutdown()


@main.command()
@click.argument("target", required=False, default="latest")
@click.option("--yes", "-y", is_flag=True, help="Resume without confirmation")
def resume(target: str = "latest", yes: bool = False):
    """
    Resume an interrupted task from a workflow checkpoint.

    TARGET may be "latest", a task name, or a task workspace path.
    """
    asyncio.run(_async_resume(target, yes))


async def _async_resume(target: str = "latest", yes: bool = False):
    """Async implementation of resume command."""
    settings = get_settings()
    try:
        navigator = NavigatorAgent(settings=settings)
        checkpoint = navigator.get_resume_checkpoint(target)
    except ValueError as e:
        console.print(f"[red]Error: {e}[/red]")
        console.print("Set DEEPSEEK_API_KEY environment variable before starting.")
        sys.exit(1)
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    console.print(Panel.fit(
        "\n".join([
            f"[bold]Task:[/bold] {checkpoint.task_name}",
            f"[bold]Workspace:[/bold] {checkpoint.task_workspace}",
            f"[bold]Status:[/bold] {checkpoint.status}",
            f"[bold]Phase:[/bold] {checkpoint.phase}",
            f"[bold]Step:[/bold] {checkpoint.iteration}",
        ]),
        title="Resume Checkpoint",
    ))
    if checkpoint.status not in {"running", "interrupted"}:
        console.print(f"[yellow]Task is {checkpoint.status}; nothing to resume.[/yellow]")
        return
    if not yes and not Confirm.ask("\n[bold]Resume this task?[/bold]", default=True):
        console.print("[yellow]Resume cancelled.[/yellow]")
        return

    progress_display = ProgressDisplay(checkpoint.task_name)
    progress_display.load_state(checkpoint.workflow_state)
    loop = asyncio.get_running_loop()
    live_holder = {"live": None, "external_output_active": False}
    progress_callback = _create_thread_safe_progress_callback(progress_display, loop, live_holder=live_holder)
    navigator.set_progress_callback(progress_callback)

    task = None
    results = None
    try:
        with Live(progress_display, refresh_per_second=4, console=console) as live:
            live_holder["live"] = live
            task, results = await navigator.resume_workflow(
                target,
                progress_callback=progress_callback,
            )
    except KeyboardInterrupt:
        console.print("\n[yellow]Workflow interrupted by user[/yellow]")
        partial = navigator.build_partial_results(
            status="interrupted",
            error="Workflow interrupted by user",
        )
        if partial is not None:
            task, results = partial
            _show_final_results(results)
            _save_summary_if_possible(task, results)
        await navigator.shutdown()
        return

    if results is not None:
        _show_final_results(results)
        _save_summary_if_possible(task, results)

    await navigator.shutdown()


def _collect_task_config(wizard: bool = False) -> tuple:
    """
    Collect task configuration through interactive form.

    Returns
    -------
    tuple
        (task_name, TaskConfig)
    """
    settings = get_settings()
    default_data_config = DataConfig()
    default_time_scale = settings.default_time_scale
    default_dataset = settings.default_dataset
    profiles = _run_profiles(settings)

    console.print("\n[bold]Step 1: Basic Information[/bold]\n")

    # Task name
    task_name = Prompt.ask(
        "[cyan]Task Name[/cyan]",
        default=f"task_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

    profile_name = _select_choice(
        "[cyan]Run Profile[/cyan]",
        list(profiles.keys()),
        default="full" if "full" in profiles else next(iter(profiles)),
    )
    selected_profile = profiles.get(profile_name, {})
    profile_description = str(selected_profile.get("description") or "").strip()
    if profile_description:
        console.print(f"[dim]{profile_description}[/dim]")
    if selected_profile.get("fallback_marker"):
        console.print(f"[yellow][{selected_profile['fallback_marker']}] Using built-in run profiles because no project profiles were configured.[/yellow]")

    task_type = _select_choice(
        "[cyan]Task Type[/cyan]",
        SUPPORTED_TASK_TYPES,
        default="runoff_prediction",
    )
    research_notes = Prompt.ask(
        "[cyan]Research Notes[/cyan] [dim](optional scientific hints; leave blank to let the LLM choose the architecture)[/dim]",
        default="",
    )

    console.print("\n[bold]Step 2: Date Range[/bold]\n")

    # Use default date range?
    use_default_dates = Confirm.ask(
        "[cyan]Use default CAMELS date range?[/cyan]\n"
        f"[dim]  Train:      {default_data_config.train_start_date} - {default_data_config.train_end_date}\n"
        f"[dim]  Validation: {default_data_config.validation_start_date} - {default_data_config.validation_end_date}\n"
        f"[dim]  Test:       {default_data_config.test_start_date} - {default_data_config.test_end_date}[/dim]",
        default=True
    )

    if use_default_dates:
        data_config = DataConfig()  # Use model defaults
    else:
        console.print("[dim]Format: DD/MM/YYYY[/dim]")
        train_start = Prompt.ask("Train Start Date", default=str(default_data_config.train_start_date))
        train_end = Prompt.ask("Train End Date", default=str(default_data_config.train_end_date))
        val_start = Prompt.ask("Validation Start Date", default=str(default_data_config.validation_start_date))
        val_end = Prompt.ask("Validation End Date", default=str(default_data_config.validation_end_date))
        test_start = Prompt.ask("Test Start Date", default=str(default_data_config.test_start_date))
        test_end = Prompt.ask("Test End Date", default=str(default_data_config.test_end_date))

        data_config = DataConfig(
            train_start_date=train_start,
            train_end_date=train_end,
            validation_start_date=val_start,
            validation_end_date=val_end,
            test_start_date=test_start,
            test_end_date=test_end,
        )
    data_config = _apply_profile_to_data_config(data_config, selected_profile)

    console.print("\n[bold]Step 3: Step Budget[/bold]\n")
    console.print("[dim]Workflow continuation is controlled by step count. Metrics are still recorded automatically for analysis and ranking.[/dim]\n")

    profile_constraints = _profile_constraints(profile_name, selected_profile)
    default_max_iterations = profile_constraints.get(
        "max_iterations",
        settings.get_agent_config("navigator").get("max_iterations", 2),
    )
    max_iterations_raw = Prompt.ask(
        "[cyan]Max Search Rounds[/cyan] [dim](0 means no round cap)[/dim]",
        default=str(default_max_iterations),
    )
    try:
        max_iterations = int(max_iterations_raw)
    except ValueError:
        max_iterations = int(default_max_iterations)

    # Wizard mode: additional options
    if wizard:
        console.print("\n[bold]Wizard: Additional Options[/bold]\n")

        time_scale = _select_choice(
            "[cyan]Time Scale[/cyan]",
            ["daily", "hourly", "monthly"],
            default=str(selected_profile.get("time_scale") or default_time_scale),
        )

        dataset = _select_choice(
            "[cyan]Dataset[/cyan]",
            ["camels_us", "caravan", "camels_gb"],
            default=data_config.dataset or default_dataset,
        )

        data_config.dataset = dataset
    else:
        time_scale = str(selected_profile.get("time_scale") or default_time_scale)

    constraints = {**profile_constraints, "max_iterations": str(max_iterations)}

    # Build TaskConfig
    task_config = TaskConfig(
        task_type=task_type,
        research_notes=research_notes,
        time_scale=time_scale,
        data_config=data_config,
        constraints=constraints,
    )

    return task_name, task_config


def _show_config_summary(task_name: str, config: TaskConfig):
    """Show configuration summary before starting."""
    table = Table(title="Task Configuration Summary", show_header=False)
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Task Name", task_name)
    run_profile = (config.constraints or {}).get("run_profile")
    if run_profile:
        table.add_row("Run Profile", str(run_profile))
    table.add_row("Task Type", config.task_type)
    table.add_row("Research Notes", config.research_notes or "-")
    table.add_row("Time Scale", config.time_scale)
    max_iterations = (config.constraints or {}).get("max_iterations")
    if max_iterations is not None:
        step_text = "no step cap" if str(max_iterations) == "0" else str(max_iterations)
        table.add_row("Max Search Rounds", step_text)
    closeout_iterations = (config.constraints or {}).get("closeout_iterations")
    if closeout_iterations not in (None, "", "0", 0):
        table.add_row("Close-out Rounds", str(closeout_iterations))

    if config.data_config.train_start_date:
        table.add_row(
            "Train Period",
            f"{config.data_config.train_start_date} - {config.data_config.train_end_date}"
        )
        table.add_row(
            "Validation Period",
            f"{config.data_config.validation_start_date} - {config.data_config.validation_end_date}"
        )
        table.add_row(
            "Test Period",
            f"{config.data_config.test_start_date} - {config.data_config.test_end_date}"
        )
    if config.data_config.data_dir:
        table.add_row("Data Dir", str(config.data_config.data_dir))
    else:
        table.add_row("Data Dir", str(get_settings().data_path))
    if config.data_config.basin_file:
        table.add_row("Basin File", str(config.data_config.basin_file))

    override_keys = [
        key.replace("_override", "")
        for key in sorted((config.constraints or {}).keys())
        if key.endswith("_override")
    ]
    if override_keys:
        table.add_row("Profile Overrides", ", ".join(override_keys))

    console.print(table)


def _parse_existing_config(config_data: dict) -> TaskConfig:
    """Parse existing task config from YAML."""
    default_data_config = DataConfig()
    constraints = config_data.get("constraints", {}) or {}
    data_payload = default_data_config.model_dump()
    data_payload.update(config_data.get("data_config", {}) or {})
    data_config = DataConfig(**data_payload)

    return TaskConfig(
        task_type=config_data.get("task_type", ""),
        research_notes=config_data.get("research_notes", ""),
        objective=config_data.get("objective", "Hydrological modeling"),
        time_scale=config_data.get("time_scale", get_settings().default_time_scale),
        data_config=data_config,
        model_type_preference=config_data.get("model_type_preference"),
        constraints=constraints,
    )


class ProgressDisplay:
    """Real-time progress display for workflow."""

    def __init__(self, task_name: str):
        self.task_name = task_name
        self.state: Optional[WorkflowState] = None
        self.show_logs = True
        self.log_line_count = 6
        self._settings = get_settings()

    def update(self, state: WorkflowState):
        """Update state."""
        self.state = state

    def load_state(self, state: WorkflowState):
        """Load a restored workflow state before live rendering resumes."""
        self.state = state

    def __rich__(self) -> Panel:
        """Render progress panel (called by Live)."""
        return self.render()

    def render(self) -> Panel:
        """Render progress panel."""
        if self.state is None:
            return Panel(
                "[yellow]Waiting for workflow to start...[/yellow]",
                title="[bold cyan]Task Progress[/bold cyan]",
                border_style="cyan",
            )

        terminal_width = max(60, console.size.width)
        action_width = max(24, terminal_width - 34)
        current_width = max(30, terminal_width - 18)
        log_width = max(28, terminal_width - 24)

        agent_lines = []
        for agent_name in [AgentName.NAVIGATOR, AgentName.PLANNER, AgentName.EXPERIMENTER, AgentName.EVALUATOR]:
            agent = self.state.agents[agent_name]
            status_icon = self._get_status_icon(agent.status)
            model_name = self._get_agent_model_name(agent_name)
            action = self._truncate(agent.action or "Waiting", action_width)
            step_text = f"step {agent.iteration}" if agent.iteration else "setup"
            iteration_label = escape(f"[{step_text:>7}]")
            agent_lines.append(f"{status_icon} {agent_name.value:12} ({model_name}) {iteration_label} -> {action}")
            result = self._latest_agent_result(agent_name)
            if result:
                agent_lines.append(f"   {'':12} {'':>18} result: {self._truncate(result, action_width)}")

        agent_block = "\n".join(agent_lines)
        content_lines = [
            f"[bold]Task:[/bold] {self.task_name} ({self.state.task_id})",
            f"[bold]Status:[/bold] {self._get_status_color(self.state.status)}",
            f"[bold]Step:[/bold] {self.state.current_iteration}",
            "",
            "[dim]Agent Pipeline[/dim]",
            agent_block,
            "",
            f"[bold]Current:[/bold] {self._truncate(self.state.current_step, current_width)}",
            f"[bold]Elapsed:[/bold] {self.state.get_elapsed_str()}",
        ]

        if self.state.current_training_setup:
            setup = self.state.current_training_setup
            content_lines.extend([
                "",
                "[dim]Training Setup[/dim]",
                self._truncate(f"model={setup.get('model', '-')}", current_width),
                self._truncate(
                    f"epochs={setup.get('epochs', '-')}  batch={setup.get('batch_size', '-')}  seq={setup.get('seq_length', '-')}",
                    current_width,
                ),
                self._truncate(
                    f"hidden={setup.get('hidden_size', '-')}  lr={setup.get('learning_rate', '-')}",
                    current_width,
                ),
            ])

        if self.state.current_training_metrics:
            metrics = self.state.current_training_metrics
            parts = []
            if metrics.get("epoch") is not None:
                parts.append(f"epoch={metrics.get('epoch')}")
            if metrics.get("train_loss") is not None:
                parts.append(f"train_loss={float(metrics.get('train_loss')):.4f}")
            if metrics.get("val_loss") is not None:
                parts.append(f"val_loss={float(metrics.get('val_loss')):.4f}")
            if metrics.get("val_nse") is not None:
                parts.append(f"val_nse={float(metrics.get('val_nse')):.4f}")
            if parts:
                content_lines.extend([
                    "",
                    "[dim]Training Metrics[/dim]",
                    self._truncate("  ".join(parts), current_width),
                ])

        if self.state.current_nh_status:
            content_lines.extend([
                "",
                "[dim]NH Status[/dim]",
                self._truncate(self.state.current_nh_status, current_width),
            ])

        content_lines.append("")
        content_lines.append("[dim]Search Tree[/dim]")
        content_lines.extend(self._render_search_tree(self.state.search_tree_snapshot, current_width))

        memory_lines = self._render_memory_evidence(self.state.memory_evidence_snapshot, current_width)
        if memory_lines:
            content_lines.append("")
            content_lines.append("[dim]Memory Evidence[/dim]")
            content_lines.extend(memory_lines)

        if self.show_logs and self.state.log_entries:
            content_lines.append("")
            content_lines.append("[dim]Recent Logs[/dim]")
            recent_logs = self.state.get_recent_logs(self.log_line_count)
            padded_logs = ([None] * max(0, self.log_line_count - len(recent_logs))) + recent_logs
            for log in padded_logs:
                if log is None:
                    content_lines.append(" ")
                    continue
                ts = log.get("timestamp")
                if isinstance(ts, datetime):
                    timestamp = ts.strftime("%H:%M:%S")
                elif isinstance(ts, str):
                    timestamp = datetime.fromisoformat(ts).strftime("%H:%M:%S")
                else:
                    timestamp = "??:??:??"
                level = log.get("level", "INFO")
                level_color = {"INFO": "white", "WARN": "yellow", "ERROR": "red"}.get(level, "white")
                message = self._truncate(log.get("message", ""), log_width)
                content_lines.append(
                    f"[dim]{timestamp}[/dim] [{level_color}]{log.get('agent', 'Unknown')}[/{level_color}]: {message}"
                )

        content_lines.append("")
        content_lines.append("[dim][Ctrl+C] Pause[/dim]")

        return Panel(
            "\n".join(content_lines),
            title="[bold cyan]Task Progress[/bold cyan]",
            border_style="cyan",
        )

    def _get_status_icon(self, status: AgentStateStatus) -> str:
        """Get icon for agent status."""
        icons = {
            AgentStateStatus.WAITING: "[dim]-[/dim]",
            AgentStateStatus.RUNNING: "[yellow]>[/yellow]",
            AgentStateStatus.COMPLETED: "[green]OK[/green]",
            AgentStateStatus.FAILED: "[red]X[/red]",
            AgentStateStatus.SKIPPED: "[dim]-[/dim]",
        }
        return icons.get(status, "-")

    def _get_status_color(self, status: str) -> str:
        """Get colored status text."""
        colors = {
            "pending": "[dim]pending[/dim]",
            "running": "[yellow]running[/yellow]",
            "completed": "[green]completed[/green]",
            "failed": "[red]failed[/red]",
        }
        return colors.get(status, status)

    def _get_agent_model_name(self, agent_name: AgentName) -> str:
        """Resolve configured LLM model name for an agent display row."""
        key = agent_name.value.lower()
        try:
            model = self._settings.get_llm_model_for_agent(key)
        except Exception:
            return "unknown"
        return str(model or "unknown")

    def _latest_agent_result(self, agent_name: AgentName) -> Optional[str]:
        """Return the latest compact result for an agent."""
        if not self.state:
            return None
        agent_value = agent_name.value
        for entry in reversed(self.state.agent_result_entries):
            if entry.get("agent") == agent_value:
                return str(entry.get("message") or "")
        return None

    def _render_memory_evidence(self, packet: Optional[Dict[str, Any]], width: int) -> List[str]:
        section = summarize_memory_evidence_for_prompt(packet or {}, max_priors=2, max_gaps=2)
        if not section:
            return []
        lines = []
        for line in section.splitlines():
            if line == "## Memory Evidence":
                continue
            if line.startswith("Use Memory Evidence"):
                continue
            lines.append(self._truncate(line.lstrip("- "), width))
        return lines

    def _render_search_tree(
        self,
        search_tree: Optional[Dict[str, Any]],
        width: int,
        *,
        max_node_lines: int = 22,
    ) -> List[str]:
        """Render a compact value-guided search tree.

        Set *max_node_lines* to a large number for the final summary
        so that every level of the tree is shown.
        """
        nodes = (search_tree or {}).get("nodes") if isinstance(search_tree, dict) else None
        if not isinstance(nodes, dict) or not nodes:
            return ["Search Tree: waiting for Planner hypotheses..."]

        root_id = str((search_tree or {}).get("root_id") or "root")
        active_id = (search_tree or {}).get("active_node_id")
        best_id = (search_tree or {}).get("best_metric_node_id") or (search_tree or {}).get("best_node_id")
        children_by_parent: Dict[Optional[str], List[Dict[str, Any]]] = {}
        for node in nodes.values():
            if not isinstance(node, dict):
                continue
            parent_id = node.get("parent_id")
            children_by_parent.setdefault(parent_id, []).append(node)
        for children in children_by_parent.values():
            children.sort(
                key=lambda node: (
                    str(node.get("created_at") or ""),
                    str(node.get("node_id") or ""),
                )
            )

        alias_by_node = self._search_tree_aliases(root_id, nodes, children_by_parent)
        important_ids = self._important_search_tree_node_ids(search_tree)
        lines: List[str] = []
        rendered_count = 0

        def should_show(node: Dict[str, Any], depth: int) -> bool:
            node_id = node.get("node_id")
            if depth <= 3:
                return True
            if node_id in important_ids:
                return True
            return self._search_node_status(node) in {"pruned", "hard_pruned", "redesign_failed", "failed", "stopped", "terminal"}

        def visit(node: Dict[str, Any], prefix: str, connector: str, depth: int) -> None:
            nonlocal rendered_count
            node_id = str(node.get("node_id") or "")
            force_show = node_id in important_ids or depth <= 3
            if rendered_count >= max_node_lines and not force_show:
                return
            line_prefix = f"{prefix}{connector}" if connector else ""
            continuation_prefix = prefix + ("|  " if connector == "|- " else "   ") if connector else ""
            node_text = self._format_search_tree_node(node, active_id, best_id, alias_by_node)
            lines.extend(self._wrap_search_tree_line(line_prefix, node_text, continuation_prefix, width))
            rendered_count += 1

            children = children_by_parent.get(node_id, [])
            visible_children = [child for child in children if should_show(child, depth + 1)]
            hidden_count = max(0, len(children) - len(visible_children))
            for index, child in enumerate(visible_children):
                is_last_child = index == len(visible_children) - 1 and hidden_count == 0
                child_connector = "`- " if is_last_child else "|- "
                child_prefix = prefix + ("   " if connector == "`- " else "|  ") if connector else ""
                visit(child, child_prefix, child_connector, depth + 1)
            if hidden_count:
                hidden_prefix = continuation_prefix if connector else ""
                lines.append(f"{hidden_prefix}`- [dim][+{hidden_count}][/dim]")

        root = nodes.get(root_id) or {
            "node_id": root_id,
            "path_id": "root",
            "status": "active",
        }
        visit(root, "", "", 0)
        return lines

    def _search_tree_aliases(
        self,
        root_id: str,
        nodes: Dict[str, Any],
        children_by_parent: Dict[Optional[str], List[Dict[str, Any]]],
    ) -> Dict[str, str]:
        """Assign short, reproducible aliases to every search-tree node.

        Aliases are continuous across same-depth siblings so that
        ``a1 → b1,b2,b3  a2 → b4,b5`` rather than resetting to ``b1`` for
        each parent.
        """
        aliases = {root_id: "root"}
        # Global per-depth counter: depth 1→a1,a2,…  depth 2→b1,b2,… etc.
        depth_next: Dict[int, int] = {d: 1 for d in range(1, 12)}
        prefix_map = {d: chr(ord("a") + d - 1) for d in range(1, 27)}

        def visit(node_id: str, depth: int) -> None:
            for child in children_by_parent.get(node_id, []):
                child_id = str(child.get("node_id") or "")
                if not child_id:
                    continue
                child_depth = depth + 1
                alias_num = depth_next.get(child_depth, 1)
                prefix = prefix_map.get(child_depth, "z")
                aliases[child_id] = f"{prefix}{alias_num}"
                depth_next[child_depth] = alias_num + 1
                visit(child_id, child_depth)

        visit(root_id, 0)
        return aliases

    def _wrap_search_tree_line(
        self,
        initial_prefix: str,
        text: str,
        continuation_prefix: str,
        width: int,
    ) -> List[str]:
        limit = max(36, int(width or 80))
        words = text.split()
        if not words:
            return [initial_prefix.rstrip()]

        lines: List[str] = []
        prefix = initial_prefix
        current = prefix
        for word in words:
            if not current.strip() or current.endswith(" "):
                candidate = f"{current}{word}"
            else:
                candidate = f"{current} {word}"
            if self._visible_len(candidate) <= limit or current == prefix:
                current = candidate
                continue
            lines.append(current)
            prefix = continuation_prefix
            current = f"{prefix}{word}" if prefix else word
        lines.append(current)
        return lines

    def _visible_len(self, text: str) -> int:
        return len(re.sub(r"\[[^\]]+\]", "", text))

    def _important_search_tree_node_ids(self, search_tree: Dict[str, Any]) -> Set[str]:
        nodes = search_tree.get("nodes") or {}
        important = {
            str(node_id)
            for node_id in [
                search_tree.get("active_node_id"),
                search_tree.get("best_node_id"),
                search_tree.get("best_metric_node_id"),
                search_tree.get("best_value_node_id"),
            ]
            if node_id
        }
        for node_id in list(important):
            parent_id = (nodes.get(node_id) or {}).get("parent_id") if isinstance(nodes.get(node_id), dict) else None
            while parent_id:
                important.add(str(parent_id))
                parent = nodes.get(parent_id)
                parent_id = parent.get("parent_id") if isinstance(parent, dict) else None
        latest = self._latest_updated_search_node_id(nodes)
        if latest:
            important.add(latest)
        return important

    def _latest_updated_search_node_id(self, nodes: Dict[str, Any]) -> Optional[str]:
        latest_id = None
        latest_value = ""
        for node_id, node in nodes.items():
            if not isinstance(node, dict):
                continue
            updated_at = str(node.get("updated_at") or node.get("created_at") or "")
            if updated_at > latest_value:
                latest_value = updated_at
                latest_id = str(node_id)
        return latest_id

    def _format_search_tree_node(
        self,
        node: Dict[str, Any],
        active_id: Optional[str],
        best_id: Optional[str],
        alias_by_node: Dict[str, str],
    ) -> str:
        node_id = str(node.get("node_id") or "")
        label = alias_by_node.get(node_id) or str(node.get("path_id") or node_id or "-")
        markers = []
        if node_id and node_id == active_id:
            markers.append("[bold yellow]*[/bold yellow]")
        if node_id and node_id == best_id:
            markers.append("[green]best[/green]")
        status = self._search_node_status(node)
        if status in {"pruned", "hard_pruned", "failed"}:
            markers.append("[red]x[/red]")
        elif status in {"stopped", "terminal"}:
            markers.append("[blue]stop[/blue]")
        prefix = (" ".join(markers) + " ") if markers else ""
        parts = [
            f"{prefix}[bold]{label}[/bold]",
            f"[cyan]arch={self._search_tree_architecture_label(node)}[/cyan]",
            f"{self._format_search_tree_status(status)}",
            f"[magenta]NSE={self._format_float(self._search_node_nse(node))}[/magenta]",
            f"[green]value={self._format_float(node.get('value_score'))}[/green]",
            f"[dim]visits={int(node.get('visit_count') or 0)}[/dim]",
            f"[blue]priority={self._format_float(node.get('search_priority'))}[/blue]",
        ]
        return " ".join(parts)

    def _search_tree_architecture_label(self, node: Dict[str, Any]) -> str:
        for source in (node, node.get("hypothesis"), node.get("action_from_parent")):
            if not isinstance(source, dict):
                continue
            display_name = str(source.get("architecture_display_name") or "").strip()
            if display_name:
                return display_name
        return self._compact_architecture_label(node.get("architecture") or {})

    def _compact_architecture_label(self, architecture: Dict[str, Any]) -> str:
        body = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
        module_plan = body.get("module_plan") if isinstance(body.get("module_plan"), dict) else {}
        candidate_signature = (
            module_plan.get("candidate_signature")
            if isinstance(module_plan.get("candidate_signature"), dict)
            else {}
        )
        coupling_payload = body.get("coupling") if isinstance(body.get("coupling"), dict) else {}
        data_driven = (
            component_identity(body.get("data_driven_model"), "model_type")
            or component_identity(body.get("data_driven_backbone"))
            or component_identity(candidate_signature.get("data_driven_backbone"))
        )
        conceptual = (
            component_identity(body.get("conceptual_model"), "model_type")
            or component_identity(body.get("conceptual_module"))
            or component_identity(candidate_signature.get("conceptual_module"))
        )
        physics_module = (
            component_identity(body.get("physics_module"), "module_type", "model_type")
            or component_identity(body.get("physics_module_type"))
            or component_identity(candidate_signature.get("physics_module"))
        )
        coupling_object = (
            component_identity(coupling_payload.get("object"), "object")
            or component_identity(body.get("coupling_object"))
            or component_identity(candidate_signature.get("coupling_object"))
        )
        coupling_constraint_type = (
            component_identity(coupling_payload.get("constraint_type"), "constraint_type")
            or component_identity(body.get("coupling_constraint_type"))
            or component_identity(candidate_signature.get("coupling_constraint_type"))
        )
        physics_formula = (
            component_identity(body.get("physics_formula"))
            or component_identity(candidate_signature.get("physics_formula"))
            or physics_formula_token(physics_module, coupling_object, coupling_constraint_type)
        )
        coupling = (
            component_identity(body.get("coupling"), "strategy")
            or component_identity(body.get("coupling_strategy"))
            or component_identity(candidate_signature.get("coupling_strategy"))
        )
        return "_".join(
            canonical_component_token(value) or "none"
            for value in [data_driven, conceptual, physics_formula, coupling]
        )

    def _search_node_status(self, node: Dict[str, Any]) -> str:
        return str(node.get("status") or "-")

    def _format_search_tree_status(self, status: str) -> str:
        color = {
            "active": "yellow",
            "created": "yellow",
            "static_checked": "yellow",
            "proxy_evaluated": "green",
            "history_evaluated": "green",
            "proxy_equivalent": "green",
            "extended_proxy_evaluated": "green",
            "full_evaluated": "green",
            "pruned": "red",
            "hard_pruned": "red",
            "redesign_failed": "red",
            "failed": "red",
            "stopped": "blue",
            "terminal": "blue",
        }.get(str(status or "").strip().lower(), "white")
        return f"[{color}]status={status}[/{color}]"

    def _search_node_nse(self, node: Dict[str, Any]) -> Optional[Any]:
        metrics = node.get("metrics") if isinstance(node.get("metrics"), dict) else {}
        latest_metrics = node.get("latest_metrics") if isinstance(node.get("latest_metrics"), dict) else {}
        metric_snapshot = node.get("metric_snapshot") if isinstance(node.get("metric_snapshot"), dict) else {}
        return metrics.get("NSE") or latest_metrics.get("NSE") or metric_snapshot.get("NSE")

    def _format_float(self, value: Any) -> str:
        if value is None:
            return "-"
        try:
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return str(value)

    def _render_iteration_entry(self, entry: dict) -> list[str]:
        """Render one full, multiline iteration block for the live display."""
        iteration = entry.get("iteration", "-")
        lines = [f"Iter {iteration}"]
        if entry.get("workflow_phase"):
            lines.append(f"  Phase: {entry.get('workflow_phase')}")
        budget_parts = []
        if entry.get("budget_stage"):
            budget_parts.append(f"budget={entry.get('budget_stage')}")
        if entry.get("run_level") and entry.get("run_level") != entry.get("budget_stage"):
            budget_parts.append(f"run={entry.get('run_level')}")
        if entry.get("search_action"):
            budget_parts.append(f"search={entry.get('search_action')}")
        if entry.get("search_node"):
            budget_parts.append(f"node={entry.get('search_node')}")
        if entry.get("path"):
            budget_parts.append(f"path={entry.get('path')}")
        if budget_parts:
            lines.append(f"  Route: {' | '.join(str(part) for part in budget_parts)}")
        if entry.get("continue_gain") is not None or entry.get("redesign_gain") is not None:
            lines.append(
                "  Gain: continue={continue_gain} | redesign={redesign_gain} | route={gain_route}".format(
                    continue_gain=entry.get("continue_gain", "-"),
                    redesign_gain=entry.get("redesign_gain", "-"),
                    gain_route=entry.get("gain_route", "-"),
                )
            )

        parameter_text = str(entry.get("parameters") or "-").strip() or "-"
        parameter_changes = str(entry.get("parameter_changes") or "").strip()
        if parameter_changes and parameter_changes not in {"-", "none", "no_parameter_changes"}:
            parameter_text = f"{parameter_text} [yellow]changed: {parameter_changes}[/yellow]"
        for label, key in [
            ("Architecture", "architecture"),
            ("Parameters", "parameters"),
            ("Evidence", "evidence_role"),
            ("Evaluator Decision", "decision"),
            ("Value Decision", "value_decision"),
            ("Value", "path_value"),
            ("Suggestion", "suggestion"),
            ("Rationale", "reasoning"),
            ("Failure", "failure_summary"),
        ]:
            value = parameter_text if key == "parameters" else str(entry.get(key) or "").strip()
            if key == "path_value" and value and value != "-":
                confidence = entry.get("value_confidence")
                value = f"{value} confidence={confidence}" if confidence is not None else value
            if value and value != "-":
                lines.append(f"  {label}: {value}")
        return lines

    def _truncate(self, text: str, width: int) -> str:
        """Truncate text to a fixed width for stable Live rendering."""
        if len(text) <= width:
            return text
        return text[: width - 3] + "..."


def _show_final_results(results: dict):
    """Show final workflow results."""
    console.print("\n")

    log_path = results.get("log_path")
    if log_path:
        console.print(f"[dim]Log file: {log_path}[/dim]\n")

    status = results.get("status")
    if status == "failed":
        console.print(Panel(
            f"[red]Workflow failed[/red]\n"
            f"Error: {results.get('error', 'Unknown')}",
            title="[bold red]Result[/bold red]",
            border_style="red",
        ))
    elif status == "interrupted":
        console.print(Panel(
            f"[yellow]Workflow interrupted[/yellow]\n"
            f"Reason: {results.get('error', 'User interrupt')}",
            title="[bold yellow]Result[/bold yellow]",
            border_style="yellow",
        ))

    console.print(Panel(
        _build_final_overview_text(results),
        title="[bold cyan]Final Summary[/bold cyan]",
        border_style="cyan",
    ))

    iteration_rows = _build_iteration_summary_rows(results)
    search_tree = _load_summary_search_tree(None, results)
    if search_tree:
        tree_text = "\n".join(_render_summary_search_tree(search_tree, width=max(80, console.size.width - 8)))
        console.print(Panel(
            tree_text,
            title="[bold cyan]Search Tree Summary[/bold cyan]",
            border_style="cyan",
        ))
        best_details = _build_best_node_detail_lines(search_tree)
        if best_details:
            console.print(Panel(
                "\n".join(best_details),
                title="[bold green]Best Node Details[/bold green]",
                border_style="green",
            ))
    elif iteration_rows:
        table = Table(title="Step Summary", expand=True)
        table.add_column("Step", style="dim", width=4, no_wrap=True)
        table.add_column("Path", style="magenta", width=14, overflow="ellipsis")
        table.add_column("Budget", style="yellow", width=12, overflow="ellipsis")
        table.add_column("Search", style="yellow", width=14, overflow="ellipsis")
        table.add_column("Evolution", style="magenta", width=12, overflow="ellipsis")
        table.add_column("Architecture", style="cyan", ratio=3, overflow="fold")
        table.add_column("Experiment", style="white", width=8, no_wrap=True)
        table.add_column("Validation", style="green", width=8, no_wrap=True)
        table.add_column("NSE", justify="right", width=8, no_wrap=True)
        table.add_column("\u0394NSE", justify="right", width=8, no_wrap=True)
        table.add_column("KGE", justify="right", width=8, no_wrap=True)
        table.add_column("Bias", justify="right", width=8, no_wrap=True)
        table.add_column("Decision", style="green", width=10, overflow="ellipsis")

        for row in iteration_rows:
            table.add_row(
                row["iteration"],
                row["path"],
                row["budget_stage"],
                row["search_action"],
                row["path_action"],
                row["architecture"],
                row["experiment"],
                row["validation"],
                row["nse"],
                row["delta_nse"],
                row["kge"],
                row["bias"],
                row["decision"],
            )

        console.print(table)

    suggestions = results.get("suggestions") or []
    reasoning = results.get("reasoning")
    if reasoning:
        console.print(f"\n[bold]Decision Rationale:[/bold]\n  {reasoning}")
    if suggestions:
        console.print("\n[bold]Evaluator Suggestions:[/bold]")
        for suggestion in suggestions:
            console.print(f"  - {suggestion}")

    if results.get("memory_path"):
        console.print(f"\n[dim]Memory file: {results.get('memory_path')}[/dim]")


def _save_summary_if_possible(task: Optional[Task], results: Optional[dict]) -> None:
    """Best-effort final summary persistence for success, failure, or interruption."""
    if task is None or results is None or task.workspace_path is None:
        return
    summary_path = _save_final_summary(task.workspace_path, results)
    results["final_summary_path"] = str(summary_path)
    write_task_manifest(task)
    console.print(f"[dim]Final summary saved to: {summary_path}[/dim]")


def _save_final_summary(task_workspace: Path, results: dict) -> Path:
    """Persist final summary as markdown in the task workspace."""
    artifact_paths = ArtifactPaths.for_task(task_workspace)
    summary_path = artifact_paths.final_summary_path()
    search_tree = _load_summary_search_tree(task_workspace, results)
    results = _reconcile_summary_results_from_search_tree(results, search_tree)
    iteration_rows = _build_iteration_summary_rows(results)
    details_path = _save_iteration_details(task_workspace, results, iteration_rows) if iteration_rows else None
    count_details = _derive_summary_count_details(results, iteration_rows)
    total_iterations = count_details["total_iterations"]
    experiments_count = count_details["experiments_count"]
    lines = [
        "# Final Summary",
        "",
        f"- status: `{results.get('status', '-')}`",
        f"- total_iterations: `{total_iterations}`",
        f"- experiments_count: `{experiments_count}`",
        f"- attempted_experiment_dirs: `{count_details['attempted_experiment_dirs']}`",
        f"- trained_experiments_count: `{count_details['trained_experiments_count']}`",
        f"- skipped_duplicate_count: `{count_details['skipped_duplicate_count']}`",
        f"- evaluated_iterations_count: `{count_details['evaluated_iterations_count']}`",
        f"- final_decision: `{results.get('decision', '-')}`",
        f"- effective_decision: `{results.get('effective_decision', results.get('decision', '-'))}`",
        f"- stopped_reason: `{results.get('stopped_reason', '-')}`",
    ]
    if results.get("recommended_next_action"):
        lines.append(f"- recommended_next_action: `{results.get('recommended_next_action')}`")
    if results.get("evaluator_recommendation") and results.get("evaluator_recommendation") != results.get("decision"):
        lines.append(f"- evaluator_recommendation: `{results.get('evaluator_recommendation')}`")
    if results.get("transition_reason"):
        lines.append(f"- transition_reason: `{results.get('transition_reason')}`")
    temporal_audit = results.get("temporal_split_audit") if isinstance(results.get("temporal_split_audit"), dict) else {}
    if temporal_audit:
        lines.append(f"- temporal_split_status: `{temporal_audit.get('status') or '-'}`")
        if temporal_audit.get("status") == "backcasting_temporal_split":
            lines.append(f"- temporal_split_audit: {temporal_audit.get('message')}")
    if results.get("best_iteration") is not None:
        lines.append(f"- best_iteration: `{results.get('best_iteration')}`")
    if results.get("best_result_source"):
        lines.append(f"- best_result_source: `{results.get('best_result_source')}`")
    if results.get("best_trained_iteration") is not None:
        lines.append(f"- best_trained_iteration: `{results.get('best_trained_iteration')}`")
    if "historical_best_retained" in results:
        lines.append(f"- historical_best_retained: `{results.get('historical_best_retained')}`")
    if results.get("error"):
        lines.append(f"- error: `{results.get('error')}`")

    no_full_run_result = results.get("best_result_source") == "no_full_run_result"
    final_metrics = {} if no_full_run_result else (results.get("final_metrics") or {})
    best_metrics = {} if no_full_run_result else (results.get("best_metrics") or {})
    if best_metrics:
        lines.extend([
            "",
            "## Best Overall",
            "",
            f"- source: `{results.get('best_result_source') or 'trained_current_task'}`",
            f"- NSE: `{_format_metric(best_metrics.get('NSE'))}`",
            f"- KGE: `{_format_metric(best_metrics.get('KGE'))}`",
            f"- Bias: `{_format_metric(best_metrics.get('Bias', best_metrics.get('Beta-NSE')) )}`",
        ])
        if results.get("historical_best_retained"):
            source = results.get("historical_best_source") or {}
            source_bits = [
                f"path={source.get('path_id')}" if source.get("path_id") else "",
                f"fingerprint={source.get('fingerprint')}" if source.get("fingerprint") else "",
                f"experiment={source.get('experiment_id')}" if source.get("experiment_id") else "",
            ]
            source_text = ", ".join(bit for bit in source_bits if bit) or "historical memory"
            lines.extend([
                "",
                "Current task did not train a model that exceeded the retained historical best.",
                f"Retained source: `{source_text}`",
            ])
    best_trained_metrics = results.get("best_trained_metrics") or {}
    best_trained_duplicates_best = (
        best_trained_metrics
        and results.get("best_result_source") == "trained_current_task"
        and _format_metric(best_trained_metrics.get("NSE")) == _format_metric(best_metrics.get("NSE"))
        and _format_metric(best_trained_metrics.get("KGE")) == _format_metric(best_metrics.get("KGE"))
        and _format_metric(best_trained_metrics.get("Bias", best_trained_metrics.get("Beta-NSE"))) == _format_metric(best_metrics.get("Bias", best_metrics.get("Beta-NSE")))
    )
    if best_trained_metrics and not best_trained_duplicates_best:
        lines.extend([
            "",
            "## Best Trained This Task",
            "",
            f"- iteration: `{results.get('best_trained_iteration', '-')}`",
            f"- NSE: `{_format_metric(best_trained_metrics.get('NSE'))}`",
            f"- KGE: `{_format_metric(best_trained_metrics.get('KGE'))}`",
            f"- Bias: `{_format_metric(best_trained_metrics.get('Bias', best_trained_metrics.get('Beta-NSE')) )}`",
        ])
    if final_metrics:
        lines.extend([
            "",
            "## Final Metrics",
            "",
            f"- NSE: `{_format_metric(final_metrics.get('NSE'))}`",
            f"- KGE: `{_format_metric(final_metrics.get('KGE'))}`",
            f"- Bias: `{_format_metric(final_metrics.get('Bias', final_metrics.get('Beta-NSE')) )}`",
        ])
    elif no_full_run_result:
        lines.extend([
            "",
            "## Final Metrics",
            "",
            "No full-run result available.",
        ])
    memory_regime = _load_latest_memory_regime_check(task_workspace)
    if memory_regime:
        lines.extend([
            "",
            "## Memory Regime Check",
            "",
            f"- profile_label: `{memory_regime.get('profile_label', '-')}`",
            f"- computed_regime: `{memory_regime.get('computed_regime', '-')}`",
            f"- memory_regime: `{memory_regime.get('memory_regime', memory_regime.get('computed_regime', '-'))}`",
            f"- secondary_regimes: `{memory_regime.get('secondary_regimes', [])}`",
            f"- regime_profile_mismatch: `{memory_regime.get('regime_profile_mismatch', False)}`",
        ])
    failure_audit = _extract_failure_attribution_audit(results)
    if failure_audit:
        lines.extend([
            "",
            "## Failure Attribution Audit",
            "",
            f"- primary_cause: `{failure_audit.get('primary_cause', '-')}`",
            f"- confidence: `{failure_audit.get('confidence', '-')}`",
            f"- locked: `{failure_audit.get('locked', '-')}`",
            f"- observations: `{failure_audit.get('summary_tags') or []}`",
        ])
        targets = [
            item for item in list(failure_audit.get("intervention_targets") or [])
            if isinstance(item, dict)
        ]
        if targets:
            lines.append("- intervention_targets:")
            for target in targets[:4]:
                lines.append(
                    f"  - `{target.get('target') or '-'}` "
                    f"priority=`{target.get('priority', '-')}` "
                    f"reason=`{target.get('reason') or '-'}`"
                )
    if search_tree:
        result_sections = _build_search_tree_result_sections(search_tree)
        if result_sections:
            lines.extend([""])
            lines.extend(result_sections)
    if results.get("reasoning"):
        lines.extend([
            "",
            "## Decision Rationale",
            "",
            str(results.get("reasoning")),
        ])

    if search_tree:
        lines.extend([
            "",
            "## Search Tree Summary",
            "",
            "```text",
        ])
        lines.extend(_render_summary_search_tree(search_tree, width=120))
        lines.append("```")
        best_details = _build_best_node_detail_lines(search_tree)
        if best_details:
            lines.extend(["", "## Best Node Details", ""])
            lines.extend(best_details)
    elif iteration_rows:
        lines.extend([
            "",
            "## Step Details",
            "",
            "| Step | Path | Evolution | Architecture | Experiment | Validation | NSE | Delta NSE | KGE | Bias | Decision |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ])
        for row in iteration_rows:
            lines.append(
                f"| {_escape_markdown_table_cell(row['iteration'])} | {_escape_markdown_table_cell(row['path'])} | "
                f"{_escape_markdown_table_cell(row['path_action'])} | {_escape_markdown_table_cell(row['architecture'])} | "
                f"{_escape_markdown_table_cell(row['experiment'])} | {_escape_markdown_table_cell(row['validation'])} | "
                f"{_escape_markdown_table_cell(row['nse'])} | {_escape_markdown_table_cell(row['delta_nse'])} | "
                f"{_escape_markdown_table_cell(row['kge'])} | {_escape_markdown_table_cell(row['bias'])} | "
                f"{_escape_markdown_table_cell(row['decision'])} |"
            )
        decision_trace_rows = _build_decision_trace_rows(iteration_rows)
        if decision_trace_rows:
            lines.extend([
                "",
                "## Decision Trace",
                "",
                "| Step | Budget | Search Action | Search Node | Evidence | Value | Value Decision | Failure Summary |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ])
            for row in decision_trace_rows:
                lines.append(
                    f"| {_escape_markdown_table_cell(row['iteration'])} | "
                    f"{_escape_markdown_table_cell(row['budget_stage'])} | "
                    f"{_escape_markdown_table_cell(row['search_action'])} | "
                    f"{_escape_markdown_table_cell(row['search_node'])} | "
                    f"{_escape_markdown_table_cell(row['evidence_role'])} | "
                    f"{_escape_markdown_table_cell(row['value'])} | "
                    f"{_escape_markdown_table_cell(row['value_decision'])} | "
                    f"{_escape_markdown_table_cell(row['failure_summary'])} |"
                )
    if details_path:
        lines.extend([
            "",
            "## Step Details File",
            "",
            f"Full per-step configuration, evaluator rationale, and model artifact details: `{details_path.name}`",
        ])

    suggestions = results.get("suggestions") or []
    if suggestions:
        lines.extend(["", "## Evaluator Suggestions", ""])
        lines.extend([f"- {suggestion}" for suggestion in suggestions])

    if results.get("memory_path"):
        lines.extend(["", "## Memory File", "", str(results["memory_path"])])
    if results.get("value_guided_search_report_path"):
        lines.extend([
            "",
            "## Value-Guided Search",
            "",
            str(results["value_guided_search_report_path"]),
        ])

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def _extract_failure_attribution_audit(results: dict) -> dict:
    attribution = results.get("failure_attribution")
    observations = results.get("failure_observations")
    value_output = results.get("value_guided_output") if isinstance(results.get("value_guided_output"), dict) else {}
    if not isinstance(attribution, dict) or not attribution:
        diagnosis = value_output.get("diagnosis") if isinstance(value_output.get("diagnosis"), dict) else {}
        attribution = diagnosis.get("failure_attribution") if isinstance(diagnosis.get("failure_attribution"), dict) else {}
    if not isinstance(observations, dict) or not observations:
        observations = value_output.get("failure_observations") if isinstance(value_output.get("failure_observations"), dict) else {}
    if not isinstance(attribution, dict) or not attribution:
        return {}
    return {
        "primary_cause": attribution.get("primary_cause"),
        "confidence": attribution.get("confidence"),
        "locked": attribution.get("locked"),
        "intervention_targets": list(attribution.get("intervention_targets") or []),
        "summary_tags": list((observations or {}).get("summary_tags") or []),
    }


def _load_latest_memory_regime_check(task_workspace: Optional[Path]) -> Dict[str, Any]:
    if task_workspace is None:
        return {}
    artifact_paths = ArtifactPaths.for_task(Path(task_workspace))
    candidates = list(artifact_paths.debug_latest_dir().glob("memory_evidence_packet*.json"))
    legacy_outputs = Path(task_workspace) / "agent_outputs"
    if legacy_outputs.exists():
        candidates.extend(legacy_outputs.glob("memory_evidence_packet*.json"))
    for candidate in sorted(candidates, reverse=True):
        try:
            packet = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(packet, dict):
            continue
        profile = packet.get("basin_regime_profile") if isinstance(packet.get("basin_regime_profile"), dict) else {}
        context = packet.get("task_memory_context") if isinstance(packet.get("task_memory_context"), dict) else {}
        return {
            "profile_label": packet.get("profile_label") or context.get("run_profile"),
            "computed_regime": packet.get("computed_regime") or profile.get("regime_label"),
            "memory_regime": packet.get("memory_regime") or context.get("memory_regime"),
            "secondary_regimes": packet.get("secondary_regimes") or profile.get("secondary_regimes") or [],
            "regime_profile_mismatch": bool(packet.get("regime_profile_mismatch")),
        }
    return {}


def _load_summary_search_tree(task_workspace: Optional[Path], results: dict) -> Optional[Dict[str, Any]]:
    """Load the search tree snapshot used by final CLI/markdown summaries."""
    tree = results.get("search_tree") if isinstance(results, dict) else None
    if isinstance(tree, dict) and isinstance(tree.get("nodes"), dict):
        return tree
    candidates: List[Path] = []
    for key in ("search_tree_path", "latest_search_tree_path"):
        value = results.get(key) if isinstance(results, dict) else None
        if value:
            candidates.append(Path(str(value)))
    if task_workspace is not None:
        artifact_paths = ArtifactPaths.for_task(task_workspace)
        candidates.append(artifact_paths.existing_search_tree_path())
        candidates.append(artifact_paths.search_tree_path())
    for candidate in candidates:
        try:
            if candidate.exists():
                loaded = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("nodes"), dict):
                    return loaded
        except (OSError, json.JSONDecodeError):
            continue
    return None


def _reconcile_summary_results_from_search_tree(
    results: dict,
    search_tree: Optional[Dict[str, Any]],
) -> dict:
    """Use the search tree as the final-report source of truth for full-run metrics."""
    reconciled = dict(results or {})
    if not search_tree or not isinstance(search_tree.get("nodes"), dict):
        return reconciled
    full_node = _best_full_run_search_tree_node(search_tree.get("nodes") or {})
    if not isinstance(full_node, dict):
        return reconciled
    metrics = _full_run_metrics_from_search_tree_node(full_node)
    if not metrics:
        return reconciled
    stale_no_full = reconciled.get("best_result_source") == "no_full_run_result"
    missing_final = not isinstance(reconciled.get("final_metrics"), dict) or not reconciled.get("final_metrics")
    if stale_no_full or missing_final:
        reconciled["best_result_source"] = "trained_current_task"
        reconciled["final_metrics"] = dict(metrics)
        reconciled["best_metrics"] = dict(metrics)
        full_attempt = _best_full_run_training_attempt(full_node)
        evidence_iteration = full_attempt.get("iteration") if full_attempt else None
        if evidence_iteration is None:
            evidence_iteration = full_node.get("last_evidence_iteration")
        if evidence_iteration is None:
            evidence_iteration = full_node.get("iteration")
        if evidence_iteration is not None:
            reconciled["best_iteration"] = evidence_iteration
    return reconciled


def _metrics_from_search_tree_node(node: Dict[str, Any]) -> Dict[str, Any]:
    metrics = node.get("metric_snapshot") if isinstance(node.get("metric_snapshot"), dict) else {}
    if not metrics:
        metrics = node.get("metrics") if isinstance(node.get("metrics"), dict) else {}
    if not metrics:
        metrics = node.get("best_metric_snapshot") if isinstance(node.get("best_metric_snapshot"), dict) else {}
    if not metrics:
        return {}
    return {key: value for key, value in metrics.items() if value is not None}


def _best_full_run_training_attempt(node: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    attempts = [
        attempt
        for attempt in list(node.get("training_attempts") or [])
        if isinstance(attempt, dict)
        and str(attempt.get("budget_stage") or attempt.get("run_level") or "").strip().lower()
        in {"full_run", "full", "complete_run"}
        and isinstance(attempt.get("metrics"), dict)
        and attempt.get("metrics")
    ]
    if not attempts:
        return None
    return max(
        attempts,
        key=lambda attempt: (
            _safe_float((attempt.get("metrics") or {}).get("NSE"))
            if _safe_float((attempt.get("metrics") or {}).get("NSE")) is not None
            else float("-inf"),
            int(attempt.get("iteration") or 0),
        ),
    )


def _full_run_metrics_from_search_tree_node(node: Dict[str, Any]) -> Dict[str, Any]:
    attempt = _best_full_run_training_attempt(node)
    if attempt:
        return {
            key: value
            for key, value in (attempt.get("metrics") or {}).items()
            if value is not None
        }
    stage = str(node.get("budget_stage") or node.get("run_level") or "").strip().lower()
    if stage in {"full_run", "full", "complete_run"}:
        latest = node.get("last_metric_snapshot") if isinstance(node.get("last_metric_snapshot"), dict) else {}
        if latest:
            return {key: value for key, value in latest.items() if value is not None}
    return _metrics_from_search_tree_node(node)


def _render_summary_search_tree(search_tree: Dict[str, Any], *, width: int = 120) -> List[str]:
    """Render final summary search tree with the same alias/wrap rules as live CLI."""
    display = ProgressDisplay("summary")
    return display._render_search_tree(search_tree, width=width, max_node_lines=999)


def _search_tree_aliases_for_summary(search_tree: Dict[str, Any]) -> Dict[str, str]:
    nodes = search_tree.get("nodes") or {}
    root_id = str(search_tree.get("root_id") or "root")
    children_by_parent: Dict[Optional[str], List[Dict[str, Any]]] = {}
    for node in nodes.values():
        if not isinstance(node, dict):
            continue
        children_by_parent.setdefault(node.get("parent_id"), []).append(node)
    for children in children_by_parent.values():
        children.sort(
            key=lambda node: (
                str(node.get("created_at") or ""),
                str(node.get("node_id") or ""),
            )
        )
    display = ProgressDisplay("summary")
    return display._search_tree_aliases(root_id, nodes, children_by_parent)


def _build_best_node_detail_lines(search_tree: Dict[str, Any]) -> List[str]:
    nodes = search_tree.get("nodes") or {}
    best_id = search_tree.get("best_metric_node_id") or search_tree.get("best_node_id")
    if not best_id or best_id not in nodes or not isinstance(nodes.get(best_id), dict):
        return []
    node = nodes[best_id]
    if not _is_best_value_node(node):
        return []
    display = ProgressDisplay("summary")
    aliases = _search_tree_aliases_for_summary(search_tree)
    architecture = display._search_tree_architecture_label(node)
    lines = [
        f"- alias: `{aliases.get(str(best_id), str(best_id))}`",
        f"- arch: `{architecture}`",
        f"- status: `{node.get('status') or '-'}`",
        f"- NSE: `{display._format_float(display._search_node_nse(node))}`",
        f"- value: `{display._format_float(node.get('value_score'))}`",
        f"- visits: `{int(node.get('visit_count') or 0)}`",
        f"- priority: `{display._format_float(node.get('search_priority'))}`",
    ]
    return lines


def _build_search_tree_result_sections(search_tree: Dict[str, Any]) -> List[str]:
    nodes = search_tree.get("nodes") or {}
    if not isinstance(nodes, dict):
        return []
    aliases = _search_tree_aliases_for_summary(search_tree)
    display = ProgressDisplay("summary")
    full_node = _best_full_run_search_tree_node(nodes)
    proxy_node = _best_search_tree_node(nodes, predicate=_is_proxy_node)
    value_node = nodes.get(search_tree.get("best_value_node_id") or search_tree.get("best_node_id"))
    if isinstance(value_node, dict) and not _is_best_value_node(value_node):
        value_node = None
    lines: List[str] = []
    if full_node:
        lines.extend(["## Best Full-run Node", ""])
        lines.extend(
            _node_result_lines(
                full_node,
                aliases=aliases,
                display=display,
                metrics_override=_full_run_metrics_from_search_tree_node(full_node),
            )
        )
    if proxy_node:
        if lines:
            lines.append("")
        lines.extend(["## Best Proxy Signal", ""])
        lines.append("Proxy-run evidence is not treated as the final scientific result.")
        lines.extend(_node_result_lines(proxy_node, aliases=aliases, display=display))
    if isinstance(value_node, dict):
        if lines:
            lines.append("")
        lines.extend(["## Best Value Node", ""])
        lines.extend(_node_result_lines(value_node, aliases=aliases, display=display))
    frontier = _scientific_tradeoff_frontier(nodes)
    if frontier:
        if lines:
            lines.append("")
        lines.extend([
            "## Scientific Trade-off Frontier",
            "",
            "These evaluated nodes are non-dominated across NSE, KGE, absolute bias, and path value; no weighted scientific winner is implied.",
        ])
        for node in frontier:
            node_id = str(node.get("node_id") or "")
            metrics = _node_scientific_metrics(node)
            lines.append(
                f"- alias=`{aliases.get(node_id, node_id or '-')}` "
                f"NSE=`{display._format_float(metrics.get('NSE'))}` "
                f"KGE=`{display._format_float(metrics.get('KGE'))}` "
                f"Bias=`{display._format_float(metrics.get('Bias'))}` "
                f"value=`{display._format_float(node.get('value_score'))}`"
            )
    return lines


def _best_search_tree_node(nodes: Dict[str, Any], *, predicate: Any) -> Optional[Dict[str, Any]]:
    candidates = [node for node in nodes.values() if isinstance(node, dict) and predicate(node)]
    if not candidates:
        return None

    def ranking(node: Dict[str, Any]) -> tuple[float, float]:
        nse = _safe_float(ProgressDisplay("summary")._search_node_nse(node))
        value = _safe_float(node.get("value_score"))
        return (
            nse if nse is not None else float("-inf"),
            value if value is not None else float("-inf"),
        )

    return max(candidates, key=ranking)


def _best_full_run_search_tree_node(nodes: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    candidates = [node for node in nodes.values() if isinstance(node, dict) and _is_full_run_node(node)]
    if not candidates:
        return None

    def ranking(node: Dict[str, Any]) -> tuple[float, float]:
        metrics = _full_run_metrics_from_search_tree_node(node)
        nse = _safe_float(metrics.get("NSE"))
        value = _safe_float(node.get("value_score"))
        return (
            nse if nse is not None else float("-inf"),
            value if value is not None else float("-inf"),
        )

    return max(candidates, key=ranking)


def _is_full_run_node(node: Dict[str, Any]) -> bool:
    status = str(node.get("status") or "").lower()
    stage = str(node.get("budget_stage") or node.get("run_level") or "").lower()
    return bool(
        status == "full_evaluated"
        or stage in {"full_run", "full", "complete_run"}
        or _best_full_run_training_attempt(node)
    )


def _is_proxy_node(node: Dict[str, Any]) -> bool:
    if _is_negative_search_node(node):
        return False
    status = str(node.get("status") or "").lower()
    stage = str(node.get("budget_stage") or node.get("run_level") or "").lower()
    return status in {"proxy_evaluated", "proxy_equivalent"} or stage.startswith("proxy")


def _is_best_value_node(node: Dict[str, Any]) -> bool:
    return (
        not _is_negative_search_node(node)
        and _safe_float(ProgressDisplay("summary")._search_node_nse(node)) is not None
    )


def _node_scientific_metrics(node: Dict[str, Any]) -> Dict[str, Any]:
    metrics = node.get("metric_snapshot") if isinstance(node.get("metric_snapshot"), dict) else {}
    if not metrics:
        metrics = node.get("best_metric_snapshot") if isinstance(node.get("best_metric_snapshot"), dict) else {}
    bias = metrics.get("Bias")
    if bias is None:
        bias = metrics.get("Beta-NSE")
    return {"NSE": metrics.get("NSE"), "KGE": metrics.get("KGE"), "Bias": bias}


def _scientific_tradeoff_frontier(nodes: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return evaluated nodes not dominated on observed scientific criteria."""

    candidates = [node for node in nodes.values() if isinstance(node, dict) and _is_best_value_node(node)]

    def vector(node: Dict[str, Any]) -> tuple[float, float, float, float]:
        metrics = _node_scientific_metrics(node)
        nse = _safe_float(metrics.get("NSE"))
        kge = _safe_float(metrics.get("KGE"))
        bias = _safe_float(metrics.get("Bias"))
        value = _safe_float(node.get("value_score"))
        return (
            nse if nse is not None else float("-inf"),
            kge if kge is not None else float("-inf"),
            -abs(bias) if bias is not None else float("-inf"),
            value if value is not None else float("-inf"),
        )

    frontier = []
    for candidate in candidates:
        candidate_vector = vector(candidate)
        dominated = any(
            all(left >= right for left, right in zip(vector(other), candidate_vector))
            and any(left > right for left, right in zip(vector(other), candidate_vector))
            for other in candidates
            if other is not candidate
        )
        if not dominated:
            frontier.append(candidate)
    return sorted(frontier, key=lambda node: vector(node), reverse=True)


def _is_negative_search_node(node: Dict[str, Any]) -> bool:
    status = str(node.get("status") or "").strip().lower()
    decision = str(node.get("decision") or "").strip().lower()
    return status in {"pruned", "hard_pruned", "stopped", "terminal", "redesign_failed", "failed"} or decision in {
        "prune",
        "stop",
        "abort",
    }


def _node_result_lines(
    node: Dict[str, Any],
    *,
    aliases: Dict[str, str],
    display: ProgressDisplay,
    metrics_override: Optional[Dict[str, Any]] = None,
) -> List[str]:
    node_id = str(node.get("node_id") or "")
    architecture = display._search_tree_architecture_label(node)
    metrics = metrics_override or _metrics_from_search_tree_node(node)
    return [
        f"- alias: `{aliases.get(node_id, node_id or '-')}`",
        f"- arch: `{architecture}`",
        f"- status: `{node.get('status') or '-'}`",
        f"- NSE: `{display._format_float(metrics.get('NSE'))}`",
        f"- value: `{display._format_float(node.get('value_score'))}`",
        f"- visits: `{int(node.get('visit_count') or 0)}`",
        f"- priority: `{display._format_float(node.get('search_priority'))}`",
    ]


def _save_iteration_details(task_workspace: Path, results: dict, iteration_rows: list[dict]) -> Path:
    """Persist verbose per-iteration details outside the concise final summary."""
    details_path = ArtifactPaths.for_task(task_workspace).iteration_details_path()
    lines = ["# Step Details", ""]
    for row in iteration_rows:
        lines.extend(_build_iteration_detail_markdown_lines(row))

    latest_artifacts = _extract_latest_model_artifacts(results)
    if latest_artifacts:
        lines.extend(["", "## Latest Model Artifacts", ""])
        if latest_artifacts.get("model_blueprint_path"):
            lines.append(f"- blueprint: `{latest_artifacts['model_blueprint_path']}`")
        if latest_artifacts.get("validation_report_path"):
            lines.append(f"- validation_report: `{latest_artifacts['validation_report_path']}`")
        if latest_artifacts.get("model_generation_trace_path"):
            lines.append(f"- generation_trace: `{latest_artifacts['model_generation_trace_path']}`")
        if latest_artifacts.get("generation_source"):
            lines.append(f"- generation_source: `{latest_artifacts['generation_source']}`")
        if latest_artifacts.get("generation_mode"):
            lines.append(f"- generation_mode: `{latest_artifacts['generation_mode']}`")
        if latest_artifacts.get("selected_module_ids"):
            lines.append(f"- selected_modules: `{', '.join(latest_artifacts['selected_module_ids'])}`")
        if latest_artifacts.get("module_support"):
            lines.append(f"- module_support: `{', '.join(latest_artifacts['module_support'])}`")
        if latest_artifacts.get("missing_module_ids"):
            lines.append(f"- missing_modules: `{', '.join(latest_artifacts['missing_module_ids'])}`")
        if latest_artifacts.get("config_requirements_applied"):
            lines.append(
                f"- config_requirements_applied: `{', '.join(latest_artifacts['config_requirements_applied'])}`"
            )
        if latest_artifacts.get("config_override_keys"):
            lines.append(
                f"- config_override_keys: `{', '.join(latest_artifacts['config_override_keys'])}`"
            )
        if latest_artifacts.get("template_sections_used"):
            lines.append(
                f"- template_sections_used: `{', '.join(latest_artifacts['template_sections_used'])}`"
            )
        if latest_artifacts.get("validation_issues"):
            lines.append("- validation_issues:")
            for issue in latest_artifacts["validation_issues"]:
                lines.append(f"  - {issue}")
        if latest_artifacts.get("preflight_summary"):
            lines.append(f"- preflight_summary: `{latest_artifacts['preflight_summary']}`")

    details_path.parent.mkdir(parents=True, exist_ok=True)
    details_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return details_path


def _derive_summary_counts(results: dict, iteration_rows: list[dict]) -> tuple[int, int]:
    """Derive iteration and experiment counts when failure payloads omit them."""
    details = _derive_summary_count_details(results, iteration_rows)
    return details["total_iterations"], details["experiments_count"]


def _derive_summary_count_details(results: dict, iteration_rows: list[dict]) -> dict:
    """Derive detailed run counts for final summaries."""
    total_iterations = int(results.get("total_iterations") or 0)
    experiments_count = int(results.get("experiments_count") or 0)
    if total_iterations <= 0 and iteration_rows:
        total_iterations = max(int(row.get("iteration") or 0) for row in iteration_rows)
    if experiments_count <= 0 and iteration_rows:
        experiments_count = sum(1 for row in iteration_rows if str(row.get("experiment") or "-") != "-")

    history = results.get("history") or []
    attempted = 0
    trained = 0
    skipped_duplicate = 0
    evaluated_iterations: set[int] = set()
    for item in history:
        iteration = item.get("iteration")
        agent = item.get("agent")
        result = item.get("result") or {}
        if agent == "experimenter":
            exp_id = result.get("exp_id") or result.get("experiment_id")
            if exp_id:
                attempted += 1
            if result.get("repeat_config_blocked"):
                skipped_duplicate += 1
            elif exp_id and result.get("metrics"):
                trained += 1
        elif agent == "evaluator" and result.get("decision") and iteration:
            try:
                evaluated_iterations.add(int(iteration))
            except (TypeError, ValueError):
                continue

    if attempted <= 0:
        attempted = experiments_count
    return {
        "total_iterations": total_iterations,
        "experiments_count": experiments_count,
        "attempted_experiment_dirs": attempted,
        "trained_experiments_count": trained,
        "skipped_duplicate_count": skipped_duplicate,
        "evaluated_iterations_count": len(evaluated_iterations),
    }


def _format_duplicate_metric_source(duplicate: dict) -> str:
    """Format the provenance for metrics reused from a duplicate historical run."""
    path_id = str(duplicate.get("path_id") or "-")
    fingerprint = str(duplicate.get("fingerprint") or "-")
    if path_id == "-" and fingerprint == "-":
        return "historical_duplicate"
    return f"historical_duplicate(path={path_id}, fingerprint={fingerprint})"


def _build_iteration_summary_rows(results: dict) -> list[dict]:
    """Build per-iteration summary rows for CLI display."""
    history = results.get("history", [])
    iterations = {}
    live_entries = {
        int(entry.get("iteration")): entry
        for entry in (results.get("iteration_result_entries") or [])
        if str(entry.get("iteration") or "").isdigit()
    }

    for item in history:
        iteration = item.get("iteration")
        if not iteration:
            continue
        row = iterations.setdefault(
            int(iteration),
            {
                "iteration": str(iteration),
                "path": "-",
                "path_action": "-",
                "architecture": "-",
                "experiment": "-",
                "validation": "-",
                "config": "-",
                "changes": "\u65e0",
                "curve": "-",
                "source": "-",
                "generation_mode": "-",
                "modules": [],
                "module_support": [],
                "missing_modules": [],
                "nse": "N/A",
                "delta_nse": "-",
                "kge": "N/A",
                "bias": "N/A",
                "metric_source": "-",
                "run_level": "-",
                "budget_stage": "-",
                "evidence_role": "-",
                "path_value": "-",
                "value_confidence": "-",
                "value_decision": "-",
                "value_reason": "-",
                "search_node": "-",
                "search_action": "-",
                "bandit_selected_arm": "-",
                "failure_summary": "-",
                "failure_category": "-",
                "decision": "-",
                "reasoning": "-",
                "suggestions": [],
                "planner_retry": "-",
                "tuning_verdict": "-",
                "_nse_value": None,
                "_architecture_value": None,
                "_compact_config": None,
                "_path_info": None,
            },
        )
        result = item.get("result") or {}
        agent = item.get("agent")

        if agent == "planner":
            planner_summary = _build_architecture_summary(result)
            if planner_summary != "-":
                row["_architecture_value"] = planner_summary
            if result.get("path_info"):
                row["_path_info"] = result.get("path_info")
            planner_trace = list(result.get("planner_trace") or [])
            if planner_trace:
                row["planner_retry"] = " | ".join(
                    f"attempt={item.get('attempt', '?')}: {str(item.get('error') or 'unknown error')}"
                    for item in planner_trace[-2:]
                )
        elif agent == "experimenter":
            row["experiment"] = result.get("exp_id") or result.get("experiment_id") or "-"
            row["run_level"] = str(result.get("run_level") or row.get("run_level") or "-")
            row["budget_stage"] = str(result.get("budget_stage") or row.get("budget_stage") or "-")
            row["failure_summary"] = _short_failure_summary_from_result(result)
            metrics = result.get("metrics") or {}
            if not metrics and result.get("repeat_config_blocked"):
                metrics = (result.get("duplicate_experiment") or {}).get("metrics") or {}
            if metrics and result.get("repeat_config_blocked"):
                row["metric_source"] = _format_duplicate_metric_source(result.get("duplicate_experiment") or {})
            elif result.get("metrics_source"):
                row["metric_source"] = str(result.get("metrics_source"))
            row["nse"] = _format_metric(metrics.get("NSE"))
            row["kge"] = _format_metric(metrics.get("KGE"))
            row["bias"] = _format_metric(metrics.get("Bias", metrics.get("Beta-NSE")))
            row["_nse_value"] = _safe_float(metrics.get("NSE"))
            row["_compact_config"] = _load_compact_config(result.get("config_path"))
            row["validation"] = _extract_validation_status(result)
            row["source"] = _extract_generation_source(result)
            row["generation_mode"] = _extract_generation_mode(result)
            row["modules"] = _extract_selected_module_ids(result)
            row["module_support"] = _extract_module_support_labels(result)
            row["missing_modules"] = _extract_missing_module_ids(result)
            row["curve"] = _extract_training_curve_summary(result)
            tuning_outcome = (result.get("tuning_metadata") or {}).get("tuning_outcome") or {}
            row["tuning_verdict"] = str(tuning_outcome.get("verdict") or "-")
            if result.get("path_info"):
                row["_path_info"] = result.get("path_info")
            if not row.get("_architecture_value"):
                experiment_summary = _build_architecture_summary(result)
                if experiment_summary != "-":
                    row["_architecture_value"] = experiment_summary
            if result.get("repeat_config_blocked") and row.get("decision") in {"-", ""}:
                row["decision"] = "skipped_duplicate"
        elif agent == "evaluator":
            row["decision"] = str(result.get("decision") or result.get("effective_decision") or "-")
            row["reasoning"] = str(result.get("reasoning") or "-")
            row["suggestions"] = list(result.get("suggestions") or [])
            value_output = result.get("value_guided_output") or {}
            if value_output:
                row["path_value"] = _format_metric(value_output.get("path_value"))
                row["value_confidence"] = _format_metric(value_output.get("value_confidence"))
                row["value_decision"] = str(value_output.get("decision") or "-")
                row["value_reason"] = str(value_output.get("main_reason") or "-")
            if result.get("path_info"):
                row["_path_info"] = result.get("path_info")

    ordered_rows = [iterations[key] for key in sorted(iterations)]
    previous_nse = None
    previous_architecture = None
    previous_config = None
    for row in ordered_rows:
        row["path"] = _format_path_id(row.get("_path_info"))
        row["path_action"] = _format_path_action(row.get("_path_info"))
        current_architecture = row.get("_architecture_value") or previous_architecture or "-"
        row["architecture"] = current_architecture
        previous_architecture = current_architecture

        current_config = row.get("_compact_config")
        row["config"] = _format_compact_config(current_config)
        row["changes"] = _format_config_changes(previous_config, current_config)
        if current_config:
            previous_config = current_config

        current_nse = row.get("_nse_value")
        if current_nse is None or previous_nse is None:
            row["delta_nse"] = "-"
        else:
            row["delta_nse"] = f"{current_nse - previous_nse:+.4f}"
        if current_nse is not None:
            previous_nse = current_nse
        row.pop("_nse_value", None)
        row.pop("_architecture_value", None)
        row.pop("_compact_config", None)
        row.pop("_path_info", None)

    for row in ordered_rows:
        try:
            live = live_entries.get(int(row.get("iteration") or 0)) or {}
        except (TypeError, ValueError):
            live = {}
        for key in [
            "run_level",
            "budget_stage",
            "evidence_role",
            "path_value",
            "value_confidence",
            "value_decision",
            "value_reason",
            "search_node",
            "search_action",
            "bandit_selected_arm",
            "failure_summary",
            "failure_category",
        ]:
            value = live.get(key)
            if value not in (None, "", "-"):
                row[key] = str(value)
    return ordered_rows


def _short_failure_summary_from_result(result: dict) -> str:
    """Create a compact failure summary for final CLI and markdown reports."""
    message = str(result.get("error") or result.get("failure") or "")
    if not message:
        return "-"
    compact = message.replace("\r", " ").replace("\n", " ")
    if "model_epoch*.pt" in compact or "list index out of range" in compact:
        setup = result.get("training_setup") or {}
        stage = result.get("budget_stage") or result.get("run_level") or "run"
        return (
            f"{stage} failed: epochs={setup.get('epochs', '-')}, "
            f"save_weights_every={setup.get('save_weights_every', '-')}; "
            "no model checkpoint was available for evaluation"
        )
    if "NH subprocess exited" in compact:
        return f"{result.get('budget_stage') or result.get('run_level') or 'run'} failed during NeuralHydrology execution"
    return compact[:220]


def _build_decision_trace_rows(iteration_rows: list[dict]) -> list[dict]:
    """Build rows that expose budget, search-tree, and value-guided decisions together."""
    rows = []
    for row in iteration_rows:
        has_trace = any(
            row.get(key) not in (None, "", "-")
            for key in [
                "budget_stage",
                "search_action",
                "search_node",
                "evidence_role",
                "path_value",
                "value_decision",
                "failure_summary",
            ]
        )
        if not has_trace:
            continue
        value = row.get("path_value") or "-"
        confidence = row.get("value_confidence")
        if value not in (None, "", "-") and confidence not in (None, "", "-"):
            value = f"{value} (conf={confidence})"
        rows.append({
            "iteration": row.get("iteration", "-"),
            "budget_stage": row.get("budget_stage", "-"),
            "search_action": row.get("search_action", "-"),
            "search_node": row.get("search_node", "-"),
            "evidence_role": row.get("evidence_role", "-"),
            "value": value,
            "value_decision": row.get("value_decision", "-"),
            "failure_summary": row.get("failure_summary", "-"),
        })
    return rows


def _build_final_overview_text(results: dict) -> str:
    """Build concise final overview text."""
    iteration_rows = _build_iteration_summary_rows(results)
    best_row = None
    best_nse = None
    for row in iteration_rows:
        nse_value = _safe_float(row.get("nse"))
        if nse_value is None:
            continue
        if best_nse is None or nse_value > best_nse:
            best_nse = nse_value
            best_row = row

    stopped_reason = results.get("stopped_reason", "-")
    lines = [
        f"[bold]Status:[/bold] {results.get('status', '-')}",
        f"[bold]Total Steps:[/bold] {results.get('total_iterations', 0)}",
        f"[bold]Stopped Reason:[/bold] {stopped_reason}",
    ]
    if results.get("error"):
        lines.append(f"[bold]Error:[/bold] {results.get('error')}")

    best_metrics = results.get("best_metrics") or {}
    if best_metrics:
        lines.append(
            f"[bold]Best Metrics:[/bold] NSE={_format_metric(best_metrics.get('NSE'))}, "
            f"KGE={_format_metric(best_metrics.get('KGE'))}, "
            f"Bias={_format_metric(best_metrics.get('Bias', best_metrics.get('Beta-NSE')))}"
        )
    if best_row:
        lines.append(
            f"[bold]Best Experiment:[/bold] Step {best_row['iteration']} / {best_row['experiment']} "
            f"(NSE={best_row['nse']}, KGE={best_row['kge']})"
        )
    if iteration_rows:
        latest_row = iteration_rows[-1]
        branch_count = len({row["path"] for row in iteration_rows if row.get("path") and row["path"] != "-"})
        lines.append(
            f"[bold]Path Summary:[/bold] latest={latest_row.get('path', '-')}, "
            f"evolution={latest_row.get('path_action', '-')}, branches={branch_count}"
        )
    return "\n".join(lines)


def _extract_validation_status(result: dict) -> str:
    """Extract compact validation status from an experiment result."""
    report = result.get("validation_report") or {}
    status = str(report.get("status") or "").strip()
    if status:
        return status

    report_path_str = result.get("validation_report_path")
    if not report_path_str:
        return "-"

    report_path = Path(report_path_str)
    if not report_path.exists():
        return "-"

    try:
        import json

        report_data = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return "-"

    return str(report_data.get("status") or "-")


def _extract_latest_model_artifacts(results: dict) -> dict:
    """Find the latest model blueprint / validation artifacts in workflow history."""
    history = results.get("history", [])
    for item in reversed(history):
        if item.get("agent") != "experimenter":
            continue
        result = item.get("result") or {}
        blueprint_path = result.get("model_blueprint_path")
        validation_report_path = result.get("validation_report_path")
        generation_trace_path = result.get("model_generation_trace_path")
        config_generation_metadata = result.get("config_generation_metadata") or {}
        if blueprint_path or validation_report_path or generation_trace_path or config_generation_metadata:
            return {
                "model_blueprint_path": blueprint_path,
                "validation_report_path": validation_report_path,
                "model_generation_trace_path": generation_trace_path,
                "validation_status": _extract_validation_status(result),
                "generation_source": _extract_generation_source(result),
                "generation_mode": _extract_generation_mode(result),
                "selected_module_ids": _extract_selected_module_ids(result),
                "module_support": _extract_module_support_labels(result),
                "missing_module_ids": _extract_missing_module_ids(result),
                "config_requirements_applied": _extract_config_requirements_applied(result),
                "config_override_keys": _extract_config_override_keys(result),
                "template_sections_used": _extract_template_sections_used(result),
                "validation_issues": _extract_validation_issues(result),
                "preflight_summary": _extract_preflight_summary(result),
            }
    return {}


def _extract_config_requirements_applied(result: dict) -> list[str]:
    """Extract NH config fields automatically applied during config generation."""
    metadata = result.get("config_generation_metadata") or {}
    applied = [str(value).strip() for value in (metadata.get("config_requirements_applied") or []) if str(value).strip()]
    return applied


def _extract_config_override_keys(result: dict) -> list[str]:
    """Extract model-specific override keys proposed during config generation."""
    metadata = result.get("config_generation_metadata") or {}
    return [str(value).strip() for value in (metadata.get("config_override_keys") or []) if str(value).strip()]


def _extract_template_sections_used(result: dict) -> list[str]:
    """Extract template section labels consulted for NH config generation."""
    metadata = result.get("config_generation_metadata") or {}
    return [str(value).strip() for value in (metadata.get("template_sections_used") or []) if str(value).strip()]


def _extract_validation_issues(result: dict, limit: int = 2) -> list[str]:
    """Extract a short list of validation issues for logs and summaries."""
    report = result.get("validation_report") or {}
    issues = report.get("issues")

    if issues is None:
        report_path_str = result.get("validation_report_path")
        if report_path_str:
            report_path = Path(report_path_str)
            if report_path.exists():
                try:
                    import json

                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    issues = report.get("issues")
                except (OSError, ValueError, TypeError):
                    issues = None

    if not issues:
        return []

    return [str(issue) for issue in list(issues)[:limit]]


def _extract_generation_source(result: dict) -> str:
    """Extract how the model implementation was produced."""
    metadata = result.get("model_generation_metadata") or {}
    source = str(metadata.get("source_label") or metadata.get("generation_source") or "").strip()
    if source:
        return source

    trace = _load_generation_trace(result)
    source = str(trace.get("source_label") or trace.get("generation_source") or "").strip()
    if source:
        return source

    if result.get("custom_model") is False and result.get("model_name"):
        return "nh_builtin"
    return "-"


def _extract_generation_mode(result: dict) -> str:
    """Extract how the current generation flow was executed."""
    def _normalize(mode: str) -> str:
        value = str(mode or "").strip()
        if value == "missing_module_completion":
            return "llm_branch_completion"
        if value == "module_library_assembly":
            return "module_library_assembled"
        return value

    metadata = result.get("model_generation_metadata") or {}
    mode = _normalize(metadata.get("generation_mode") or result.get("generation_mode") or "")
    if mode:
        return mode

    trace = _load_generation_trace(result)
    mode = _normalize(trace.get("generation_mode") or "")
    if mode:
        return mode

    return "-"


def _extract_selected_module_ids(result: dict) -> list[str]:
    """Extract selected module ids from result metadata or generation trace."""
    return _iter_selected_module_ids(result.get("selected_modules")) or _iter_selected_module_ids(
        _load_generation_trace(result).get("selected_modules")
    )


def _iter_selected_module_ids(selected_modules) -> list[str]:
    """Collect module ids from dict- or list-shaped selected_modules records.

    Legacy architecture paths store a mapping; the mechanism-graph paths
    store an ordered list of module ids.
    """

    if isinstance(selected_modules, Mapping):
        items = list(selected_modules.values())
    elif isinstance(selected_modules, (list, tuple, set)):
        items = list(selected_modules)
    else:
        return []
    module_ids: list[str] = []
    for value in items:
        if isinstance(value, dict):
            module_id = str(value.get("module_id") or "").strip()
        else:
            module_id = str(value or "").strip()
        if module_id:
            module_ids.append(module_id)
    return module_ids


def _extract_module_support_labels(result: dict) -> list[str]:
    """Extract compact support labels for selected modules."""
    def _build_label(value: object) -> str:
        if not isinstance(value, dict):
            return ""
        module_id = str(value.get("module_id") or "").strip()
        if not module_id:
            return ""
        status = str(value.get("status") or "").strip()
        qualifiers = [status] if status and status != "reference" else []
        if not qualifiers:
            return module_id
        return f"{module_id}[{'/'.join(qualifiers)}]"

    labels = _labels_from_selected(result.get("selected_modules"))
    if labels:
        return labels

    labels = _labels_from_selected(
        _load_generation_trace(result).get("selected_modules")
    )
    return [label for label in labels if label]


def _labels_from_selected(selected_modules) -> list[str]:
    """Collect per-module support labels from dict- or list-shaped records."""
    def _build_label(value: object) -> str:
        if not isinstance(value, dict):
            return ""
        module_id = str(value.get("module_id") or "").strip()
        if not module_id:
            return ""
        status = str(value.get("status") or "").strip()
        qualifiers = [status] if status and status != "reference" else []
        if not qualifiers:
            return module_id
        return f"{module_id}[{'/'.join(qualifiers)}]"

    if isinstance(selected_modules, Mapping):
        items = list(selected_modules.values())
    elif isinstance(selected_modules, (list, tuple, set)):
        items = list(selected_modules)
    else:
        return []
    return [_build_label(value) for value in items]


def _extract_missing_module_ids(result: dict) -> list[str]:
    """Extract module ids that still required LLM completion."""
    module_ids = [str(value).strip() for value in (result.get("missing_module_ids") or []) if str(value).strip()]
    if module_ids:
        return module_ids

    metadata = result.get("model_generation_metadata") or {}
    module_ids = [str(value).strip() for value in (metadata.get("missing_module_ids") or []) if str(value).strip()]
    if module_ids:
        return module_ids

    trace_missing = _load_generation_trace(result).get("missing_modules") or {}
    if trace_missing:
        return [
            str(value.get("module_id") or "").strip()
            for value in trace_missing.values()
            if isinstance(value, dict) and str(value.get("module_id") or "").strip()
        ]
    return []


def _load_generation_trace(result: dict) -> dict:
    """Load generation trace from explicit path or sibling experiment artifacts."""
    candidates = []
    explicit_trace_path = result.get("model_generation_trace_path")
    if explicit_trace_path:
        candidates.append(Path(explicit_trace_path))

    for key in ("validation_report_path", "model_blueprint_path", "config_path"):
        artifact_path = result.get(key)
        if artifact_path:
            candidates.append(Path(artifact_path).parent / "model_generation_trace.json")

    seen = set()
    for trace_path in candidates:
        trace_path = Path(trace_path)
        trace_key = str(trace_path)
        if trace_key in seen:
            continue
        seen.add(trace_key)
        if not trace_path.exists():
            continue
        try:
            import json

            trace = json.loads(trace_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        if isinstance(trace, dict):
            return trace
    return {}


def _extract_preflight_summary(result: dict) -> str:
    """Extract a compact preflight summary from validation report."""
    report = result.get("validation_report") or {}
    preflight = report.get("preflight")

    if preflight is None:
        report_path_str = result.get("validation_report_path")
        if report_path_str:
            report_path = Path(report_path_str)
            if report_path.exists():
                try:
                    import json

                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    preflight = report.get("preflight")
                except (OSError, ValueError, TypeError):
                    preflight = None

    if not preflight:
        return ""

    status = str(preflight.get("status") or "-")
    if status in {"not_run", "runtime_not_run", "-", ""}:
        return status

    input_summary = preflight.get("input_summary") or {}
    output_summary = preflight.get("output_summary") or {}
    y_hat_shape = output_summary.get("y_hat")
    if isinstance(y_hat_shape, list):
        y_hat_text = "x".join(str(v) for v in y_hat_shape)
    else:
        y_hat_text = "-"
    batch_size = input_summary.get("batch_size", "-")
    seq_length = input_summary.get("seq_length", "-")
    return f"{status} | in(b={batch_size}, seq={seq_length}) | y_hat={y_hat_text}"


def _extract_training_curve_summary(result: dict) -> str:
    """Extract compact training curve diagnosis for summaries."""
    curve = (result or {}).get("training_curve_summary") or {}
    if not curve:
        return "-"

    diagnosis = str(curve.get("diagnosis") or curve.get("status") or "-")
    best_epoch = curve.get("best_nse_epoch")
    final_epoch = curve.get("final_epoch")
    best_nse = curve.get("best_val_nse")
    final_nse = curve.get("final_val_nse")

    parts = [diagnosis]
    if best_epoch is not None and final_epoch is not None:
        parts.append(f"best_epoch={best_epoch}/{final_epoch}")
    if best_nse is not None and final_nse is not None:
        parts.append(f"nse {float(best_nse):.4f}->{float(final_nse):.4f}")
    return " | ".join(parts)


def _format_metric(value) -> str:
    """Format metric values for compact CLI display."""
    numeric = _safe_float(value)
    if numeric is None:
        return "N/A"
    return f"{numeric:.4f}"


def _safe_float(value) -> Optional[float]:
    """Safely parse numeric values."""
    if value in (None, "", "N/A"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_tuning_changes(tuning_updates: dict) -> str:
    """Format tuning updates for per-iteration summary."""
    if not tuning_updates:
        return "\u65e0"

    formatted = []
    for key, value in tuning_updates.items():
        if isinstance(value, dict):
            if 0 in value:
                display_value = value[0]
            elif "0" in value:
                display_value = value["0"]
            else:
                display_value = value
        else:
            display_value = value

        if isinstance(display_value, float):
            value_str = f"{display_value:.4g}"
        else:
            value_str = str(display_value)
        formatted.append(f"{key}={value_str}")

    return ", ".join(formatted)


def _build_architecture_summary(architecture: dict) -> str:
    """Build a human-readable architecture summary."""
    if not architecture:
        return "-"
    if architecture.get("architecture_summary"):
        return str(architecture["architecture_summary"])

    body = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
    arch_type = body.get("architecture_type") or body.get("type") or architecture.get("architecture_type") or architecture.get("model_type")
    conceptual = (body.get("conceptual_model") or {}).get("model_type")
    data_driven = (body.get("data_driven_model") or {}).get("model_type")
    physics = (
        (body.get("module_plan") or {}).get("physics_module_type")
        or (body.get("physics_module") or {}).get("module_type")
        or (body.get("physics_module") or {}).get("model_type")
        or body.get("physics_module")
    )
    coupling = (body.get("coupling") or {}).get("strategy") or (body.get("coupling") or {}).get("type")
    conceptual = canonical_component_token(conceptual) if conceptual else conceptual
    data_driven = canonical_component_token(data_driven) if data_driven else data_driven
    physics = canonical_component_token(physics) if physics else physics
    coupling = canonical_component_token(coupling) if coupling else coupling

    parts = [str(arch_type)] if arch_type else []
    if str(arch_type or "").strip().lower() == "physics_guided" and data_driven and physics:
        parts.append(f"{data_driven} + {physics}")
    elif conceptual and data_driven:
        parts.append(f"{conceptual} + {data_driven}")
    elif data_driven:
        parts.append(str(data_driven))
    elif conceptual:
        parts.append(str(conceptual))
    if coupling:
        parts.append(str(coupling))

    return " / ".join(parts) if parts else "-"


def _build_iteration_detail_text(row: dict) -> str:
    """Build a readable per-iteration detail block for terminal output."""
    return _build_iteration_detail_text_phase2(row)


def _escape_markdown_table_cell(value: object) -> str:
    """Escape markdown table cell content to avoid broken pipe tables."""
    text = str(value)
    return text.replace("|", "\\|").replace("\n", "<br>")


def _build_iteration_detail_text_phase2(row: dict) -> str:
    """Build a clean iteration detail block with Phase-2 module fields."""
    module_text = ", ".join(row.get("modules") or []) or "-"
    module_support_text = ", ".join(row.get("module_support") or []) or "-"
    missing_module_text = ", ".join(row.get("missing_modules") or []) or "-"
    suggestion_text = "; ".join(row.get("suggestions") or []) or "-"
    return "\n".join(
        [
            f"[bold]Path:[/bold] {row['path']}",
            f"[bold]Evolution:[/bold] {row['path_action']}",
            f"[bold]Architecture:[/bold] {row['architecture']}",
            f"[bold]Model Source:[/bold] {row['source']}",
            f"[bold]Generation Mode:[/bold] {row['generation_mode']}",
            f"[bold]Selected Modules:[/bold] {module_text}",
            f"[bold]Module Support:[/bold] {module_support_text}",
            f"[bold]Missing Modules:[/bold] {missing_module_text}",
            f"[bold]Planner Retry:[/bold] {row['planner_retry']}",
            f"[bold]Validation:[/bold] {row['validation']}",
            f"[bold]Experiment Config:[/bold] {row['config']}",
            f"[bold]Parameter Changes:[/bold] {row['changes']}",
            f"[bold]Tuning Verdict:[/bold] {row['tuning_verdict']}",
            f"[bold]Curve Diagnosis:[/bold] {row['curve']}",
            f"[bold]Metrics:[/bold] NSE={row['nse']}, deltaNSE={row['delta_nse']}, KGE={row['kge']}, Bias={row['bias']}",
            f"[bold]Decision:[/bold] {row['decision']}",
            f"[bold]Decision Rationale:[/bold] {row['reasoning']}",
            f"[bold]Evaluator Suggestions:[/bold] {suggestion_text}",
        ]
    )


def _build_iteration_detail_markdown_lines(row: dict) -> list[str]:
    """Build markdown lines for per-iteration detail blocks with Phase-2 module fields."""
    return [
        f"### Step {row['iteration']} ({row['experiment']})",
        "",
        f"- path: `{row['path']}`",
        f"- evolution: `{row['path_action']}`",
        f"- budget_stage: `{row.get('budget_stage', '-')}`",
        f"- run_level: `{row.get('run_level', '-')}`",
        f"- search_action: `{row.get('search_action', '-')}`",
        f"- search_node: `{row.get('search_node', '-')}`",
        f"- evidence_role: `{row.get('evidence_role', '-')}`",
        f"- architecture: `{row['architecture']}`",
        f"- model_source: `{row['source']}`",
        f"- generation_mode: `{row['generation_mode']}`",
        f"- selected_modules: `{', '.join(row['modules']) if row['modules'] else '-'}`",
        f"- module_support: `{', '.join(row['module_support']) if row['module_support'] else '-'}`",
        f"- missing_modules: `{', '.join(row['missing_modules']) if row['missing_modules'] else '-'}`",
        f"- planner_retry: `{row['planner_retry']}`",
        f"- validation: `{row['validation']}`",
        f"- experiment_config: `{row['config']}`",
        f"- parameter_changes: `{row['changes']}`",
        f"- tuning_verdict: `{row['tuning_verdict']}`",
        f"- curve_diagnosis: `{row['curve']}`",
        f"- metrics: `NSE={row['nse']}, deltaNSE={row['delta_nse']}, KGE={row['kge']}, Bias={row['bias']}`",
        f"- metric_source: `{row.get('metric_source', '-')}`",
        f"- path_value: `{row.get('path_value', '-')}`",
        f"- value_confidence: `{row.get('value_confidence', '-')}`",
        f"- value_decision: `{row.get('value_decision', '-')}`",
        f"- value_reason: `{row.get('value_reason', '-')}`",
        f"- failure_summary: `{row.get('failure_summary', '-')}`",
        f"- decision: `{row['decision']}`",
        f"- decision_rationale: `{row['reasoning']}`",
        f"- evaluator_suggestions: `{'; '.join(row['suggestions']) if row['suggestions'] else '-'}`",
        "",
    ]


def _load_compact_config(config_path_str: Optional[str]) -> Optional[dict]:
    """Load the compact config fields used in final summaries."""
    if not config_path_str:
        return None

    config_path = Path(config_path_str)
    if not config_path.exists():
        return None

    from ruamel.yaml import YAML

    yaml = YAML(typ="safe")
    with config_path.open(encoding="utf-8") as f:
        config = yaml.load(f) or {}

    return {
        "model": str(config.get("model", "-")),
        "epochs": _normalize_compact_value(config.get("epochs")),
        "batch_size": _normalize_compact_value(config.get("batch_size")),
        "seq_length": _normalize_compact_value(config.get("seq_length")),
        "hidden_size": _normalize_compact_value(config.get("hidden_size")),
        "learning_rate": _normalize_learning_rate(config.get("learning_rate")),
        "output_dropout": _normalize_compact_value(config.get("output_dropout")),
    }


def _normalize_learning_rate(value) -> str:
    """Normalize NH learning rate config to a compact string."""
    if isinstance(value, dict):
        if 0 in value:
            value = value[0]
        elif "0" in value:
            value = value["0"]
    return _normalize_compact_value(value)


def _normalize_compact_value(value) -> str:
    """Normalize scalar values for compact display."""
    if value in (None, "", "N/A"):
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _format_compact_config(config: Optional[dict]) -> str:
    """Format compact experiment config for CLI/markdown summaries."""
    if not config:
        return "-"

    return (
        f"m={config.get('model', '-')}, "
        f"ep={config.get('epochs', '-')}, "
        f"bs={config.get('batch_size', '-')}, "
        f"seq={config.get('seq_length', '-')}, "
        f"hid={config.get('hidden_size', '-')}, "
        f"lr={config.get('learning_rate', '-')}, "
        f"drop={config.get('output_dropout', '-')}"
    )


def _format_path_id(path_info: Optional[dict]) -> str:
    """Format compact path identifier for CLI and markdown summaries."""
    if not path_info:
        return "-"
    return str(path_info.get("path_id") or "-")


def _format_path_action(path_info: Optional[dict]) -> str:
    """Format how the current iteration evolved on the path tree."""
    if not path_info:
        return "-"

    decision_type = str(path_info.get("decision_type") or "-")
    parent_path_id = path_info.get("parent_path_id")

    if decision_type == "initial_design":
        return "initial"
    if decision_type == "fine_tune":
        return "fine_tune"
    if decision_type == "redesign":
        return f"branch<-{parent_path_id}" if parent_path_id else "branch"
    if decision_type == "retry":
        return "retry"
    return decision_type


def _format_config_changes(previous: Optional[dict], current: Optional[dict]) -> str:
    """Format field-level compact config changes relative to the previous iteration."""
    if current and not previous:
        return "initial_config"
    if not current:
        return "-"

    field_labels = {
        "model": "model",
        "epochs": "epochs",
        "batch_size": "batch",
        "seq_length": "seq",
        "hidden_size": "hidden",
        "learning_rate": "lr",
        "output_dropout": "drop",
    }

    changes = []
    for field in ["model", "epochs", "batch_size", "seq_length", "hidden_size", "learning_rate", "output_dropout"]:
        previous_value = previous.get(field) if previous else None
        current_value = current.get(field)
        if previous_value != current_value:
            if previous_value is None:
                continue
            changes.append(f"{field_labels[field]} {previous_value}->{current_value}")

    return ", ".join(changes) if changes else "no_config_changes"
def _list_tasks(settings):
    """List all tasks in workspace."""
    tasks_dir = settings.tasks_path

    if not tasks_dir.exists():
        console.print("  No tasks found")
        return

    for item in tasks_dir.iterdir():
        if item.is_dir() and (item / "task_config.yaml").exists():
            console.print(f"  - {item.name}")


# Task management commands (unchanged)

@main.group()
def task():
    """Task management commands."""
    pass


@task.command("create")
@click.argument("name")
@click.option("--research-notes", "-r", help="Optional research notes")
@click.option("--time-scale", "-t", default="daily", help="Time scale (daily/hourly)")
def task_create(name: str, research_notes: Optional[str] = None, time_scale: str = "daily"):
    """
    Create a new modeling task.

    NAME: Task name (will be used as workspace directory name).
    """
    asyncio.run(_async_task_create(name, research_notes, time_scale))


async def _async_task_create(name: str, research_notes: Optional[str], time_scale: str):
    """Async implementation of task create."""
    settings = get_settings()
    navigator = NavigatorAgent(settings=settings)

    config = TaskConfig(
        task_type="runoff_prediction",
        research_notes=research_notes or "",
        time_scale=time_scale,
    )

    task = await navigator.create_task(name, config)

    console.print(Panel.fit(
        f"[green]Task created successfully[/green]\n"
        f"ID: {task.id}\n"
        f"Name: {task.name}\n"
        f"Workspace: {task.workspace_path}",
        title="Task Created",
    ))

    await navigator.shutdown()


@task.command("list")
def task_list():
    """List all tasks in workspace."""
    settings = get_settings()
    tasks_dir = settings.tasks_path

    table = Table(title="Tasks")
    table.add_column("Name", style="cyan")
    table.add_column("Path", style="dim")

    if tasks_dir.exists():
        for item in tasks_dir.iterdir():
            if item.is_dir() and (item / "task_config.yaml").exists():
                table.add_row(item.name, str(item))

    console.print(table)


# Value-guided calibration commands

@main.group()
def value():
    """Value-guided search calibration commands."""
    pass


@value.command("calibrate-factors")
@click.option(
    "--records",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Meta-learner records JSONL path. Defaults to workspace/memory/meta_learner/records.jsonl.",
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Output directory for factor-analysis artifacts.",
)
@click.option("--publish", is_flag=True, help="Publish weights only if all statistical blockers pass.")
@click.option("--min-full-run-samples", default=50, show_default=True, type=int)
@click.option("--min-coverage", default=0.60, show_default=True, type=float)
@click.option("--min-kmo", default=0.60, show_default=True, type=float)
@click.option("--min-cumulative-variance", default=0.70, show_default=True, type=float)
def value_calibrate_factors(
    records: Optional[Path],
    output_dir: Optional[Path],
    publish: bool,
    min_full_run_samples: int,
    min_coverage: float,
    min_kmo: float,
    min_cumulative_variance: float,
):
    """Run offline factor analysis for value-guided path weights."""
    settings = get_settings()
    records_path = records or (settings.workspace_path / "memory" / "meta_learner" / "records.jsonl")
    output_path = output_dir or (settings.workspace_path / "memory" / "meta_learner" / "factor_analysis")
    try:
        from hydroautoscientist.evaluation.factor_analysis import run_factor_calibration

        result = run_factor_calibration(
            records_path=records_path,
            output_dir=output_path,
            publish=publish,
            min_full_run_samples=min_full_run_samples,
            min_coverage=min_coverage,
            min_kmo=min_kmo,
            min_cumulative_variance=min_cumulative_variance,
        )
    except RuntimeError as exc:
        console.print(Panel(str(exc), title="[bold red]Factor Calibration[/bold red]", border_style="red"))
        raise click.ClickException(str(exc)) from exc

    lines = [
        f"status: {result.get('status')}",
        f"sample_count: {result.get('sample_count')}",
        f"factor_count: {result.get('factor_count')}",
        f"publish_blockers: {result.get('publish_blockers') or []}",
        f"output_dir: {output_path}",
    ]
    console.print(Panel("\n".join(lines), title="[bold green]Factor Calibration[/bold green]", border_style="green"))


# Experiment commands

@main.group()
def experiment():
    """Experiment management commands."""
    pass


@experiment.command("evaluate")
@click.argument("run_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--period", default="test", type=click.Choice(["train", "validation", "test"]), help="Evaluation period")
@click.option("--gpu", default=0, type=int, help="GPU id to use. Use -1 for CPU.")
@click.option("--epoch", default=None, type=int, help="Specific checkpoint epoch to evaluate.")
def experiment_evaluate(run_dir: Path, period: str = "test", gpu: int = 0, epoch: Optional[int] = None):
    """
    Evaluate an existing NH run directory with HydroAutoScientist's custom model registration active.

    RUN_DIR: Actual NH run directory containing config.yml and checkpoints.
    """
    asyncio.run(_async_experiment_evaluate(run_dir, period, gpu, epoch))


async def _async_experiment_evaluate(run_dir: Path, period: str, gpu: int, epoch: Optional[int] = None):
    """Async implementation of experiment evaluate."""
    from hydroautoscientist.experimentation.training_runner import TrainingRunner

    runner = TrainingRunner()

    try:
        results = await runner.evaluate_existing_run(run_dir=run_dir, period=period, gpu=gpu, epoch=epoch)
    except Exception as e:
        console.print(Panel(
            f"[red]Evaluation failed[/red]\n"
            f"Error: {e}",
            title="[bold red]Experiment Evaluation[/bold red]",
            border_style="red",
        ))
        sys.exit(1)

    metrics = results.get("metrics", {})
    model_path = results.get("model_path")

    lines = [
        f"[green]Evaluation completed[/green]",
        f"Run dir: {results.get('run_dir')}",
    ]
    if model_path:
        lines.append(f"Model: {model_path}")
    if metrics:
        for key, value in metrics.items():
            lines.append(f"{key}: {value}")

    console.print(Panel(
        "\n".join(lines),
        title="[bold green]Experiment Evaluation[/bold green]",
        border_style="green",
    ))


# Status command

@main.command()
@click.argument("task_id", required=False)
def status(task_id: Optional[str] = None):
    """
    Show status of tasks and experiments.

    TASK_ID: Optional specific task ID to check.
    """
    asyncio.run(_async_status(task_id))


async def _async_status(task_id: Optional[str] = None):
    """Async implementation of status command."""
    settings = get_settings()
    tasks_dir = settings.tasks_path

    table = Table(title="Workspace Status")
    table.add_column("Task", style="cyan")
    table.add_column("Experiments", style="white")
    table.add_column("Status", style="green")

    if tasks_dir.exists():
        for item in tasks_dir.iterdir():
            if item.is_dir() and (item / "task_config.yaml").exists():
                exp_dir = item / "experiments"
                exp_count = len([x for x in exp_dir.iterdir() if x.is_dir()]) if exp_dir.exists() else 0

                table.add_row(
                    item.name,
                    str(exp_count),
                    "active" if exp_count > 0 else "created",
                )

    console.print(table)


# Config command

@main.command()
def config():
    """Show current configuration."""
    settings = get_settings()

    table = Table(title="Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Workspace", str(settings.workspace_path))
    table.add_row("LLM Provider", settings.llm_provider)
    table.add_row("LLM Model", settings.llm_model)
    table.add_row("API Key Set", "Yes" if settings.get_llm_api_key() else "No")
    table.add_row("Default Dataset", settings.default_dataset)

    console.print(table)


if __name__ == "__main__":
    main()


