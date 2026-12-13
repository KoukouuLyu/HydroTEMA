"""
Lightweight subprocess entrypoint for running NeuralHydrology tasks.

This module exists so the parent CLI can keep Ctrl+C responsiveness while
letting NH print its native progress bars directly to the terminal.
"""

import argparse
import traceback
from pathlib import Path

from hydroautoscientist.experimentation.model_registrar import ModelRegistrar
from hydroautoscientist.experimentation.nh_physics_regularization import install_physics_regularization_hook
from hydroautoscientist.experimentation.nh_early_stopping import install_global_early_stopping_hook
from hydroautoscientist.experimentation.nh_update_budget import install_update_budget_hook
from hydroautoscientist.experimentation.physical_target_scaler import (
    install_nh_training_target_scaler_hook,
    prime_physical_target_scaler_from_run,
)
from hydroautoscientist.experimentation.training_runner import _resolve_actual_run_dir_static


def _run_train(config_path: Path, run_dir: Path, experiment_name: str, period: str, gpu: int) -> None:
    ModelRegistrar.load_existing_custom_models()
    install_physics_regularization_hook()
    install_global_early_stopping_hook()
    install_update_budget_hook()
    install_nh_training_target_scaler_hook()
    from hydroautoscientist.experimentation.study_execution import install_training_hook
    study_training = install_training_hook()
    from neuralhydrology.nh_run import eval_run, start_run

    ModelRegistrar.load_existing_custom_models()
    start_run(config_file=config_path, gpu=gpu)
    if study_training:
        # Every admitted epoch already completed full validation inside the
        # shared compute contract; never add an uncharged post-run evaluation.
        return
    actual_run_dir = _resolve_actual_run_dir_static(run_dir, experiment_name)
    eval_run(run_dir=actual_run_dir, period=period, gpu=gpu)


def _run_evaluate(run_dir: Path, period: str, gpu: int, epoch: int | None = None) -> None:
    prime_physical_target_scaler_from_run(run_dir)
    ModelRegistrar.load_existing_custom_models()
    install_physics_regularization_hook()
    install_global_early_stopping_hook()
    from neuralhydrology.nh_run import eval_run

    ModelRegistrar.load_existing_custom_models()
    eval_run(run_dir=run_dir, period=period, epoch=epoch, gpu=gpu)


def _run_continue(config_path: Path, run_dir: Path, gpu: int) -> None:
    ModelRegistrar.load_existing_custom_models()
    install_physics_regularization_hook()
    install_global_early_stopping_hook()
    install_update_budget_hook()
    install_nh_training_target_scaler_hook()
    from hydroautoscientist.experimentation.study_execution import install_training_hook
    install_training_hook()
    from neuralhydrology.nh_run import continue_run

    continue_run(run_dir=run_dir, config_file=config_path, gpu=gpu)


def _write_error_log(error_log: Path, exc: BaseException) -> None:
    error_log.parent.mkdir(parents=True, exist_ok=True)
    error_log.write_text(
        traceback.format_exc(),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="HydroAutoScientist NH subprocess runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config-path", required=True)
    train_parser.add_argument("--run-dir", required=True)
    train_parser.add_argument("--experiment-name", required=True)
    train_parser.add_argument("--period", default="test")
    train_parser.add_argument("--gpu", type=int, default=0)
    train_parser.add_argument("--error-log", required=True)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--run-dir", required=True)
    evaluate_parser.add_argument("--period", default="test")
    evaluate_parser.add_argument("--gpu", type=int, default=0)
    evaluate_parser.add_argument("--epoch", type=int, default=None)
    evaluate_parser.add_argument("--error-log", required=True)

    continue_parser = subparsers.add_parser("continue")
    continue_parser.add_argument("--config-path", required=True)
    continue_parser.add_argument("--run-dir", required=True)
    continue_parser.add_argument("--gpu", type=int, default=0)
    continue_parser.add_argument("--error-log", required=True)

    args = parser.parse_args()

    if args.command == "train":
        try:
            _run_train(
                config_path=Path(args.config_path),
                run_dir=Path(args.run_dir),
                experiment_name=args.experiment_name,
                period=args.period,
                gpu=args.gpu,
            )
        except BaseException as exc:
            _write_error_log(Path(args.error_log), exc)
            raise
        return

    if args.command == "evaluate":
        try:
            _run_evaluate(
                run_dir=Path(args.run_dir),
                period=args.period,
                gpu=args.gpu,
                epoch=args.epoch,
            )
        except BaseException as exc:
            _write_error_log(Path(args.error_log), exc)
            raise
        return

    if args.command == "continue":
        try:
            _run_continue(
                config_path=Path(args.config_path),
                run_dir=Path(args.run_dir),
                gpu=args.gpu,
            )
        except BaseException as exc:
            _write_error_log(Path(args.error_log), exc)
            raise
        return


if __name__ == "__main__":
    main()
