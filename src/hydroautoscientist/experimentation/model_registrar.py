"""
Model Registrar - Registers custom models to neuralhydrology modelzoo.

This module handles the registration of LLM-generated models to make them
available for neuralhydrology training.
"""

import hashlib
import importlib
import importlib.util
import json
import os
import re
import sys
import uuid
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional, Type

from hydroautoscientist.config.settings import get_settings


class ModelRegistrar:
    """
    Registers custom models to neuralhydrology modelzoo.

    Models are stored in workspace/custom_models/ and dynamically loaded
    at runtime. The registration patches neuralhydrology's get_model()
    function to recognize custom models.
    """

    _model_classes: Dict[str, Type] = {}
    _rejected_models: Dict[str, str] = {}
    _last_rejection_snapshot: tuple[tuple[str, str], ...] = ()
    _patched = False
    _VALIDATION_SCHEMA_VERSION = 1
    _METADATA_MODEL_NAME_PATTERN = re.compile(r"^#\s*hydroautoscientist_model_name:\s*(.+?)\s*$", re.MULTILINE)

    @classmethod
    def register_model(
        cls,
        model_name: str,
        class_name: str,
        model_code: str,
        model_type: str = "data_driven",
        validation_report: Optional[Dict[str, Any]] = None,
    ) -> Path:
        if not cls._validation_report_allows_publication(validation_report):
            raise ValueError(
                "Custom models may only be published after static validation "
                "and a passed runtime preflight."
            )

        settings = get_settings()
        custom_models_dir = settings.custom_models_path
        custom_models_dir.mkdir(parents=True, exist_ok=True)
        cls._ensure_neuralhydrology_importable()

        model_file_name = cls._sanitize_filename(model_name)
        model_path = custom_models_dir / f"{model_file_name}.py"
        model_code = cls._with_model_name_metadata(model_code, model_name)
        staging_dir = custom_models_dir / ".staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        staging_token = uuid.uuid4().hex
        staging_path = staging_dir / f"{model_file_name}_{staging_token}.py"
        staging_path.write_text(model_code, encoding="utf-8")

        staging_module_name = f"custom_models.{staging_path.stem}"
        try:
            cls._load_model_class(staging_path, class_name)
        except Exception as exc:
            if staging_path.exists():
                staging_path.unlink()
            raise RuntimeError(f"Failed to load model class: {exc}") from exc
        finally:
            sys.modules.pop(staging_module_name, None)

        validation_manifest = {
            "schema_version": cls._VALIDATION_SCHEMA_VERSION,
            "model_name": model_name,
            "class_name": class_name,
            "model_type": model_type,
            "source_sha256": cls._source_sha256(model_code),
            "validation_status": str((validation_report or {}).get("status") or "").strip().lower(),
            "preflight_status": str(
                ((validation_report or {}).get("preflight") or {}).get("status") or ""
            ).strip().lower(),
            "validation_report": validation_report,
        }
        manifest_path = cls._validation_manifest_path(model_path)
        manifest_tmp_path = staging_dir / f"{model_file_name}_{staging_token}.validation.json"
        manifest_tmp_path.write_text(
            json.dumps(validation_manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        try:
            with cls._publication_lock(custom_models_dir, model_file_name):
                staging_path.replace(model_path)
                manifest_tmp_path.replace(manifest_path)
                model_class = cls._load_model_class(model_path, class_name)
        finally:
            for temporary_path in (staging_path, manifest_tmp_path):
                if temporary_path.exists():
                    temporary_path.unlink()
        cls._register_model_class_aliases(model_name, model_class)
        for alias in cls._model_name_aliases(model_name):
            cls._rejected_models.pop(alias, None)

        cls._patch_get_model()
        cls._update_registry(model_name, model_path, model_type, class_name=class_name)
        return model_path

    @classmethod
    def model_exists(cls, model_name: str) -> bool:
        return cls._normalize_model_name(model_name) in cls._model_classes

    @classmethod
    def get_model_class(cls, model_name: str) -> Optional[Type]:
        return cls._model_classes.get(cls._normalize_model_name(model_name))

    @classmethod
    def get_rejected_reason(cls, model_name: str) -> Optional[str]:
        """Return why a custom model file was excluded from the active registry."""
        for alias in cls._model_name_aliases(model_name):
            reason = cls._rejected_models.get(alias)
            if reason:
                return reason
        return None

    @classmethod
    def get_validated_model_path(cls, model_name: str) -> Optional[Path]:
        settings = get_settings()
        model_path = settings.custom_models_path / f"{cls._sanitize_filename(model_name)}.py"
        if not model_path.exists() or cls.get_rejected_reason(model_name):
            return None
        reason = cls._validate_published_model(model_path)
        return model_path if reason is None else None

    @classmethod
    def _normalize_model_name(cls, name: str) -> str:
        return str(name or "").strip().lower()

    @classmethod
    def _sanitize_filename(cls, name: str) -> str:
        sanitized = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
        return sanitized.strip("_").lower()

    @classmethod
    def _with_model_name_metadata(cls, model_code: str, model_name: str) -> str:
        if cls._METADATA_MODEL_NAME_PATTERN.search(model_code):
            return model_code
        return f"# hydroautoscientist_model_name: {model_name}\n" + model_code

    @classmethod
    def _model_name_from_source(cls, content: str) -> Optional[str]:
        match = cls._METADATA_MODEL_NAME_PATTERN.search(content)
        if not match:
            return None
        model_name = match.group(1).strip()
        return model_name or None

    @classmethod
    def _model_name_aliases(cls, model_name: str) -> set[str]:
        normalized = cls._normalize_model_name(model_name)
        sanitized = cls._sanitize_filename(model_name)
        return {alias for alias in {normalized, sanitized} if alias}

    @classmethod
    def _source_sha256(cls, content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @classmethod
    @contextmanager
    def _publication_lock(cls, custom_models_dir: Path, model_file_name: str):
        """Serialize publication of one model across parallel task processes."""
        lock_path = custom_models_dir / f".{model_file_name}.publication.lock"
        handle = lock_path.open("a+b")
        try:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                handle.seek(0)
                if os.name == "nt":
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    @classmethod
    def _validation_manifest_path(cls, model_path: Path) -> Path:
        return model_path.with_suffix(".validation.json")

    @classmethod
    def _validation_report_allows_publication(cls, validation_report: Optional[Dict[str, Any]]) -> bool:
        report = validation_report or {}
        preflight = report.get("preflight") or {}
        return (
            str(report.get("status") or "").strip().lower() == "passed"
            and str(preflight.get("status") or "").strip().lower() == "passed"
            and not report.get("issues")
            and not preflight.get("issues")
        )

    @classmethod
    def _validate_published_model(cls, model_path: Path) -> Optional[str]:
        manifest_path = cls._validation_manifest_path(model_path)
        if not manifest_path.exists():
            return "missing validation manifest"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return f"invalid validation manifest: {exc}"
        if manifest.get("schema_version") != cls._VALIDATION_SCHEMA_VERSION:
            return "unsupported validation manifest schema"
        if str(manifest.get("validation_status") or "").strip().lower() != "passed":
            return "static validation did not pass"
        if str(manifest.get("preflight_status") or "").strip().lower() != "passed":
            return "runtime preflight did not pass"
        try:
            source = model_path.read_text(encoding="utf-8")
        except OSError as exc:
            return f"unable to read model source: {exc}"
        if manifest.get("source_sha256") != cls._source_sha256(source):
            return "model source changed after validation"
        legacy_physical_target_patterns = (
            "runoff = torch.relu(y_hat)",
            "runoff = torch.relu(y_hat.squeeze(-1))",
        )
        if (
            any(pattern in source for pattern in legacy_physical_target_patterns)
            and "physical_target_semantics_version" not in source
        ):
            return (
                "legacy physical constraint mixes normalized target predictions "
                "with physical-unit inputs"
            )
        source_model_name = cls._model_name_from_source(source) or model_path.stem
        if cls._normalize_model_name(manifest.get("model_name")) != cls._normalize_model_name(source_model_name):
            return "validation manifest model name does not match source metadata"
        if not str(manifest.get("class_name") or "").strip():
            return "validation manifest is missing class name"
        return None

    @classmethod
    def _register_model_class_aliases(cls, model_name: str, model_class: Type) -> None:
        for alias in cls._model_name_aliases(model_name):
            cls._model_classes[alias] = model_class

    @classmethod
    def _load_model_class(cls, model_path: Path, class_name: str) -> Type:
        cls._ensure_neuralhydrology_importable()
        module_name = f"custom_models.{model_path.stem}"
        spec = importlib.util.spec_from_file_location(module_name, model_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load module from {model_path}")

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)

        if not hasattr(module, class_name):
            raise RuntimeError(f"Class {class_name} not found in {model_path}")

        return getattr(module, class_name)

    @classmethod
    def _patch_get_model(cls) -> None:
        try:
            cls._ensure_neuralhydrology_importable()
            import neuralhydrology.modelzoo as mz

            if not hasattr(mz, "_original_get_model"):
                mz._original_get_model = mz.get_model

            original_get_model = mz._original_get_model

            def patched_get_model(cfg):
                normalized_name = cfg.model.lower()
                custom_model_class = cls._model_classes.get(normalized_name)
                if custom_model_class is not None:
                    return custom_model_class(cfg=cfg)
                return original_get_model(cfg)

            mz.get_model = patched_get_model
            cls._patched = True

            cls._patch_call_sites(patched_get_model)

        except ImportError:
            pass

    @classmethod
    def _patch_call_sites(cls, patched_get_model) -> None:
        module_names = [
            "neuralhydrology.training.basetrainer",
            "neuralhydrology.evaluation.tester",
        ]

        for module_name in module_names:
            try:
                module = importlib.import_module(module_name)
            except ImportError:
                module = sys.modules.get(module_name)
            if module is not None and hasattr(module, "get_model"):
                module.get_model = patched_get_model

    @classmethod
    def _ensure_neuralhydrology_importable(cls) -> None:
        settings = get_settings()
        nh_path = settings.neuralhydrology_path
        if nh_path is None:
            return

        nh_root = str(Path(nh_path).resolve())
        if nh_root not in sys.path:
            sys.path.insert(0, nh_root)

    @classmethod
    def _update_registry(cls, model_name: str, model_path: Path, model_type: str, class_name: Optional[str] = None) -> None:
        try:
            from hydroautoscientist.config.model_registry import ModelInfo, get_model_registry

            registry = get_model_registry()
            normalized_type = cls._normalize_model_type(model_type)
            registry.register_custom_model(
                ModelInfo(
                    name=model_name.lower(),
                    class_name=class_name or model_name.title().replace("_", ""),
                    file_path=str(model_path),
                    model_type=normalized_type,
                    is_custom=True,
                    description="Custom model generated by Experimenter Agent",
                    supports_conceptual_inputs=normalized_type == "hybrid",
                )
            )
        except Exception as exc:
            warnings.warn(f"Failed to update custom model registry for '{model_name}': {exc}", RuntimeWarning)

    @classmethod
    def _normalize_model_type(cls, model_type: str) -> str:
        if model_type == "pure_conceptual":
            return "conceptual"
        if model_type in {"hybrid", "physics_guided"}:
            return "hybrid"
        return "data_driven"

    @classmethod
    def _infer_model_type_from_source(cls, content: str) -> str:
        if "BaseConceptualModel" in content:
            return "conceptual"
        if "conceptual" in content.lower() or "hybrid" in content.lower():
            return "hybrid"
        return "data_driven"

    @classmethod
    def load_existing_custom_models(cls) -> Dict[str, Type]:
        settings = get_settings()
        custom_models_dir = settings.custom_models_path
        cls._ensure_neuralhydrology_importable()

        if not custom_models_dir.exists():
            cls._model_classes = {}
            cls._rejected_models = {}
            return {}

        loaded: Dict[str, Type] = {}
        cls._model_classes = {}
        cls._rejected_models = {}
        for model_file in custom_models_dir.glob("*.py"):
            if model_file.name.startswith("_"):
                continue

            try:
                rejection_reason = cls._validate_published_model(model_file)
                if rejection_reason:
                    content = model_file.read_text(encoding="utf-8")
                    rejected_name = cls._model_name_from_source(content) or model_file.stem
                    for alias in cls._model_name_aliases(rejected_name):
                        cls._rejected_models[alias] = rejection_reason
                    continue

                content = model_file.read_text(encoding="utf-8")
                manifest = json.loads(cls._validation_manifest_path(model_file).read_text(encoding="utf-8"))
                model_name = str(manifest["model_name"])
                class_name = str(manifest["class_name"])
                model_class = cls._load_model_class(model_file, class_name)
                loaded[model_name] = model_class
                cls._register_model_class_aliases(model_name, model_class)
                cls._update_registry(
                    model_name,
                    model_file,
                    str(manifest.get("model_type") or cls._infer_model_type_from_source(content)),
                    class_name=class_name,
                )

            except Exception as exc:
                rejected_name = model_file.stem
                try:
                    rejected_name = cls._model_name_from_source(model_file.read_text(encoding="utf-8")) or rejected_name
                except OSError:
                    pass
                for alias in cls._model_name_aliases(rejected_name):
                    cls._rejected_models[alias] = f"failed to load validated model: {exc}"
                continue

        cls._patch_get_model()
        rejection_snapshot = tuple(sorted(cls._rejected_models.items()))
        if rejection_snapshot and rejection_snapshot != cls._last_rejection_snapshot:
            rejected_names = sorted({name for name, _ in rejection_snapshot})
            preview = ", ".join(rejected_names[:5])
            suffix = "..." if len(rejected_names) > 5 else ""
            warnings.warn(
                f"Excluded {len(rejected_names)} unvalidated or stale custom model aliases: {preview}{suffix}",
                RuntimeWarning,
            )
        cls._last_rejection_snapshot = rejection_snapshot
        return loaded
