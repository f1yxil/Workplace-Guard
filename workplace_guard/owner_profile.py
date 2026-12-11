"""Owner profile storage. Reading only its location does not load CV libraries."""

from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING
import zipfile

from .paths import user_data_dir

if TYPE_CHECKING:
    import numpy as np


_FEATURE_SIZE = 128
_MIN_SAMPLES = 3
_MAX_SAMPLES = 20
_PROFILE_VERSION = 2
_PROFILE_ALGORITHM = "opencv-sface-2021dec"


class IdentityError(RuntimeError):
    """Ошибка регистрации, локального профиля или моделей распознавания."""


def _normalized(feature: np.ndarray) -> np.ndarray:
    import numpy as np

    try:
        value = np.asarray(feature, dtype=np.float32).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise IdentityError("Некорректные данные лица. Повторите регистрацию.") from exc
    norm = float(np.linalg.norm(value))
    if value.shape != (_FEATURE_SIZE,) or not np.isfinite(value).all() or not math.isfinite(norm) or norm < 1e-8:
        raise IdentityError("Некорректные данные лица. Повторите регистрацию.")
    return value / norm


class OwnerProfile:
    """Хранит только шаблоны SFace. Изображения регистрации не сохраняются."""

    def __init__(self, directory: Path | None = None) -> None:
        self.directory = Path(directory) if directory is not None else user_data_dir() / "owner"
        self.path = self.directory / "profile.npz"

    @property
    def exists(self) -> bool:
        return self.path.is_file()

    def signature(self) -> tuple[int, int, int] | None:
        """Недорогой признак замены/удаления профиля для сброса кэша личности."""
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise IdentityError("Не удалось прочитать профиль владельца. Проверьте доступ к локальной папке.") from exc
        return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size

    def enroll(self, embeddings: list[np.ndarray], *, negatives=None, _previous_calibration=None,
               quality_policy_version=None) -> None:
        import numpy as np
        from .identity_calibration import assert_distinct, profile_statistics, recommend_threshold

        if not _MIN_SAMPLES <= len(embeddings) <= _MAX_SAMPLES:
            raise IdentityError("Для регистрации нужны от 3 до 20 снимков лица.")
        templates = np.stack([_normalized(item) for item in embeddings])
        try:
            assert_distinct(templates)
        except ValueError as exc:
            raise IdentityError(str(exc)) from exc
        similarities = templates @ templates.T
        if float(np.min(similarities)) < 0.25:
            raise IdentityError("Снимки слишком различаются. В кадре должен быть один владелец; повторите регистрацию.")
        pairs = similarities[np.triu_indices(len(templates), k=1)]
        # Owner-only calibration estimates repeatability, not a false-accept rate.
        # Never lower the default based solely on positive samples.
        statistics = profile_statistics(templates)
        threshold = recommend_threshold(statistics, previous_threshold=(
            _previous_calibration.get("threshold") if _previous_calibration else None))
        negative_max = None
        negative_examples = list(negatives) if negatives is not None else []
        if len(negative_examples) > _MAX_SAMPLES:
            raise IdentityError("Для калибровки достаточно не более 20 снимков другого человека.")
        stale_calibration = False
        if negative_examples:
            negative_scores = templates @ np.stack([_normalized(item) for item in negative_examples]).T
            negative_max = float(np.max(negative_scores))
            threshold = max(threshold, negative_max + .08)
            if threshold > .8 or threshold >= float(np.quantile(pairs, .1)):
                raise IdentityError("Образцы владельца и другого человека недостаточно различимы. Повторите калибровку при хорошем освещении.")
        elif _previous_calibration and _previous_calibration.get("negative_max") is not None:
            # Negative embeddings are deliberately never persisted. Changing the
            # owner samples cannot silently discard their previous safety floor.
            # The old scalar bound is conservative, but cannot validate new faces.
            negative_max = _previous_calibration["negative_max"]
            threshold = max(threshold, _previous_calibration["threshold"])
            stale_calibration = True
            if threshold >= float(np.quantile(pairs, .1)):
                raise IdentityError("Новые образцы недостаточно согласованы с калибровкой. Повторите регистрацию владельца.")
        metadata = {"updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "sample_count": len(templates), "threshold": threshold,
                    "positive_p10": float(np.quantile(pairs, .1)), "negative_max": negative_max,
                    "quality_policy_version": quality_policy_version,
                    "alignment_method": "opencv-sface-five-landmarks-bgr-v1",
                    "calibration_method": "positive-p10-minus-0.15-with-safety-floor",
                    "negative_calibration_stale": stale_calibration, **statistics}
        temporary: Path | None = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="wb", dir=self.directory, prefix=".profile-", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                np.savez_compressed(
                    handle, version=np.array([_PROFILE_VERSION], dtype=np.int32),
                    algorithm=np.array([_PROFILE_ALGORITHM]), templates=templates,
                    metadata=np.array([json.dumps(metadata)]),
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            temporary = None
        except OSError as exc:
            raise IdentityError("Не удалось сохранить профиль владельца. Проверьте свободное место и права доступа.") from exc
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def load(self) -> np.ndarray | None:
        if not self.exists:
            return None
        import numpy as np

        try:
            if self.path.stat().st_size > 1_000_000:
                raise ValueError("Profile exceeds size limit")
            with zipfile.ZipFile(self.path) as container:
                if sum(item.file_size for item in container.infolist()) > 100_000:
                    raise ValueError("Expanded profile exceeds size limit")
            with np.load(self.path, allow_pickle=False) as archive:
                if "version" in archive.files and np.array_equal(archive["version"], [1]):
                    # The old format did not distinguish SFace from an unsafe
                    # grayscale descriptor. Never compare these embeddings.
                    raise IdentityError(
                        "Профиль владельца создан предыдущей версией распознавания. "
                        "Зарегистрируйте владельца заново: новый профиль использует модель SFace."
                    )
                if (set(archive.files) not in ({"version", "algorithm", "templates"}, {"version", "algorithm", "templates", "metadata"})
                        or not np.array_equal(archive["version"], [_PROFILE_VERSION])
                        or not np.array_equal(archive["algorithm"], [_PROFILE_ALGORITHM])):
                    raise ValueError("Unsupported profile format")
                values = archive["templates"]
                if values.ndim != 2 or values.shape[1] != _FEATURE_SIZE or not _MIN_SAMPLES <= values.shape[0] <= _MAX_SAMPLES:
                    raise ValueError("Invalid profile dimensions")
                templates = np.stack([_normalized(item) for item in values])
                if float(np.min(templates @ templates.T)) < 0.25:
                    raise ValueError("Inconsistent profile")
                return templates
        except IdentityError:
            raise
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
            raise IdentityError("Профиль владельца повреждён или недоступен. Удалите его в настройках и зарегистрируйтесь заново.") from exc

    def metadata(self) -> dict:
        templates = self.load()
        if templates is None:
            return {}
        import numpy as np
        from .identity_calibration import audit_calibration, profile_statistics

        try:
            with np.load(self.path, allow_pickle=False) as archive:
                meta = json.loads(str(archive["metadata"][0])) if "metadata" in archive.files else {}
            if not isinstance(meta, dict):
                raise ValueError("metadata must be an object")
            threshold = meta.get("threshold", .45)
            if type(threshold) not in (int, float) or not math.isfinite(threshold) or not .3 <= threshold <= .8:
                raise ValueError("threshold")
            negative_max = meta.get("negative_max")
            if negative_max is not None and (type(negative_max) not in (int, float)
                    or not math.isfinite(negative_max) or not -1 <= negative_max <= 1):
                raise ValueError("negative_max")
            # Recompute safe scalar statistics for older profiles without changing
            # their templates or personal threshold on disk.
            return (meta | profile_statistics(templates)
                    | {"threshold": threshold, "sample_count": len(templates),
                       "audit": audit_calibration(templates, meta | {"threshold": threshold})})
        except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, zipfile.BadZipFile) as exc:
            raise IdentityError("Метаданные профиля повреждены. Зарегистрируйте владельца заново.") from exc

    def add_samples(self, samples, *, negatives=None, quality_policy_version=None):
        current = self.load()
        previous = self.metadata() if current is not None else None
        self.enroll((list(current) if current is not None else []) + list(samples),
                    negatives=negatives, _previous_calibration=previous,
                    quality_policy_version=(quality_policy_version if previous is None or
                        previous.get("quality_policy_version") == quality_policy_version else None))

    def remove_sample(self, index):
        current = self.load()
        if current is None or type(index) is not int or not 0 <= index < len(current):
            raise IdentityError("Образец не найден.")
        self.enroll([item for i, item in enumerate(current) if i != index],
                    _previous_calibration=self.metadata(),
                    quality_policy_version=self.metadata().get("quality_policy_version"))

    def delete(self) -> None:
        """Удалить известный файл профиля, не затрагивая соседние файлы."""
        try:
            self.path.unlink(missing_ok=True)
            # Это только временные файлы атомарной регистрации, оставшиеся
            # после аварийного завершения; произвольные соседние файлы сохранены.
            if self.directory.is_dir():
                for temporary in self.directory.glob(".profile-*.tmp"):
                    if temporary.is_file() or temporary.is_symlink():
                        temporary.unlink()
        except OSError as exc:
            raise IdentityError("Не удалось удалить профиль владельца. Проверьте права доступа.") from exc
