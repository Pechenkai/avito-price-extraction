"""Shared cache and provenance for candidate experiments."""

import json
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from .candidate_experiments import (
    CANDIDATE_CV_PROTOCOL,
    load_candidate_artifacts,
    save_candidate_artifacts,
    save_candidate_results,
)


def file_sha256(path: Path) -> str:
    """Hash a data or implementation file without loading it into memory."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def execute_or_load_candidate(
    root: Path,
    experiment: str,
    seed: int,
    parameters: dict,
    fit,
    *,
    allow_training: bool,
    full_configuration: bool,
    diagnostics=None,
):
    """Reuse a compatible artifact or fit and publish the experiment once."""
    artifacts = root / "artifacts"
    if full_configuration:
        try:
            cached = load_candidate_artifacts(artifacts, experiment)
            if cached is not None:
                manifest = cached["manifest"]
                if (
                    manifest.get("seed") == seed
                    and manifest.get("parameters") == parameters
                ):
                    if diagnostics is not None:
                        with ZipFile(
                            artifacts / CANDIDATE_CV_PROTOCOL / f"{experiment}.zip"
                        ) as archive:
                            cached["text_statistics"] = json.loads(
                                archive.read("text_statistics.json")
                            )
                    return cached
                print(f"{experiment}: параметры артефакта отличаются от текущих.")
        except (BadZipFile, OSError, KeyError, ValueError):
            print(f"{experiment}: артефакт не удалось прочитать.")
    if not allow_training:
        print(
            f"{experiment}: нет готового результата. Для обучения задайте AVITO_RUN_CLASSICAL=1."
        )
        return None

    result = fit()
    if diagnostics is not None:
        diagnostics(result)
    if full_configuration:
        if diagnostics is None:
            path = save_candidate_artifacts(
                artifacts, experiment, result, seed, parameters
            )
        else:
            destination = artifacts / CANDIDATE_CV_PROTOCOL / f"{experiment}.zip"
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=destination.parent) as directory:
                staged = save_candidate_artifacts(
                    Path(directory), experiment, result, seed, parameters
                )
                with ZipFile(staged, mode="a") as archive:
                    archive.writestr(
                        "text_statistics.json", json.dumps(result["text_statistics"])
                    )
                staged.replace(destination)
            path = destination
        save_candidate_results(
            experiment,
            result,
            seed,
            parameters,
            protocol=CANDIDATE_CV_PROTOCOL,
            artifact=str(path.relative_to(root)),
        )
    return result
