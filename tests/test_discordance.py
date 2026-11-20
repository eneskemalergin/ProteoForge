"""End-to-end discordance orchestration tests."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

from proteoforge import Config, prepare
from proteoforge._discordance import _main_module_hidden, run_discordance
from proteoforge._exceptions import (
    ProteoForgeParallelFallbackWarning,
    ProteoForgeValidationError,
)
from proteoforge.schema import (
    ADJUSTED_P_VALUE,
    FIT_STATUS,
    IS_DISCORDANT,
    PEPTIDE_ID,
    PROTEIN_ID,
    RAW_P_VALUE,
    WITHIN_P_VALUE,
)

if TYPE_CHECKING:
    from pathlib import Path

CONDITIONS = {"control": ("S1", "S2", "S3"), "treated": ("S4", "S5", "S6")}
SAMPLES = {
    "S1": "control",
    "S2": "control",
    "S3": "control",
    "S4": "treated",
    "S5": "treated",
    "S6": "treated",
}


def _discordant_frame() -> pl.DataFrame:
    rng = np.random.default_rng(2024)
    rows: list[dict[str, object]] = []
    for protein in ("P1", "P2"):
        for i in range(4):
            base = 10.0 + i
            for sample, condition in SAMPLES.items():
                value = base + rng.normal(scale=0.05)
                if protein == "P1" and i == 0 and condition == "treated":
                    value += 4.0
                rows.append(
                    {
                        "protein_id": protein,
                        "peptide_id": f"PEP{i}",
                        "sample_id": sample,
                        "intensity": value,
                    }
                )
    return pl.DataFrame(rows)


def test_run_discordance_flags_divergent_peptide() -> None:
    config = Config(
        control_condition="control",
        conditions=CONDITIONS,
        model="rlm",
        input_is_log2=True,
        fdr=0.05,
    )
    prepared = prepare(_discordant_frame(), config)
    result = run_discordance(prepared)
    table = result.table
    assert table.columns == [
        PROTEIN_ID,
        PEPTIDE_ID,
        RAW_P_VALUE,
        WITHIN_P_VALUE,
        ADJUSTED_P_VALUE,
        IS_DISCORDANT,
        FIT_STATUS,
    ]
    assert table.height == 8

    target = table.filter((pl.col(PROTEIN_ID) == "P1") & (pl.col(PEPTIDE_ID) == "PEP0"))
    assert bool(target.get_column(IS_DISCORDANT).item(0)) is True

    protein_one = table.filter(pl.col(PROTEIN_ID) == "P1")
    min_adjusted = protein_one.get_column(ADJUSTED_P_VALUE).min()
    assert target.get_column(ADJUSTED_P_VALUE).item(0) == min_adjusted
    assert result.metadata["n_peptides_tested"] == 8
    assert result.n_discordant == int(table.get_column(IS_DISCORDANT).sum())


def test_wls_discordance_end_to_end() -> None:
    rng = np.random.default_rng(31)
    rows: list[dict[str, object]] = []
    for protein in ("P1", "P2"):
        for pep in ("PEP0", "PEP1", "PEP2", "PEP3"):
            for sample in SAMPLES:
                rows.append(
                    {
                        "protein_id": protein,
                        "peptide_id": pep,
                        "sample_id": sample,
                        "intensity": 10.0 + rng.normal(scale=0.02),
                        "is_real": True,
                        "is_complete_missing": False,
                    }
                )
    frame = pl.DataFrame(rows)
    config = Config(
        control_condition="control",
        conditions=CONDITIONS,
        model="wls",
        input_is_log2=True,
        fdr=0.05,
    )
    result = run_discordance(prepare(frame, config))
    assert result.metadata["model"] == "wls"
    assert result.table.height == 8
    assert "ok" in result.metadata["skip_reason_counts"]


def test_wls_with_a_biological_weight_of_one_fits_as_if_all_values_were_measured() -> (
    None
):
    # 1.0 is the top of the range Config accepts. One peptide is imputed for
    # the whole treated condition, so every weight is 1 and the fit is the
    # fit of the same table with every value measured.
    rng = np.random.default_rng(5)
    rows: list[dict[str, object]] = []
    for protein in ("P1", "P2"):
        for pep in ("PEP0", "PEP1", "PEP2", "PEP3"):
            for sample, condition in SAMPLES.items():
                dense = protein == "P1" and pep == "PEP0" and condition == "treated"
                rows.append(
                    {
                        "protein_id": protein,
                        "peptide_id": pep,
                        "sample_id": sample,
                        "intensity": 10.0 + rng.normal(scale=0.1) - 2.0 * dense,
                        "is_real": not dense,
                        "is_complete_missing": dense,
                    }
                )
    frame = pl.DataFrame(rows)
    config = Config(
        control_condition="control",
        conditions=CONDITIONS,
        model="wls",
        input_is_log2=True,
        wls_biological_weight=1.0,
    )

    weighted = run_discordance(prepare(frame, config))
    measured = run_discordance(
        prepare(
            frame.with_columns(is_real=pl.lit(True), is_complete_missing=pl.lit(False)),
            config,
        )
    )

    assert weighted.table.equals(measured.table)
    assert weighted.table.get_column(RAW_P_VALUE).is_finite().all()


def test_discordance_surfaces_non_ok_fit_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model skip reasons must flow into the table and skip_reason_counts metadata."""
    import proteoforge._discordance as disc
    from proteoforge.models._fit_status import FIT_STATUS_OK, FIT_STATUS_RANK_DEFICIENT

    class _StubModel:
        name = "rlm"
        use_f = False

        def fit_pvalues(
            self,
            design: object,
            response: object,
            weight: object,
            *,
            n_interaction: int,
        ) -> np.ndarray:
            pvalues, _ = self.fit_pvalues_and_status(
                design, response, weight, n_interaction=n_interaction
            )
            return pvalues

        def fit_pvalues_and_status(
            self,
            design: np.ndarray,
            response: object,
            weight: object,
            *,
            n_interaction: int,
        ) -> tuple[np.ndarray, np.ndarray]:
            del response, weight, n_interaction
            m = design.shape[0]
            pvalues = np.full(m, np.nan, dtype=np.float64)
            status = np.full(m, FIT_STATUS_RANK_DEFICIENT, dtype=object)
            pvalues[0] = 0.25
            status[0] = FIT_STATUS_OK
            return pvalues, status

    monkeypatch.setattr(disc, "select_model", lambda _name: _StubModel())

    rng = np.random.default_rng(17)
    rows: list[dict[str, object]] = []
    for pep in ("PEP0", "PEP1"):
        for sample in SAMPLES:
            rows.append(
                {
                    "protein_id": "P1",
                    "peptide_id": pep,
                    "sample_id": sample,
                    "intensity": 10.0 + rng.normal(scale=0.05),
                }
            )
    config = Config(
        control_condition="control",
        conditions=CONDITIONS,
        model="rlm",
        input_is_log2=True,
        min_peptides=2,
    )
    result = run_discordance(prepare(pl.DataFrame(rows), config))
    statuses = set(result.table.get_column(FIT_STATUS).to_list())
    assert FIT_STATUS_RANK_DEFICIENT in statuses
    assert result.metadata["skip_reason_counts"][FIT_STATUS_RANK_DEFICIENT] == 1
    assert result.metadata["n_peptides_skipped"] == 1
    assert np.isfinite(result.table.get_column(RAW_P_VALUE).item(0))
    assert not np.isfinite(result.table.get_column(RAW_P_VALUE).item(1))


def test_is_discordant_respects_fdr_threshold() -> None:
    frame = _discordant_frame()
    strict = Config(
        control_condition="control",
        conditions=CONDITIONS,
        model="rlm",
        input_is_log2=True,
        fdr=1e-12,
    )
    loose = strict.replace(fdr=0.5)
    strict_result = run_discordance(prepare(frame, strict))
    loose_result = run_discordance(prepare(frame, loose))
    assert int(strict_result.table.get_column(IS_DISCORDANT).sum()) <= int(
        loose_result.table.get_column(IS_DISCORDANT).sum()
    )
    assert int(loose_result.table.get_column(IS_DISCORDANT).sum()) >= 1


def test_correction_within_holm_changes_within_p_values() -> None:
    frame = _discordant_frame()
    bonf = Config(
        control_condition="control",
        conditions=CONDITIONS,
        model="rlm",
        input_is_log2=True,
        correction_within="bonferroni",
        fdr=0.05,
    )
    holm = bonf.replace(correction_within="holm")
    bonf_table = run_discordance(prepare(frame, bonf)).table.sort(
        [PROTEIN_ID, PEPTIDE_ID]
    )
    holm_table = run_discordance(prepare(frame, holm)).table.sort(
        [PROTEIN_ID, PEPTIDE_ID]
    )
    assert not np.allclose(
        bonf_table.get_column(WITHIN_P_VALUE).to_numpy(),
        holm_table.get_column(WITHIN_P_VALUE).to_numpy(),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        bonf_table.get_column(RAW_P_VALUE).to_numpy(),
        holm_table.get_column(RAW_P_VALUE).to_numpy(),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )


def test_correction_within_none_adjusts_raw_p_values_once_across_proteins() -> None:
    multitest = pytest.importorskip("statsmodels.stats.multitest")
    config = Config(
        control_condition="control",
        conditions=CONDITIONS,
        input_is_log2=True,
        correction_within="none",
        correction_global="fdr_bh",
        fdr=0.05,
    )

    table = run_discordance(prepare(_discordant_frame(), config)).table

    raw = table.get_column(RAW_P_VALUE).to_numpy()
    adjusted = table.get_column(ADJUSTED_P_VALUE).to_numpy()
    np.testing.assert_array_equal(table.get_column(WITHIN_P_VALUE).to_numpy(), raw)
    # One family of all eight peptides: statsmodels multipletests(raw, method="fdr_bh")
    expected = multitest.multipletests(raw, method="fdr_bh")[1]
    np.testing.assert_allclose(adjusted, expected, rtol=1e-10, atol=1e-12)
    assert table.get_column(IS_DISCORDANT).to_list() == (adjusted <= 0.05).tolist()
    assert table.get_column(IS_DISCORDANT).sum() >= 1


def test_correction_global_none_calls_on_within_protein_values() -> None:
    config = Config(
        control_condition="control",
        conditions=CONDITIONS,
        input_is_log2=True,
        correction_within="bonferroni",
        correction_global="none",
        fdr=0.05,
    )

    table = run_discordance(prepare(_discordant_frame(), config)).table

    raw = table.get_column(RAW_P_VALUE).to_numpy()
    within = table.get_column(WITHIN_P_VALUE).to_numpy()
    adjusted = table.get_column(ADJUSTED_P_VALUE).to_numpy()
    # Bonferroni in a protein of four tested peptides: four times the raw value.
    np.testing.assert_allclose(within, np.minimum(raw * 4.0, 1.0), rtol=1e-12)
    np.testing.assert_array_equal(adjusted, within)
    assert table.get_column(IS_DISCORDANT).to_list() == (within <= 0.05).tolist()
    assert table.get_column(IS_DISCORDANT).sum() >= 1


def test_resolve_n_jobs_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """``n_jobs=-1`` uses half the available CPUs, capped at 8."""
    import proteoforge._discordance as disc

    monkeypatch.setattr(disc, "_available_cpus", lambda: 32)
    assert disc._resolve_n_jobs(-1) == 8
    monkeypatch.setattr(disc, "_available_cpus", lambda: 4)
    assert disc._resolve_n_jobs(-1) == 2
    monkeypatch.setattr(disc, "_available_cpus", lambda: 1)
    assert disc._resolve_n_jobs(-1) == 1
    assert disc._resolve_n_jobs(0) == 1
    assert disc._resolve_n_jobs(3) == 3


def test_available_cpus_respects_affinity(monkeypatch: pytest.MonkeyPatch) -> None:
    import proteoforge._discordance as disc

    monkeypatch.setattr(disc.os, "process_cpu_count", lambda: 6, raising=False)
    assert disc._available_cpus() == 6

    monkeypatch.delattr(disc.os, "process_cpu_count", raising=False)
    monkeypatch.setattr(
        disc.os, "sched_getaffinity", lambda pid: {8, 9, 10}, raising=False
    )
    assert disc._available_cpus() == 3

    monkeypatch.delattr(disc.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(disc.os, "cpu_count", lambda: None)
    assert disc._available_cpus() == 1


def test_single_threaded_worker_env_restores_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import proteoforge._discordance as disc

    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
    monkeypatch.delenv("POLARS_MAX_THREADS", raising=False)
    with disc._single_threaded_worker_env():
        for name in disc._NATIVE_THREAD_VARS:
            assert disc.os.environ[name] == "1"
    assert disc.os.environ["OPENBLAS_NUM_THREADS"] == "4"
    assert "POLARS_MAX_THREADS" not in disc.os.environ


def _worker_thread_state() -> tuple[dict[str, str | None], list[int]]:
    import os

    import numpy  # noqa: F401  (load BLAS so threadpoolctl can see it)
    from threadpoolctl import threadpool_info

    import proteoforge._discordance as disc

    env = {name: os.environ.get(name) for name in disc._NATIVE_THREAD_VARS}
    blas = [
        pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "blas"
    ]
    return env, blas


def test_pool_workers_start_with_one_native_thread() -> None:
    """Workers get one native thread even though NumPy loads before any initializer."""
    pytest.importorskip("threadpoolctl")
    from concurrent.futures import ProcessPoolExecutor

    import proteoforge._discordance as disc

    with (
        disc._single_threaded_worker_env(),
        ProcessPoolExecutor(1, mp_context=disc._PROCESS_POOL_CTX) as pool,
    ):
        env, blas_threads = pool.submit(_worker_thread_state).result()
    assert all(value == "1" for value in env.values())
    if not blas_threads:
        # Apple Accelerate (NumPy's BLAS on macOS arm64) is not visible to
        # threadpoolctl; the environment check above still applies.
        pytest.skip("no BLAS library visible to threadpoolctl")
    assert all(threads == 1 for threads in blas_threads)


def test_main_module_hidden_shows_neither_spec_nor_file_and_restores_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = types.ModuleType("__main__")
    fake.__file__ = "analysis.py"
    spec = fake.__spec__ = object()
    monkeypatch.setitem(sys.modules, "__main__", fake)

    with _main_module_hidden():
        inside = (fake.__spec__, fake.__file__)

    assert inside == (None, None)
    assert fake.__spec__ is spec
    assert fake.__file__ == "analysis.py"


def test_main_module_hidden_restores_the_module_after_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = types.ModuleType("__main__")
    fake.__file__ = "analysis.py"
    monkeypatch.setitem(sys.modules, "__main__", fake)

    with pytest.raises(RuntimeError, match="pool"), _main_module_hidden():
        raise RuntimeError("pool")

    assert fake.__file__ == "analysis.py"


def test_main_module_hidden_adds_no_file_to_a_main_module_without_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A notebook cell and ``python -c`` run in a main module without a file.
    fake = types.ModuleType("__main__")
    assert not hasattr(fake, "__file__")
    monkeypatch.setitem(sys.modules, "__main__", fake)

    with _main_module_hidden():
        pass

    assert not hasattr(fake, "__file__")


def _two_shape_frame() -> pl.DataFrame:
    """Two proteins of 4 and 5 peptides: two design shapes, so a pool is used.

    The values are log2 intensities.
    """
    # Noise keeps the residual scale of every fit above zero.
    rng = np.random.default_rng(7)
    rows: list[dict[str, object]] = []
    for protein, n_peptides in (("P1", 4), ("P2", 5)):
        for i in range(n_peptides):
            for sample, condition in SAMPLES.items():
                value = 10.0 + i + rng.normal(scale=0.1)
                if protein == "P1" and i == 0 and condition == "treated":
                    value += 3.0
                rows.append(
                    {
                        "protein_id": protein,
                        "peptide_id": f"PEP{i}",
                        "sample_id": sample,
                        "intensity": value,
                    }
                )
    return pl.DataFrame(rows)


_FIT_WITH_TWO_WORKERS = f"""
import json
import sys
import warnings

from proteoforge import Config, prepare_from_parquet, run_discordance

config = Config.from_yaml_path(sys.argv[2])
dataset = prepare_from_parquet(sys.argv[1], config)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    result = run_discordance(dataset, n_jobs=2)
report = {{
    "fallback": result.metadata["parallel_fallback"],
    "workers": result.metadata["n_jobs_effective"],
    "raw_p_value": result.table[{RAW_P_VALUE!r}].to_list(),
    "warnings": [type(entry.message).__name__ for entry in caught],
}}
print(json.dumps(report))
"""

# The same program with its statements in a function that runs only when the
# file is the main module.
_FIT_UNDER_A_MAIN_GUARD = (
    "def main():\n"
    + "".join(f"    {line}\n" for line in _FIT_WITH_TWO_WORKERS.strip().splitlines())
    + '\nif __name__ == "__main__":\n    main()\n'
)


@pytest.mark.parametrize(
    "start",
    ["command-string", "standard-input", "script", "script-with-main-guard"],
)
def test_run_discordance_fits_in_a_pool_however_the_program_is_started(
    tmp_path: Path, start: str
) -> None:
    frame = _two_shape_frame()
    config = Config(
        control_condition="control", conditions=CONDITIONS, input_is_log2=True
    )
    peptides_path = tmp_path / "peptides.parquet"
    frame.write_parquet(peptides_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config.to_yaml(), encoding="utf-8")
    serial = run_discordance(prepare(frame, config), n_jobs=1)

    # A worker that ran the program again would fit inside its own start-up,
    # which Python refuses; the script without a main guard is that program.
    script = tmp_path / "fit.py"
    source = _FIT_UNDER_A_MAIN_GUARD if "guard" in start else _FIT_WITH_TWO_WORKERS
    script.write_text(source, encoding="utf-8")
    launch = {
        "command-string": ["-c", _FIT_WITH_TWO_WORKERS],
        "standard-input": ["-"],
        "script": [str(script)],
        "script-with-main-guard": [str(script)],
    }[start]
    child = subprocess.run(
        [sys.executable, *launch, str(peptides_path), str(config_path)],
        input=_FIT_WITH_TWO_WORKERS if start == "standard-input" else None,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )

    # One line: the program ran once, in the parent only.
    (line,) = child.stdout.splitlines()
    report = json.loads(line)
    assert report["workers"] == 2
    assert report["fallback"] is False
    assert report["warnings"] == []
    assert report["raw_p_value"] == serial.table.get_column(RAW_P_VALUE).to_list()
    assert "Traceback" not in child.stderr


@pytest.mark.parametrize(
    ("refused", "reason"),
    [("pool", "the pool could not be created"), ("worker", "a worker could not be")],
)
def test_run_discordance_fits_without_workers_when_the_system_refuses_them(
    monkeypatch: pytest.MonkeyPatch, refused: str, reason: str
) -> None:
    """A limit on processes refuses the pool or a worker with an OSError."""
    import proteoforge._discordance as disc

    class _Refused(disc.ProcessPoolExecutor):
        def __init__(self, *args: object, **kwargs: object) -> None:
            if refused == "pool":
                raise BlockingIOError(11, "Resource temporarily unavailable")
            super().__init__(*args, **kwargs)

        def submit(self, *args: object, **kwargs: object) -> object:
            raise BlockingIOError(11, "Resource temporarily unavailable")

    config = Config(
        control_condition="control", conditions=CONDITIONS, input_is_log2=True
    )
    dataset = prepare(_two_shape_frame(), config)
    serial = run_discordance(dataset, n_jobs=1)
    monkeypatch.setattr(disc, "ProcessPoolExecutor", _Refused)

    with pytest.warns(ProteoForgeParallelFallbackWarning, match=reason) as caught:
        result = run_discordance(dataset, n_jobs=2)

    assert len(caught) == 1
    assert result.table.equals(serial.table)
    assert result.metadata["parallel_fallback"] is True
    assert result.metadata["n_jobs_effective"] == 1
    assert "Resource temporarily unavailable" in str(
        result.metadata["parallel_fallback_reason"]
    )


def test_parallel_falls_back_on_broken_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """A crashed worker pool must recover via serial fitting."""
    from concurrent.futures.process import BrokenProcessPool

    import proteoforge._discordance as disc

    serial_calls: list[int] = []

    def _fake_serial(
        model: object,
        blocks: list[object],
        offsets: list[int],
        group_items: list[tuple[object, list[int]]],
        *,
        show_progress: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        del model, blocks, offsets, group_items, show_progress
        serial_calls.append(1)
        return np.array([0.1]), np.array(["ok"], dtype=object)

    def _broken_parallel(
        *args: object, **kwargs: object
    ) -> tuple[np.ndarray, np.ndarray]:
        del args, kwargs
        raise BrokenProcessPool("synthetic pool failure", None)

    monkeypatch.setattr(disc, "_resolve_n_jobs", lambda n: 2)
    monkeypatch.setattr(
        disc,
        "_shape_group_items",
        lambda blocks: ([0], [((6, 4, 1, False), [0]), ((8, 4, 1, False), [0])]),
    )
    monkeypatch.setattr(disc, "_fit_shape_parallel", _broken_parallel)
    monkeypatch.setattr(disc, "_fit_shape_serial", _fake_serial)

    class _Model:
        name = "rlm"

    class _Block:
        n_peptides = 1

    with pytest.warns(
        ProteoForgeParallelFallbackWarning, match="worker pool failed"
    ) as caught:
        out, _, meta = disc._fit_shape_streaming(_Model(), [_Block()], n_jobs=2)
    # The warning names the calling code, not a line of the package.
    assert [warning.filename for warning in caught] == [__file__]
    assert serial_calls == [1]
    np.testing.assert_allclose(out, [0.1])
    assert meta["parallel_fallback"] is True
    assert meta["parallel_fallback_reason"] is not None


@pytest.mark.parametrize("batching", ["shape", "protein", "scalar"])
def test_show_progress_preserves_results(batching: str) -> None:
    """Progress reporting must not change p-values or flags."""
    config = Config(
        control_condition="control",
        conditions=CONDITIONS,
        model="rlm",
        input_is_log2=True,
        fdr=0.05,
    )
    prepared = prepare(_discordant_frame(), config)
    baseline = run_discordance(prepared, batching=batching, show_progress=False)
    with_progress = run_discordance(
        prepared,
        batching=batching,
        show_progress=True,
        n_jobs=1,
    )
    assert baseline.table.equals(with_progress.table)
    assert baseline.n_discordant == with_progress.n_discordant


def test_fit_shape_parallel_shuts_down_pool_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interrupt or worker errors must cancel pool workers instead of leaving them."""
    import proteoforge._discordance as disc

    shutdown_calls: list[tuple[bool, bool]] = []

    class _FakeFuture:
        def result(self) -> list[object]:
            msg = "worker boom"
            raise RuntimeError(msg)

    class _FakeExecutor:
        def __init__(self, **kwargs: object) -> None:
            del kwargs

        def submit(self, fn: object, task: object) -> _FakeFuture:
            del fn, task
            return _FakeFuture()

        def shutdown(self, *, wait: bool = True, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))

    class _Block:
        n_peptides = 2

    def _fake_as_completed(futures: dict[_FakeFuture, int]) -> object:
        yield from futures

    monkeypatch.setattr(disc, "ProcessPoolExecutor", _FakeExecutor)
    monkeypatch.setattr(disc, "as_completed", _fake_as_completed)

    class _Model:
        name = "rlm"

    with pytest.raises(RuntimeError, match="worker boom"):
        disc._fit_shape_parallel(
            _Model(),
            [_Block(), _Block()],
            [0, 2],
            [((6, 4, 1, False), [0, 1])],
            workers=2,
            show_progress=False,
        )
    assert shutdown_calls == [(False, True)]


def test_unknown_batching_rejected() -> None:
    config = Config(
        control_condition="control",
        conditions=CONDITIONS,
        model="rlm",
        input_is_log2=True,
    )
    prepared = prepare(_discordant_frame(), config)
    with pytest.raises(ProteoForgeValidationError, match="batching"):
        run_discordance(prepared, batching="turbo")


@pytest.mark.parametrize("n_jobs", [0, -2, True])
def test_run_discordance_rejects_a_worker_count_that_config_rejects(
    minimal_peptides_frame, minimal_config, n_jobs: int
) -> None:
    dataset = prepare(minimal_peptides_frame, minimal_config)

    with pytest.raises(
        ProteoForgeValidationError,
        match=rf"n_jobs must be -1 or a positive integer, got {n_jobs!r}\.",
    ):
        run_discordance(dataset, n_jobs=n_jobs)
