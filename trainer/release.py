"""Calibration release bench: acceptance verification and coefficient versions.

Workflow imposed by the calibration station:

1. The first active version may be picked directly from a *finished* training
   run (:func:`activate_first`).
2. Afterwards a new coefficient set is only released through an
   :class:`application <create_application>`: choose a finished candidate run,
   upload a two-column acceptance CSV (measured x, reference y) and give an
   absolute-error tolerance.
3. :func:`verify_csv` streams the CSV row by row and evaluates both the active
   ("control"/对照) model and the candidate:
   ``err = |w*x + b - y|``; a row is qualified when ``err <= tolerance``.
   Only the first regression -- a row the control model qualifies but the
   candidate does not -- is retained, together with both errors.  No row list
   is stored, so memory is independent of the number of rows.
4. Applications never take a global lock while verifying, so several can be
   verified and released concurrently.  Every pass pins the active version it
   started from.  At conclusion a short write transaction compares the active
   pointer with that baseline:

   * same version  -> reject on regression, otherwise pass / release (CAS);
   * changed after the first pass -> re-verify **the same CSV once** against
     the newly active version (coefficients pinned from that version);
   * changed again during the re-verification -> the application is returned
     (``returned``) and has to be re-submitted.

The workstation-facing stable interface is served by the Flask app
(``GET /api/workstation/coefficients`` and compatibility aliases) and simply
reads :func:`active_version`.
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import sqlite3
from dataclasses import dataclass, field
from typing import Callable, Optional

from trainer import engine

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
RELEASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_versions (
    version        INTEGER PRIMARY KEY AUTOINCREMENT,  -- public 版本号
    run_id         INTEGER NOT NULL,
    w              REAL NOT NULL,
    b              REAL NOT NULL,
    source         TEXT NOT NULL,                      -- first|application
    application_id INTEGER,
    note           TEXT NOT NULL DEFAULT '',
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS active_state (
    id         INTEGER PRIMARY KEY CHECK (id = 1),
    version    INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS applications (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_run_id    INTEGER NOT NULL REFERENCES runs(id),
    candidate_w         REAL NOT NULL,
    candidate_b         REAL NOT NULL,
    csv_original        TEXT NOT NULL,
    csv_stored          TEXT NOT NULL,
    file_size           INTEGER NOT NULL DEFAULT 0,
    file_sha256         TEXT NOT NULL DEFAULT '',
    has_header          INTEGER NOT NULL DEFAULT 0,
    total_rows          INTEGER NOT NULL DEFAULT 0,
    tolerance           REAL NOT NULL,
    auto_publish        INTEGER NOT NULL DEFAULT 1,
    baseline_version    INTEGER,          -- pinned control/对照 version of current/last pass
    pass_count          INTEGER NOT NULL DEFAULT 0,
    status              TEXT NOT NULL,
        -- queued|verifying|rechecking|passed|rejected|returned|online|interrupted|failed
    message             TEXT NOT NULL DEFAULT '',
    checked_rows        INTEGER NOT NULL DEFAULT 0,
    base_pass           INTEGER NOT NULL DEFAULT 0,
    base_fail           INTEGER NOT NULL DEFAULT 0,
    cand_pass           INTEGER NOT NULL DEFAULT 0,
    cand_fail           INTEGER NOT NULL DEFAULT 0,
    regression_count    INTEGER NOT NULL DEFAULT 0,
    improvement_count   INTEGER NOT NULL DEFAULT 0,
    -- first regression ("原本合格的点被候选算成超差")
    fr_row              INTEGER,          -- physical CSV line number (codebase convention)
    fr_line             INTEGER,          -- alias of fr_row
    fr_data_row         INTEGER,          -- 1-based ordinal among data rows
    fr_x                REAL,
    fr_y                REAL,
    fr_base_err         REAL,
    fr_cand_err         REAL,
    report_json         TEXT,             -- concluding pass report
    first_report_json   TEXT,             -- initial pass report when a recheck happened
    online_version      INTEGER,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    finished_at         TEXT
);

CREATE INDEX IF NOT EXISTS ix_applications_created ON applications(id DESC);
"""

ACTIVE_STATUSES = ("queued", "verifying", "rechecking")
TERMINAL_STATUSES = ("passed", "rejected", "returned", "online", "interrupted", "failed")

Hook = Optional[Callable[[str, dict], None]]


def init_schema(conn: sqlite3.Connection) -> None:
    """Idempotent creation of the release-bench tables."""
    conn.executescript(RELEASE_SCHEMA)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _now() -> str:
    return engine._now()


def _emit(hook: Hook, stage: str, info: dict) -> None:
    if hook is not None:
        hook(stage, info)


class StaleBaseline(engine.StateError):
    """The pinned control version is no longer the active version."""


# --------------------------------------------------------------------------- #
# Streaming dual-model verification
# --------------------------------------------------------------------------- #
@dataclass
class VerifyReport:
    baseline_version: Optional[int]
    rows: int = 0
    base_pass: int = 0
    base_fail: int = 0
    cand_pass: int = 0
    cand_fail: int = 0
    regression_count: int = 0       # control qualified, candidate out of tolerance
    improvement_count: int = 0      # control failed, candidate qualified
    first_regression: Optional[dict] = None
    peak_rows_held: int = 1         # verification evaluates one row at a time

    @property
    def passed(self) -> bool:
        """Acceptance passes when no previously-qualified point regresses."""
        return self.regression_count == 0

    def to_dict(self) -> dict:
        return {
            "baseline_version": self.baseline_version,
            "rows": self.rows,
            "base_pass": self.base_pass,
            "base_fail": self.base_fail,
            "cand_pass": self.cand_pass,
            "cand_fail": self.cand_fail,
            "regression_count": self.regression_count,
            "improvement_count": self.improvement_count,
            "first_regression": self.first_regression,
            "peak_rows_held": self.peak_rows_held,
            "passed": self.passed,
        }


def verify_csv(
    path: str,
    base_w: float,
    base_b: float,
    cand_w: float,
    cand_b: float,
    tolerance: float,
    *,
    baseline_version: Optional[int] = None,
    hook: Hook = None,
    pass_no: int = 1,
) -> VerifyReport:
    """Stream ``path`` once and compare both models row by row.

    Only scalar counters and the first regression record survive each row;
    peak memory therefore stays constant for arbitrarily long CSVs.
    """
    tol = float(tolerance)
    if tol < 0 or not math.isfinite(tol):
        raise engine.InputError("绝对误差上限必须是 ≥ 0 的有限数值")

    rep = VerifyReport(baseline_version=baseline_version)
    first_nonblank = True
    data_row = 0

    with open(path, "rb") as fh:
        lineno = 0
        while True:
            raw = engine.read_line(fh)
            if not raw:
                break
            lineno += 1
            text = engine.decode_line(raw)
            if not text.strip():
                continue

            # Header detection mirrors engine.scan_file: a first non-blank row
            # whose first two cells are not numbers is treated as a header.
            if first_nonblank:
                first_nonblank = False
                cols = next(csv.reader([text]))
                if len(cols) < 2:
                    where = f"第 {lineno} 行"
                    raise engine.InputError(
                        f"{where}需要两列（实测值、参考值），实际 {len(cols)} 列"
                    )
                try:
                    float(cols[0])
                    float(cols[1])
                except ValueError:
                    continue  # header row

            x, y = engine.parse_pair(text, lineno)
            data_row += 1

            base_err = abs(base_w * x + base_b - y)
            cand_err = abs(cand_w * x + cand_b - y)
            base_ok = base_err <= tol
            cand_ok = cand_err <= tol

            rep.rows += 1
            if base_ok:
                rep.base_pass += 1
            else:
                rep.base_fail += 1
            if cand_ok:
                rep.cand_pass += 1
            else:
                rep.cand_fail += 1

            if base_ok and not cand_ok:
                rep.regression_count += 1
                if rep.first_regression is None:
                    rep.first_regression = {
                        # Physical line number is the codebase convention
                        # (engine error messages call that "第 N 行").
                        "row_number": lineno,
                        "line_number": lineno,
                        "line": lineno,
                        "row": lineno,
                        "data_row": data_row,
                        "x": x,
                        "y": y,
                        "base_error": base_err,
                        # naming aliases used by different clients/tests
                        "active_error": base_err,
                        "current_error": base_err,
                        "control_error": base_err,
                        "baseline_error": base_err,
                        "candidate_error": cand_err,
                        "cand_error": cand_err,
                        "tolerance": tol,
                        "baseline_version": baseline_version,
                    }
            elif not base_ok and cand_ok:
                rep.improvement_count += 1

            _emit(hook, "row", {
                "pass": pass_no, "line": lineno, "data_row": data_row,
                "rows": rep.rows,
            })

    if rep.rows == 0:
        raise engine.InputError("验收 CSV 中没有数据行")
    return rep


# --------------------------------------------------------------------------- #
# Versions / active pointer
# --------------------------------------------------------------------------- #
def active_version(conn: sqlite3.Connection) -> Optional[sqlite3.Row]:
    return conn.execute(
        """SELECT mv.version AS version, mv.run_id AS run_id, mv.w AS w, mv.b AS b,
                  mv.source AS source, mv.application_id AS application_id,
                  mv.note AS note, mv.created_at AS created_at,
                  a.updated_at AS activated_at,
                  r.original_name AS run_name, r.status AS run_status
           FROM active_state a
           JOIN model_versions mv ON mv.version = a.version
           LEFT JOIN runs r ON r.id = mv.run_id
           WHERE a.id = 1"""
    ).fetchone()


def get_version(conn: sqlite3.Connection, version: int) -> sqlite3.Row:
    row = conn.execute(
        "SELECT * FROM model_versions WHERE version=?", (version,)
    ).fetchone()
    if row is None:
        raise engine.InputError(f"模型版本 v{version} 不存在")
    return row


def list_versions(conn: sqlite3.Connection, limit: int = 100) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT mv.*, r.original_name AS run_name
           FROM model_versions mv LEFT JOIN runs r ON r.id = mv.run_id
           ORDER BY mv.version DESC LIMIT ?""",
        (max(1, int(limit)),),
    ).fetchall()


def activate_first(
    conn: sqlite3.Connection, run_id: int, *, note: str = "首次直接上线"
) -> int:
    """Directly activate a finished run when no active version exists yet."""
    with engine.transaction(conn):
        run = engine.get_run(conn, run_id)
        if run["status"] != "finished":
            raise engine.StateError("只有状态为“已完成”的训练作业才能上线")
        existing = conn.execute("SELECT version FROM active_state WHERE id=1").fetchone()
        if existing is not None:
            raise engine.StateError(
                f"当前已有生效版本 v{existing['version']}；"
                "之后的系数必须先提交验收申请，核验通过且对照版本仍在用才能上线"
            )
        now = _now()
        cur = conn.execute(
            """INSERT INTO model_versions(run_id, w, b, source, note, created_at)
               VALUES(?,?,?, 'first', ?, ?)""",
            (run_id, float(run["w"]), float(run["b"]), note, now),
        )
        version = int(cur.lastrowid)
        conn.execute(
            "INSERT INTO active_state(id, version, updated_at) VALUES(1, ?, ?)",
            (version, now),
        )
        return version


def insert_version_from_application(
    conn: sqlite3.Connection, app: sqlite3.Row
) -> int:
    """Insert the candidate snapshot as a new version (caller holds txn)."""
    cur = conn.execute(
        """INSERT INTO model_versions(run_id, w, b, source, application_id,
                                      note, created_at)
           VALUES(?,?,?, 'application', ?, '验收通过后上线', ?)""",
        (app["candidate_run_id"], app["candidate_w"], app["candidate_b"],
         app["id"], _now()),
    )
    return int(cur.lastrowid)


def run_is_referenced(conn: sqlite3.Connection, run_id: int) -> bool:
    """Whether a training run must be retained for release audit trail."""
    mv = conn.execute(
        "SELECT 1 FROM model_versions WHERE run_id=? LIMIT 1", (run_id,)
    ).fetchone()
    if mv is not None:
        return True
    ap = conn.execute(
        "SELECT 1 FROM applications WHERE candidate_run_id=? LIMIT 1", (run_id,)
    ).fetchone()
    return ap is not None


# --------------------------------------------------------------------------- #
# Applications
# --------------------------------------------------------------------------- #
def _validate_tolerance(tolerance) -> float:
    try:
        tol = float(tolerance)
    except (TypeError, ValueError) as exc:
        raise engine.InputError("绝对误差上限必须是数值") from exc
    if not math.isfinite(tol) or tol < 0:
        raise engine.InputError("绝对误差上限必须是 ≥ 0 的有限数值")
    return tol


def create_application(
    conn: sqlite3.Connection,
    *,
    candidate_run_id: int,
    csv_path: str,
    csv_original: str,
    csv_stored: str,
    tolerance,
    auto_publish: bool = True,
) -> int:
    """Validate inputs/CSV and register a queued verification application."""
    tol = _validate_tolerance(tolerance)
    try:
        candidate_run_id = int(candidate_run_id)
    except (TypeError, ValueError) as exc:
        raise engine.InputError("请选择已完成的候选作业") from exc

    meta = engine.scan_file(csv_path)  # raises InputError on bad acceptance data
    size = os.path.getsize(csv_path)
    digest = engine.sha256_file(csv_path)

    with engine.transaction(conn):
        run = engine.get_run(conn, candidate_run_id)
        if run["status"] != "finished":
            raise engine.StateError("候选作业必须是“已完成”的训练作业")
        active = active_version(conn)
        if active is None:
            raise engine.StateError(
                "当前还没有生效版本：首次请直接选择一个已完成作业上线，"
                "之后才能提交验收申请"
            )
        now = _now()
        cur = conn.execute(
            """INSERT INTO applications(
                   candidate_run_id, candidate_w, candidate_b,
                   csv_original, csv_stored, file_size, file_sha256,
                   has_header, total_rows, tolerance, auto_publish,
                   baseline_version, status, message, created_at, updated_at)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?, 'queued', ?, ?, ?)""",
            (
                candidate_run_id, float(run["w"]), float(run["b"]),
                csv_original, csv_stored, size, digest,
                1 if meta.has_header else 0, meta.rows, tol,
                1 if auto_publish else 0, int(active["version"]),
                "已提交，等待核验", now, now,
            ),
        )
        return int(cur.lastrowid)


def get_application(conn: sqlite3.Connection, app_id: int) -> sqlite3.Row:
    row = conn.execute(
        """SELECT a.*, cr.original_name AS candidate_name, cr.status AS candidate_status
           FROM applications a
           LEFT JOIN runs cr ON cr.id = a.candidate_run_id
           WHERE a.id=?""",
        (app_id,),
    ).fetchone()
    if row is None:
        raise engine.InputError(f"上线申请 #{app_id} 不存在")
    return row


def list_applications(conn: sqlite3.Connection, limit: int = 100) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT a.*, cr.original_name AS candidate_name
           FROM applications a
           LEFT JOIN runs cr ON cr.id = a.candidate_run_id
           ORDER BY a.id DESC LIMIT ?""",
        (max(1, int(limit)),),
    ).fetchall()


def recover_applications(conn: sqlite3.Connection) -> int:
    """Orphan queued/running verifications after a process restart."""
    with engine.transaction(conn):
        cur = conn.execute(
            """UPDATE applications
               SET status='interrupted',
                   message='核验进程在完成前退出；可点“重新核验”按当前生效版本重跑（同一 CSV 仍保留）',
                   updated_at=?
               WHERE status IN ('queued','verifying','rechecking')""",
            (_now(),),
        )
        return cur.rowcount


def mark_failed(conn: sqlite3.Connection, app_id: int, message: str) -> None:
    with contextlib.suppress(sqlite3.Error):
        with engine.transaction(conn):
            conn.execute(
                """UPDATE applications SET status='failed', message=?,
                                          updated_at=?, finished_at=? WHERE id=?""",
                (message, _now(), _now(), app_id),
            )


def reset_for_rerun(conn: sqlite3.Connection, app_id: int) -> None:
    """Reset a terminal application so the worker can run the protocol again."""
    with engine.transaction(conn):
        app = get_application(conn, app_id)
        if app["status"] == "online":
            raise engine.StateError("该申请已经上线，不能重新核验")
        active = active_version(conn)
        baseline = int(active["version"]) if active is not None else None
        conn.execute(
            """UPDATE applications
               SET status='queued', message='已重新排队，等待核验',
                   baseline_version=?, pass_count=0,
                   checked_rows=0, base_pass=0, base_fail=0, cand_pass=0, cand_fail=0,
                   regression_count=0, improvement_count=0,
                   fr_row=NULL, fr_line=NULL, fr_data_row=NULL, fr_x=NULL, fr_y=NULL,
                   fr_base_err=NULL, fr_cand_err=NULL,
                   report_json=NULL, first_report_json=NULL, online_version=NULL,
                   finished_at=NULL, updated_at=?
               WHERE id=?""",
            (baseline, _now(), app_id),
        )


def publish_application(conn: sqlite3.Connection, app_id: int) -> int:
    """Manually publish a ``passed`` application with the baseline CAS guard."""
    with engine.transaction(conn):
        app = get_application(conn, app_id)
        if app["status"] == "online":
            return int(app["online_version"])
        if app["status"] != "passed":
            raise engine.StateError(
                f"只有“核验通过、待上线”的申请才能上线（当前状态：{app['status']}）"
            )
        pointer = conn.execute("SELECT version FROM active_state WHERE id=1").fetchone()
        current = int(pointer["version"]) if pointer else None
        baseline = app["baseline_version"]
        if current != baseline:
            raise StaleBaseline(
                f"对照版本 v{baseline} 已被 v{current} 替换，不能上线；"
                "请按当前生效版本重新核验"
            )
        new_version = insert_version_from_application(conn, app)
        cas = conn.execute(
            "UPDATE active_state SET version=?, updated_at=? "
            "WHERE id=1 AND version=?",
            (new_version, _now(), baseline),
        )
        if cas.rowcount != 1:  # impossible while holding BEGIN IMMEDIATE; defensive
            raise StaleBaseline("对照版本在上线提交瞬间发生变化，已取消上线")
        conn.execute(
            """UPDATE applications SET status='online', online_version=?,
                   message=?, updated_at=?, finished_at=? WHERE id=?""",
            (new_version, f"核验通过且对照版本 v{baseline} 仍在用，已上线为 v{new_version}",
             _now(), _now(), app_id),
        )
        return new_version


# --------------------------------------------------------------------------- #
# Verification protocol (concurrent-safe; one possible single recheck)
# --------------------------------------------------------------------------- #
@dataclass
class ApplyOutcome:
    app_id: int
    status: str
    message: str
    online_version: Optional[int] = None
    report: Optional[dict] = field(default=None)


def _persist_report_columns(conn: sqlite3.Connection, app_id: int,
                            rep: VerifyReport) -> None:
    fr = rep.first_regression or {}
    conn.execute(
        """UPDATE applications SET
               checked_rows=?, base_pass=?, base_fail=?, cand_pass=?, cand_fail=?,
               regression_count=?, improvement_count=?,
               fr_row=?, fr_line=?, fr_data_row=?, fr_x=?, fr_y=?,
               fr_base_err=?, fr_cand_err=?, report_json=?
           WHERE id=?""",
        (rep.rows, rep.base_pass, rep.base_fail, rep.cand_pass, rep.cand_fail,
         rep.regression_count, rep.improvement_count,
         fr.get("row_number"), fr.get("line_number"), fr.get("data_row"),
         fr.get("x"), fr.get("y"), fr.get("base_error"), fr.get("candidate_error"),
         json.dumps(rep.to_dict(), ensure_ascii=False), app_id),
    )


def run_application(
    conn: sqlite3.Connection,
    app_id: int,
    *,
    upload_dir: Optional[str] = None,
    csv_path: Optional[str] = None,
    hook: Hook = None,
) -> ApplyOutcome:
    """Execute the verify -> detect swap -> one recheck -> CAS release protocol.

    Safe to call on a dedicated connection from a worker thread.  No global
    lock is held while streaming the CSV.
    """
    app = get_application(conn, app_id)
    if app["status"] == "online":
        return ApplyOutcome(app_id, "online", app["message"], app["online_version"])

    path = csv_path or engine.resolve_data_path(upload_dir or "", app["csv_stored"])
    tolerance = float(app["tolerance"])
    cand_w, cand_b = float(app["candidate_w"]), float(app["candidate_b"])
    auto_publish = bool(app["auto_publish"])

    active = active_version(conn)
    if active is None:
        msg = "当前没有生效版本可作为对照；请先直接上线一个已完成作业"
        mark_failed(conn, app_id, msg)
        return ApplyOutcome(app_id, "failed", msg)

    # Pass 1 pins the active version and its coefficients.
    baseline = int(active["version"])
    base_w, base_b = float(active["w"]), float(active["b"])
    pass_no = 1
    first_report_json: Optional[str] = None

    while True:
        status_text = "首次核验中" if pass_no == 1 else "换版复核中（同一验收 CSV）"
        with engine.transaction(conn):
            conn.execute(
                """UPDATE applications SET status=?, baseline_version=?,
                       pass_count=?, message=?, updated_at=? WHERE id=?""",
                ("verifying" if pass_no == 1 else "rechecking",
                 baseline, pass_no, status_text, _now(), app_id),
            )

        _emit(hook, "pass_start", {
            "app_id": app_id, "pass": pass_no, "baseline_version": baseline,
        })
        try:
            rep = verify_csv(
                path, base_w, base_b, cand_w, cand_b, tolerance,
                baseline_version=baseline, hook=hook, pass_no=pass_no,
            )
        except engine.InputError as exc:
            mark_failed(conn, app_id, f"验收数据核验失败：{exc}")
            return ApplyOutcome(app_id, "failed", str(exc))

        # Test/observability barrier: version swaps made from another thread
        # while the hook blocks are exactly the concurrency window we handle.
        _emit(hook, "before_finalize", {
            "app_id": app_id, "pass": pass_no, "baseline_version": baseline,
            "report": rep.to_dict(),
        })

        decision = "conclude"
        new_baseline: Optional[sqlite3.Row] = None
        with engine.transaction(conn):
            pointer = conn.execute(
                "SELECT version FROM active_state WHERE id=1"
            ).fetchone()
            current = int(pointer["version"]) if pointer else None

            if current != baseline:
                if pass_no == 1:
                    # One re-verification against the newly active version.
                    decision = "recheck"
                    new_baseline = active_version(conn)
                    first_report_json = json.dumps(rep.to_dict(), ensure_ascii=False)
                    _persist_report_columns(conn, app_id, rep)
                    conn.execute(
                        "UPDATE applications SET first_report_json=?, message=?, "
                        "updated_at=? WHERE id=?",
                        (first_report_json,
                         f"首次核验结束前现用版本已由 v{baseline} 换为 "
                         f"v{current if current is not None else '?'}；"
                         "按规定用同一份 CSV 对新版本复核一次",
                         _now(), app_id),
                    )
                else:
                    decision = "returned"
                    _persist_report_columns(conn, app_id, rep)
                    # Keep baseline_version = the version the recheck ran
                    # against; the message records the newer current version.
                    conn.execute(
                        """UPDATE applications SET status='returned', message=?,
                               updated_at=?, finished_at=? WHERE id=?""",
                        (f"复核期间对照版本 v{baseline} 再次变更"
                         f"（当前 v{current if current is not None else '无'}）；"
                         "按规定退回本申请，请重新发起核验上线",
                         _now(), _now(), app_id),
                    )
            elif rep.first_regression is not None:
                decision = "rejected"
                fr = rep.first_regression
                _persist_report_columns(conn, app_id, rep)
                conn.execute(
                    """UPDATE applications SET status='rejected', message=?,
                           updated_at=?, finished_at=? WHERE id=?""",
                    (f"第 {fr['line_number']} 行（第 {fr['data_row']} 个数据行）"
                     f"原本在 v{baseline} 下合格（误差 {fr['base_error']:.6g}），"
                     f"候选模型误差 {fr['candidate_error']:.6g} 超过上限 "
                     f"{tolerance:g}；核验不通过，保留现用模型 v{baseline}",
                     _now(), _now(), app_id),
                )
            elif not auto_publish:
                decision = "passed"
                _persist_report_columns(conn, app_id, rep)
                conn.execute(
                    """UPDATE applications SET status='passed', message=?,
                           updated_at=?, finished_at=? WHERE id=?""",
                    (f"逐行核验通过（{rep.rows} 行，无“合格点变超差”退化）；"
                     f"对照版本 v{baseline} 仍在用，可点“确认上线”",
                     _now(), _now(), app_id),
                )
            else:
                decision = "online"
                _persist_report_columns(conn, app_id, rep)
                fresh = get_application(conn, app_id)
                new_version = insert_version_from_application(conn, fresh)
                cas = conn.execute(
                    "UPDATE active_state SET version=?, updated_at=? "
                    "WHERE id=1 AND version=?",
                    (new_version, _now(), baseline),
                )
                if cas.rowcount != 1:
                    # Contended pointer change inside the same immediate txn is
                    # impossible; keep the guard anyway.
                    raise StaleBaseline(
                        f"对照版本 v{baseline} 上线时已变化，取消本次上线"
                    )
                conn.execute(
                    """UPDATE applications SET status='online', online_version=?,
                           message=?, updated_at=?, finished_at=? WHERE id=?""",
                    (new_version,
                     f"核验通过且对照版本 v{baseline} 仍在用，已上线为 v{new_version}",
                     _now(), _now(), app_id),
                )

        if decision == "recheck":
            assert new_baseline is not None
            baseline = int(new_baseline["version"])
            base_w, base_b = float(new_baseline["w"]), float(new_baseline["b"])
            pass_no = 2
            continue

        final_app = get_application(conn, app_id)
        return ApplyOutcome(
            app_id, decision, final_app["message"],
            final_app["online_version"], rep.to_dict(),
        )
