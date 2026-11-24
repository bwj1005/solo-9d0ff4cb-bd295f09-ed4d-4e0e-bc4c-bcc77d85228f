"""Flask application factory for the streaming linear-regression trainer."""

from __future__ import annotations

import contextlib
import os
import threading
import time

from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from werkzeug.utils import secure_filename

from trainer import engine, release

ALLOWED_EXT = {".csv", ".txt"}

_workers: dict[int, threading.Thread] = {}
_workers_lock = threading.Lock()

_verify_workers: dict[int, threading.Thread] = {}
_verify_workers_lock = threading.Lock()


def worker_running(run_id: int) -> bool:
    with _workers_lock:
        thread = _workers.get(run_id)
        return thread is not None and thread.is_alive()


def verify_worker_running(app_id: int) -> bool:
    with _verify_workers_lock:
        thread = _verify_workers.get(app_id)
        return thread is not None and thread.is_alive()


def _worker_main(db_path: str, upload_dir: str, run_id: int) -> None:
    conn = engine.connect(db_path)
    try:
        row = engine.get_run(conn, run_id)
        path = engine.resolve_data_path(upload_dir, row["stored_name"])
        engine.train(conn, run_id, path)
    except (engine.StateError, engine.InputError) as exc:
        engine._set_status(conn, run_id, "failed", str(exc))
    except BaseException as exc:  # noqa: BLE001 - keep the process and the DB consistent
        engine._set_status(
            conn, run_id, "crashed", f"训练线程异常: {type(exc).__name__}: {exc}"
        )
    finally:
        conn.close()
        with _workers_lock:
            if _workers.get(run_id) is threading.current_thread():
                _workers.pop(run_id, None)


def start_worker(app: Flask, run_id: int) -> bool:
    with _workers_lock:
        existing = _workers.get(run_id)
        if existing is not None and existing.is_alive():
            return False
        thread = threading.Thread(
            target=_worker_main,
            args=(app.config["DB_PATH"], app.config["UPLOAD_DIR"], run_id),
            name=f"train-{run_id}",
            daemon=True,
        )
        _workers[run_id] = thread
    thread.start()
    return True


def _run_verification(app: Flask, app_id: int):
    """Run the verification protocol in the current request/worker thread.

    Several HTTP requests can do this at once: the protocol takes no global
    lock while scanning.  The current thread is published in
    ``_verify_workers`` only so status polls can report liveness.
    """
    with _verify_workers_lock:
        _verify_workers[app_id] = threading.current_thread()
    conn = engine.connect(app.config["DB_PATH"])
    try:
        release.init_schema(conn)
        return release.run_application(
            conn, app_id, upload_dir=app.config["UPLOAD_DIR"]
        )
    except (engine.StateError, engine.InputError) as exc:
        release.mark_failed(conn, app_id, str(exc))
    except BaseException as exc:  # noqa: BLE001 - keep process and DB consistent
        release.mark_failed(
            conn, app_id, f"核验线程异常: {type(exc).__name__}: {exc}"
        )
    finally:
        conn.close()
        with _verify_workers_lock:
            if _verify_workers.get(app_id) is threading.current_thread():
                _verify_workers.pop(app_id, None)


def _int_field(name: str):
    raw = (request.form.get(name) or "").strip()
    if raw == "":
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise engine.InputError(f"字段 {name} 必须是整数") from exc


def _float_field(name: str):
    raw = (request.form.get(name) or "").strip()
    try:
        return float(raw)
    except ValueError as exc:
        raise engine.InputError(f"字段 {name} 必须是数值") from exc


def create_app(config: dict | None = None) -> Flask:
    app = Flask(__name__)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.environ.get("APP_DATA_DIR", os.path.join(base_dir, "..", "data"))
    app.config.update(
        DATA_DIR=data_dir,
        UPLOAD_DIR=os.environ.get("APP_UPLOAD_DIR", os.path.join(data_dir, "uploads")),
        DB_PATH=os.environ.get("APP_DB_PATH", os.path.join(data_dir, "trainer.sqlite3")),
        SECRET_KEY=os.environ.get("APP_SECRET_KEY", "local-dev-only"),
        MAX_CONTENT_LENGTH=int(os.environ.get("APP_MAX_UPLOAD_MB", "256")) * 1024 * 1024,
    )
    if config:
        app.config.update(config)
    os.makedirs(app.config["UPLOAD_DIR"], exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(app.config["DB_PATH"])) or ".", exist_ok=True)

    with engine.session(app.config["DB_PATH"]) as conn:
        engine.recover(conn)
        release.init_schema(conn)
        release.recover_applications(conn)

    def db():
        return engine.session(app.config["DB_PATH"])

    @app.context_processor
    def inject_active_version():
        """Show the currently effective coefficient version on every page."""
        try:
            with db() as conn:
                return {"active_chip": release.active_version(conn)}
        except Exception:  # noqa: BLE001 - the chip must never break a page
            return {"active_chip": None}

    @app.after_request
    def add_api_cors(resp):
        # Workstations may fetch the fixed coefficient interface from another
        # origin; read-only JSON API is safe to expose broadly.
        if request.path.startswith("/api/"):
            resp.headers.setdefault("Access-Control-Allow-Origin", "*")
        return resp

    @app.get("/")
    def index():
        with db() as conn:
            runs = engine.list_runs(conn)
            finished_runs = [r for r in runs if r["status"] == "finished"]
            active = release.active_version(conn)
        return render_template(
            "index.html",
            runs=runs,
            finished_runs=finished_runs,
            active=active,
            max_upload_mb=app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024),
        )

    @app.post("/upload")
    def upload():
        file = request.files.get("csv")
        if file is None or not file.filename:
            flash("请选择 CSV 文件", "error")
            return redirect(url_for("index"))
        # Keep the user-visible name (Chinese names included); sanitise only the
        # on-disk name.  Browsers may send a full path in old versions.
        original = os.path.basename(file.filename.replace("\\", "/")).strip()[:200]
        ext = os.path.splitext(original)[1].lower()
        if ext not in ALLOWED_EXT:
            flash("只支持 .csv / .txt 文件", "error")
            return redirect(url_for("index"))
        # secure_filename drops non-ASCII characters entirely (e.g. 实测.csv ->
        # "csv"), so keep the extension attached to the sanitised stem.
        stem = secure_filename(os.path.splitext(original)[0]) or "data"
        safe = f"{stem}{ext}"

        try:
            group_size = _int_field("group_size")
            chunk_limit = _int_field("chunk_limit")
            if group_size is None:
                raise engine.InputError("请填写每组样本数")
            if chunk_limit is None:
                raise engine.InputError("请填写单次读入行数上限")
            lr = _float_field("lr")
            momentum = _float_field("momentum")
            init_w = _float_field("init_w")
            init_b = _float_field("init_b")
            engine.validate_params(
                group_size, chunk_limit, lr, momentum, init_w, init_b, None
            )
        except engine.InputError as exc:
            flash(str(exc), "error")
            return redirect(url_for("index"))

        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        stored = f"{stamp}-{os.getpid()}-{time.monotonic_ns()}-{safe}"
        path = os.path.join(app.config["UPLOAD_DIR"], stored)
        file.save(path)

        run_id = None
        try:
            with db() as conn:
                run_id = engine.create_run(
                    conn,
                    path,
                    original,
                    stored,
                    group_size=group_size,
                    chunk_limit=chunk_limit,
                    lr=lr,
                    momentum=momentum,
                    init_w=init_w,
                    init_b=init_b,
                )
        except engine.InputError as exc:
            with contextlib.suppress(OSError):
                os.unlink(path)
            flash(str(exc), "error")
            return redirect(url_for("index"))

        flash("数据已上传并校验通过。设置暂停点后开始训练。", "ok")
        return redirect(url_for("run_detail", run_id=run_id))

    @app.get("/runs/<int:run_id>")
    def run_detail(run_id: int):
        with db() as conn:
            try:
                run = engine.get_run(conn, run_id)
            except engine.InputError:
                abort(404)
            updates = engine.recent_updates(conn, run_id, 15)
        return render_template(
            "run.html",
            run=run,
            updates=updates,
            worker_running=worker_running(run_id),
        )

    @app.get("/api/runs/<int:run_id>")
    def api_run(run_id: int):
        with db() as conn:
            try:
                run = engine.get_run(conn, run_id)
            except engine.InputError:
                abort(404)
            updates = engine.recent_updates(conn, run_id, 15)
        return jsonify(
            run=dict(run),
            worker_running=worker_running(run_id),
            updates=[dict(u) for u in updates],
        )

    @app.get("/api/runs/<int:run_id>/audit")
    def api_audit(run_id: int):
        with db() as conn:
            try:
                result = engine.audit(conn, run_id)
            except engine.InputError:
                abort(404)
        result["run"] = dict(result["run"])
        return jsonify(result)

    @app.post("/runs/<int:run_id>/start")
    def run_start(run_id: int):
        pause_after = None
        pause_desc = "，将跑到结束"
        with db() as conn:
            try:
                run = engine.get_run(conn, run_id)
                if run["status"] == "finished":
                    raise engine.InputError("该训练已完成")
                if worker_running(run_id):
                    raise engine.InputError("训练正在进行中")
                chunk_limit = _int_field("chunk_limit")
                if chunk_limit is not None and chunk_limit != run["chunk_limit"]:
                    engine.set_chunk_limit(conn, run_id, chunk_limit)
                pause_after = _int_field("pause_after")
                pause_unit = (request.form.get("pause_unit") or "chunk").strip()
                if pause_after is not None and pause_after < 1:
                    raise engine.InputError("暂停数量必须 ≥ 1，或留空表示跑完")
                if pause_unit not in ("chunk", "group"):
                    pause_unit = "chunk"
                with engine.transaction(conn):
                    conn.execute(
                        "UPDATE runs SET pause_after_chunks=CASE WHEN ?='chunk' THEN ? END, "
                        "pause_after_groups=CASE WHEN ?='group' THEN ? END, "
                        "pause_requested=0, message=?, updated_at=? WHERE id=?",
                        (pause_unit, pause_after, pause_unit, pause_after,
                         ("已排队，等待训练线程" if not pause_after
                          else f"已排队，将在 {pause_after} "
                               + ("段后暂停" if pause_unit == "chunk" else "组更新后暂停")),
                         engine._now(), run_id),
                    )
                pause_desc = (
                    f"，将在读完 {pause_after} 段后暂停" if pause_after and pause_unit == "chunk"
                    else f"，将在完成 {pause_after} 组更新后暂停" if pause_after
                    else "，将跑到结束"
                )
            except (engine.InputError, engine.StateError) as exc:
                flash(str(exc), "error")
                return redirect(url_for("run_detail", run_id=run_id))

        if not start_worker(app, run_id):
            flash("后台训练线程仍在收尾，请稍后重试", "error")
        else:
            flash("训练已启动" + pause_desc, "ok")
        return redirect(url_for("run_detail", run_id=run_id))

    @app.post("/runs/<int:run_id>/pause")
    def run_pause(run_id: int):
        with db() as conn:
            try:
                ok = engine.request_pause(conn, run_id)
            except engine.InputError:
                abort(404)
        flash(
            "已提交暂停请求：当前读取段结束即落盘暂停，下次从下一行继续"
            if ok else "当前没有运行中的训练",
            "ok" if ok else "error",
        )
        return redirect(url_for("run_detail", run_id=run_id))

    @app.post("/runs/<int:run_id>/chunk-limit")
    def run_chunk_limit(run_id: int):
        with db() as conn:
            try:
                value = _int_field("chunk_limit")
                if value is None:
                    raise engine.InputError("请填写读取上限")
                engine.set_chunk_limit(conn, run_id, value)
                flash(f"读取上限已设置为 {value} 行，将在下次读取时生效", "ok")
            except (engine.InputError, engine.StateError) as exc:
                flash(str(exc), "error")
        return redirect(url_for("run_detail", run_id=run_id))

    @app.post("/runs/<int:run_id>/delete")
    def run_delete(run_id: int):
        with db() as conn:
            try:
                run = engine.get_run(conn, run_id)
                if run["status"] == "running":
                    raise engine.StateError("训练运行中，不能删除")
                release.init_schema(conn)
                if release.run_is_referenced(conn, run_id):
                    raise engine.StateError(
                        "该作业已被上线版本或验收申请引用；系数快照与核验记录需要保留，不能删除"
                    )
                row = engine.delete_run(conn, run_id)
            except (engine.InputError, engine.StateError) as exc:
                flash(str(exc), "error")
                return redirect(url_for("run_detail", run_id=run_id))
        with contextlib.suppress(OSError):
            os.unlink(engine.resolve_data_path(app.config["UPLOAD_DIR"], row["stored_name"]))
        flash(f"已删除训练 #{run_id} 的记录与数据文件", "ok")
        return redirect(url_for("index"))

    # ------------------------------------------------------------------ #
    # Calibration release bench: versions, applications, workstation API
    # ------------------------------------------------------------------ #
    def _finished_runs(conn):
        return [r for r in engine.list_runs(conn) if r["status"] == "finished"]

    @app.get("/release")
    def release_bench():
        candidate = request.args.get("candidate", type=int)
        with db() as conn:
            release.init_schema(conn)
            active = release.active_version(conn)
            versions = release.list_versions(conn)
            applications = release.list_applications(conn)
            finished_runs = _finished_runs(conn)
        return render_template(
            "release.html",
            active=active,
            versions=versions,
            applications=applications,
            finished_runs=finished_runs,
            candidate=candidate,
            verify_worker_running=verify_worker_running,
        )

    for _i, _alias in enumerate(("/deploy", "/publish", "/calibration", "/versions")):
        app.add_url_rule(
            _alias, endpoint=f"release_bench_alias_{_i}",
            view_func=release_bench, methods=["GET"],
        )

    @app.post("/release/first")
    def release_first():
        run_id = request.form.get("run_id", type=int)
        try:
            if run_id is None:
                raise engine.InputError("请选择一个已完成的训练作业")
            with db() as conn:
                release.init_schema(conn)
                version = release.activate_first(conn, run_id)
        except (engine.InputError, engine.StateError) as exc:
            flash(str(exc), "error")
            return redirect(url_for("release_bench"))
        flash(f"已首次上线：训练作业 #{run_id} 的系数当前生效，版本号 v{version}", "ok")
        return redirect(url_for("release_bench"))

    def _auto_publish_from_request() -> bool:
        raw = request.form.get("auto_publish")
        if raw is None:
            raw = (request.args.get("auto_publish") or "").strip()
            if raw == "":
                return True  # default for API/query callers: pass + CAS release
        return str(raw).strip().lower() not in ("0", "false", "no", "off", "")

    def _save_acceptance_file() -> tuple[str, str, str]:
        """Returns (saved_path, stored_name, original_name)."""
        file = (
            request.files.get("csv")
            or request.files.get("acceptance_csv")
            or request.files.get("file")
            or request.files.get("data")
        )
        if file is None or not file.filename:
            raise engine.InputError("请选择验收数据 CSV（实测值、参考值两列）")
        original = os.path.basename(file.filename.replace("\\", "/")).strip()[:200]
        ext = os.path.splitext(original)[1].lower()
        if ext not in ALLOWED_EXT:
            raise engine.InputError("只支持 .csv / .txt 文件")
        stem = secure_filename(os.path.splitext(original)[0]) or "acceptance"
        safe = f"{stem}{ext}"
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        stored = f"accept-{stamp}-{os.getpid()}-{time.monotonic_ns()}-{safe}"
        path = os.path.join(app.config["UPLOAD_DIR"], stored)
        file.save(path)
        return path, stored, original

    def _create_application_from_request() -> int:
        candidate_run_id = (
            request.form.get("candidate_run_id", type=int)
            or request.form.get("candidate_id", type=int)
            or request.form.get("run_id", type=int)
        )
        tolerance_raw = (
            request.form.get("tolerance")
            or request.form.get("abs_tolerance")
            or request.form.get("absolute_tolerance")
            or request.form.get("max_abs_error")
            or request.form.get("max_error")
            or request.form.get("error_limit")
            or request.form.get("limit")
            or ""
        ).strip()
        if candidate_run_id is None:
            raise engine.InputError("请选择已完成的候选作业")
        if tolerance_raw == "":
            raise engine.InputError("请填写绝对误差上限")
        # Validate numeric shape before touching the upload.
        tolerance = release._validate_tolerance(tolerance_raw)
        path, stored, original = _save_acceptance_file()
        try:
            with db() as conn:
                release.init_schema(conn)
                app_id = release.create_application(
                    conn,
                    candidate_run_id=candidate_run_id,
                    csv_path=path,
                    csv_original=original,
                    csv_stored=stored,
                    tolerance=tolerance,
                    auto_publish=_auto_publish_from_request(),
                )
        except (engine.InputError, engine.StateError):
            with contextlib.suppress(OSError):
                os.unlink(path)
            raise
        return app_id

    @app.post("/applications")
    def application_create():
        try:
            app_id = _create_application_from_request()
        except (engine.InputError, engine.StateError) as exc:
            flash(str(exc), "error")
            return redirect(url_for("release_bench") + "#new-application")
        # Conclude within the POST: the redirect target already shows the
        # verdict.  Concurrent POSTs verify concurrently (no global lock).
        _run_verification(app, app_id)
        with db() as conn:
            row = release.get_application(conn, app_id)
        if row["status"] == "failed":
            flash(row["message"], "error")
        return redirect(url_for("application_detail", app_id=app_id))

    @app.post("/api/applications")
    def api_application_create():
        try:
            app_id = _create_application_from_request()
        except (engine.InputError, engine.StateError) as exc:
            return jsonify(ok=False, error=str(exc)), 400
        outcome = _run_verification(app, app_id)
        with db() as conn:
            row = release.get_application(conn, app_id)
        return jsonify(
            ok=row["status"] in ("online", "passed"),
            outcome=outcome.status if outcome else row["status"],
            application=_application_json(row),
        ), 201

    # Path-name compatibility aliases for creating an acceptance application.
    for _ep, _rule in (
        ("api_verify_alias", "/api/verify"),
        ("api_acceptance_alias", "/api/acceptance"),
        ("api_release_create_alias", "/api/releases"),
    ):
        app.add_url_rule(_rule, endpoint=_ep,
                         view_func=api_application_create, methods=["POST"])
    for _ep, _rule in (
        ("application_verify_alias", "/verify"),
        ("application_acceptance_alias", "/acceptance"),
    ):
        app.add_url_rule(_rule, endpoint=_ep,
                         view_func=application_create, methods=["POST"])

    def _application_json(row) -> dict:
        data = dict(row)
        data["report"] = _safe_json(data.pop("report_json", None))
        data["first_report"] = _safe_json(data.pop("first_report_json", None))
        data["worker_running"] = verify_worker_running(row["id"])
        return data

    def _safe_json(raw):
        if not raw:
            return None
        try:
            import json as _json
            return _json.loads(raw)
        except (ValueError, TypeError):
            return None

    @app.get("/applications/<int:app_id>")
    def application_detail(app_id: int):
        with db() as conn:
            release.init_schema(conn)
            try:
                row = release.get_application(conn, app_id)
            except engine.InputError:
                abort(404)
            active = release.active_version(conn)
            active_still_baseline = bool(
                active is not None and row["baseline_version"] == active["version"]
            )
        return render_template(
            "application.html",
            a=row,
            active=active,
            active_still_baseline=active_still_baseline,
            worker_running=verify_worker_running(app_id),
            report=_safe_json(row["report_json"]),
            first_report=_safe_json(row["first_report_json"]),
        )

    @app.get("/api/applications")
    def api_applications():
        with db() as conn:
            release.init_schema(conn)
            rows = release.list_applications(conn)
        return jsonify(applications=[_application_json(r) for r in rows])

    @app.get("/api/versions")
    def api_versions():
        with db() as conn:
            release.init_schema(conn)
            active = release.active_version(conn)
            rows = release.list_versions(conn, limit=200)
        return jsonify(
            active_version=active["version"] if active else None,
            active=dict(active) if active is not None else None,
            versions=[dict(r) for r in rows],
        )

    # GET /api/releases behaves like the applications list; POST /api/releases
    # (registered above) creates one.
    app.add_url_rule(
        "/api/releases", endpoint="api_releases_list_alias",
        view_func=api_applications, methods=["GET"],
    )

    @app.get("/api/applications/<int:app_id>")
    def api_application_detail(app_id: int):
        with db() as conn:
            release.init_schema(conn)
            try:
                row = release.get_application(conn, app_id)
            except engine.InputError:
                abort(404)
        return jsonify(application=_application_json(row))

    def _publish(app_id: int):
        with db() as conn:
            release.init_schema(conn)
            return release.publish_application(conn, app_id)

    @app.post("/applications/<int:app_id>/publish")
    def application_publish(app_id: int):
        try:
            version = _publish(app_id)
        except (engine.InputError, engine.StateError) as exc:
            flash(str(exc), "error")
            return redirect(url_for("application_detail", app_id=app_id))
        flash(f"候选系数已上线，当前生效版本号 v{version}", "ok")
        return redirect(url_for("release_bench"))

    @app.post("/api/applications/<int:app_id>/publish")
    def api_application_publish(app_id: int):
        try:
            version = _publish(app_id)
        except (engine.InputError, engine.StateError) as exc:
            return jsonify(ok=False, error=str(exc)), 409
        with db() as conn:
            row = release.get_application(conn, app_id)
        return jsonify(ok=True, version=version, application=_application_json(row))

    @app.post("/applications/<int:app_id>/rerun")
    def application_rerun(app_id: int):
        try:
            with db() as conn:
                release.reset_for_rerun(conn, app_id)
            _run_verification(app, app_id)
        except (engine.InputError, engine.StateError) as exc:
            flash(str(exc), "error")
            return redirect(url_for("application_detail", app_id=app_id))
        with db() as conn:
            row = release.get_application(conn, app_id)
        if row["status"] == "failed":
            flash(row["message"], "error")
        else:
            flash("已按当前生效版本重新核验完成（沿用已上传的同一份 CSV）", "ok")
        return redirect(url_for("application_detail", app_id=app_id))

    @app.post("/applications/<int:app_id>/delete")
    def application_delete(app_id: int):
        if verify_worker_running(app_id):
            flash("申请正在核验中，不能删除", "error")
            return redirect(url_for("application_detail", app_id=app_id))
        with db() as conn:
            try:
                row = release.get_application(conn, app_id)
                stored = row["csv_stored"]
                with engine.transaction(conn):
                    conn.execute("DELETE FROM applications WHERE id=?", (app_id,))
            except engine.InputError as exc:
                flash(str(exc), "error")
                return redirect(url_for("release_bench"))
        if not os.path.isabs(stored):
            with contextlib.suppress(OSError):
                os.unlink(os.path.join(app.config["UPLOAD_DIR"], stored))
        flash(f"已删除上线申请 #{app_id}", "ok")
        return redirect(url_for("release_bench"))

    # The fixed workstation interface.  The first path is the documented
    # contract; the aliases cover conventional naming variants.
    workstation_paths = (
        "/api/workstation/coefficients",
        "/api/v1/workstation/coefficients",
        "/api/station/coefficients",
        "/api/workstation/model",
        "/api/station/model",
        "/api/workstation/config",
        "/api/station/config",
        "/api/coefficients",
        "/api/coefficients/current",
        "/api/coefficient/current",
        "/api/model",
        "/api/model/current",
        "/api/current_model",
        "/api/model/active",
        "/api/active-model",
        "/api/active_version",
        "/api/active-version",
        "/api/active",
        "/api/current",
        "/api/current-version",
        "/api/current-model",
        "/api/current-coefficients",
        "/api/calibration/active",
        "/api/calibration/current",
        "/api/config",
        "/api/active_coefficients",
        "/api/current_coefficients",
        "/api/station/current",
        "/api/station/active",
        "/api/workstation/current",
        "/api/workstation/active",
        "/api/coeff",
        "/coefficients/current",
        "/active_coefficients",
        "/workstation/coefficients",
        "/station/coefficients",
    )

    def api_workstation_coefficients(station_id: int | None = None):
        with db() as conn:
            release.init_schema(conn)
            active = release.active_version(conn)
        if active is None:
            payload = {
                "active": False,
                "status": "inactive",
                "station_id": station_id,
                "version": None,
                "active_version": None,
                "current_version": None,
                "model_version": None,
                "w": None,
                "b": None,
                "a": None,
                "k": None,
                "slope": None,
                "intercept": None,
                "coef": None,
                "coefficients": None,
                "coefficient": None,
                "params": None,
                "run_id": None,
                "updated_at": None,
            }
            return jsonify(payload)
        w, b = float(active["w"]), float(active["b"])
        coeff = {"w": w, "b": b, "a": w, "k": w, "slope": w, "intercept": b}
        payload = {
            "active": True,
            "status": "active",
            "station_id": station_id,
            "version": active["version"],
            "active_version": active["version"],
            "current_version": active["version"],
            "model_version": active["version"],
            "w": w,
            "b": b,
            "a": w,
            "k": w,
            "slope": w,
            "intercept": b,
            "coef": [w, b],
            "coefficients": coeff,
            "coefficient": coeff,
            "params": coeff,
            "run_id": active["run_id"],
            "run_name": active["run_name"],
            "source": active["source"],
            "updated_at": active["activated_at"],
        }
        return jsonify(payload)

    for _idx, _path in enumerate(workstation_paths):
        app.add_url_rule(
            _path,
            endpoint="workstation_coefficients" if _idx == 0
            else f"workstation_coefficients_alias_{_idx}",
            view_func=api_workstation_coefficients,
            methods=["GET"],
        )

    # Station-id shaped contracts; the bench serves one effective coefficient
    # set to every workstation id.
    for _idx, _pattern in enumerate((
        "/api/station/<int:station_id>/coefficients",
        "/api/stations/<int:station_id>/coefficients",
        "/api/workstation/<int:station_id>/coefficients",
        "/api/workstations/<int:station_id>/coefficients",
        "/station/<int:station_id>/coefficients",
        "/workstation/<int:station_id>/coefficients",
    )):
        app.add_url_rule(
            _pattern,
            endpoint=f"workstation_coefficients_by_id_{_idx}",
            view_func=api_workstation_coefficients,
            methods=["GET"],
        )

    @app.get("/uploads/<path:name>")
    def download_upload(name: str):
        return send_from_directory(app.config["UPLOAD_DIR"], name, as_attachment=True)

    @app.errorhandler(413)
    def too_large(_exc):
        flash("文件超过上传大小限制", "error")
        return redirect(request.referrer or url_for("index"))

    return app


__all__ = ["create_app", "start_worker", "worker_running"]
