"""Tests for the calibration release bench.

Covers:
* first direct activation of a finished job;
* streaming dual-model acceptance verification and first-regression report;
* memory staying flat as the CSV grows;
* CAS release guarded by the still-active control version;
* one automatic recheck after a mid-verification version swap;
* returned application when the version swaps again during recheck;
* two applications verifying concurrently against one baseline;
* web routes and the stable workstation coefficient interface.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import tracemalloc
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import create_app  # noqa: E402
from trainer import engine, release  # noqa: E402


def write_csv(path: str, rows, header: bool = True) -> str:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        if header:
            fh.write("measured,reference\n")
        for x, y in rows:
            fh.write(f"{x!r},{y!r}\n")
    return path


class ReleaseBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="release-test-")
        self.db = os.path.join(self.tmp, "t.sqlite3")
        self.conn = engine.connect(self.db)
        release.init_schema(self.conn)
        self._seq = 0

    def tearDown(self) -> None:
        self.conn.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def finished_run(self, w: float, b: float) -> int:
        """A 'finished' run whose released coefficients are exactly (w, b)."""
        self._seq += 1
        path = os.path.join(self.tmp, f"run-{self._seq}.csv")
        write_csv(path, [(0.0, 0.0), (1.0, 1.0)])
        rid = engine.create_run(
            self.conn, path, os.path.basename(path), path,
            group_size=2, chunk_limit=2, lr=0.01, momentum=0.0,
            init_w=w, init_b=b,
        )
        with engine.transaction(self.conn):
            self.conn.execute(
                "UPDATE runs SET status='finished', w=?, b=?, "
                "samples_done=2, updates_done=1 WHERE id=?",
                (w, b, rid),
            )
        return rid

    def application(self, cand_id: int, csv_path: str, tol: float = 0.5,
                    auto_publish: bool = True) -> int:
        return release.create_application(
            self.conn, candidate_run_id=cand_id, csv_path=csv_path,
            csv_original=os.path.basename(csv_path), csv_stored=csv_path,
            tolerance=tol, auto_publish=auto_publish,
        )

    def run_thread(self, app_id: int, csv_path: str, hook=None):
        """Run one application on its own connection (like the web worker)."""
        conn = engine.connect(self.db)
        try:
            return release.run_application(
                conn, app_id, csv_path=csv_path, hook=hook
            )
        finally:
            conn.close()


class TestFirstActivation(ReleaseBase):
    def test_direct_first_release_and_workstation_read_model(self):
        rid = self.finished_run(1.7, -0.3)
        version = release.activate_first(self.conn, rid)
        self.assertEqual(version, 1)
        active = release.active_version(self.conn)
        self.assertEqual((active["version"], active["w"], active["b"]),
                         (1, 1.7, -0.3))
        # A second direct activation is refused: afterwards acceptance first.
        rid2 = self.finished_run(2.0, 0.0)
        with self.assertRaises(engine.StateError):
            release.activate_first(self.conn, rid2)

    def test_application_requires_active_version_and_finished_candidate(self):
        acc = write_csv(os.path.join(self.tmp, "a.csv"), [(0, 0)])
        rid = self.finished_run(1.0, 0.0)
        with self.assertRaises(engine.StateError):
            self.application(rid, acc)
        release.activate_first(self.conn, rid)
        # ready (not finished) run cannot be a candidate
        path = os.path.join(self.tmp, "ready.csv")
        write_csv(path, [(0.0, 0.0)])
        ready = engine.create_run(
            self.conn, path, "ready.csv", path, group_size=1, chunk_limit=1,
            lr=.01, momentum=0.0, init_w=0, init_b=0,
        )
        with self.assertRaises(engine.StateError):
            self.application(ready, acc)


class TestVerification(ReleaseBase):
    def setUp(self):
        super().setUp()
        self.active_run = self.finished_run(1.0, 0.0)
        release.activate_first(self.conn, self.active_run)
        # row1 identical for both; row2 is the first regression; row3 too.
        self.acc = write_csv(os.path.join(self.tmp, "acc.csv"),
                             [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)])

    def test_first_regression_row_and_both_errors_keeps_active(self):
        bad = self.finished_run(2.0, 0.0)
        aid = self.application(bad, self.acc, tol=0.5)
        out = release.run_application(self.conn, aid, csv_path=self.acc)
        self.assertEqual(out.status, "rejected")
        row = release.get_application(self.conn, aid)
        # physical line 3 because line 1 is the header; 2nd data row
        self.assertEqual(row["status"], "rejected")
        self.assertEqual(row["fr_line"], 3)
        self.assertEqual(row["fr_row"], 3)
        self.assertEqual(row["fr_data_row"], 2)
        self.assertAlmostEqual(row["fr_base_err"], 0.0, places=12)
        self.assertAlmostEqual(row["fr_cand_err"], 1.0, places=12)
        self.assertEqual(row["regression_count"], 2)
        # current model untouched
        self.assertEqual(release.active_version(self.conn)["version"], 1)

    def test_headerless_row_numbering(self):
        path = write_csv(os.path.join(self.tmp, "nohead.csv"),
                         [(0.0, 0.0), (1.0, 1.0)], header=False)
        bad = self.finished_run(2.0, 0.0)
        aid = self.application(bad, path, tol=0.5)
        release.run_application(self.conn, aid, csv_path=path)
        row = release.get_application(self.conn, aid)
        self.assertEqual(row["fr_line"], 2)       # second physical line
        self.assertEqual(row["fr_data_row"], 2)

    def test_pass_auto_publishes_new_version(self):
        same = self.finished_run(1.0, 0.0)
        aid = self.application(same, self.acc, tol=0.5, auto_publish=True)
        out = release.run_application(self.conn, aid, csv_path=self.acc)
        self.assertEqual(out.status, "online")
        self.assertEqual(out.online_version, 2)
        active = release.active_version(self.conn)
        self.assertEqual((active["version"], active["w"], active["b"]),
                         (2, 1.0, 0.0))
        row = release.get_application(self.conn, aid)
        self.assertEqual(row["status"], "online")
        self.assertEqual(row["online_version"], 2)

    def test_manual_publish_requires_still_active_baseline(self):
        same = self.finished_run(1.0, 0.0)
        aid = self.application(same, self.acc, tol=0.5, auto_publish=False)
        out = release.run_application(self.conn, aid, csv_path=self.acc)
        self.assertEqual(out.status, "passed")
        self.assertEqual(release.publish_application(self.conn, aid), 2)
        # second publish is idempotent
        self.assertEqual(release.publish_application(self.conn, aid), 2)

        # stale passed application cannot publish after another release
        aid2 = self.application(same, self.acc, tol=0.5, auto_publish=False)
        release.run_application(self.conn, aid2, csv_path=self.acc)
        other = self.finished_run(1.0, 0.0)
        aid3 = self.application(other, self.acc, tol=0.5, auto_publish=True)
        release.run_application(self.conn, aid3, csv_path=self.acc)
        self.assertEqual(release.active_version(self.conn)["version"], 3)
        with self.assertRaises(release.StaleBaseline):
            release.publish_application(self.conn, aid2)

    def test_tolerance_boundary_is_inclusive(self):
        # base w=1 fits y=x exactly; candidate w=2 at x=.5 gives err exactly .5
        path = write_csv(os.path.join(self.tmp, "edge.csv"), [(0.5, 0.5)])
        cand = self.finished_run(2.0, 0.0)
        aid = self.application(cand, path, tol=0.5, auto_publish=False)
        out = release.run_application(self.conn, aid, csv_path=path)
        self.assertEqual(out.status, "passed")  # err == limit is qualified
        # any stricter limit makes the formerly qualified point a regression
        aid2 = self.application(cand, path, tol=0.4999999999, auto_publish=False)
        out2 = release.run_application(self.conn, aid2, csv_path=path)
        self.assertEqual(out2.status, "rejected")


class TestMemoryBound(ReleaseBase):
    def test_peak_memory_independent_of_row_count(self):
        def peak_for(n: int) -> tuple[int, int]:
            path = os.path.join(self.tmp, f"mem-{n}.csv")
            with open(path, "w") as fh:
                fh.write("x,y\n")
                for i in range(n):
                    fh.write(f"{(i % 97) * 0.1:.4f},{(i % 89) * 0.11 + 0.01:.4f}\n")
            tracemalloc.start()
            rep = release.verify_csv(path, 1.0, 0.0, 1.01, 0.02, 0.5)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return peak, rep.rows

        peak_small, n_small = peak_for(2_000)
        peak_big, n_big = peak_for(200_000)
        self.assertEqual((n_small, n_big), (2_000, 200_000))
        # 100x more rows must not materially raise peak retained memory.
        self.assertLess(
            peak_big - peak_small, 1_500_000,
            msg=f"peak small={peak_small} big={peak_big}",
        )
        self.assertLess(peak_big, 4_000_000)


class TestVersionSwapProtocol(ReleaseBase):
    def setUp(self):
        super().setUp()
        self.v1_run = self.finished_run(1.0, 0.0)
        release.activate_first(self.conn, self.v1_run)
        self.acc = write_csv(os.path.join(self.tmp, "acc.csv"),
                             [(float(i % 5), float(i % 5)) for i in range(40)])

    def _quick_online_app(self) -> int:
        rid = self.finished_run(1.0, 0.0)
        aid = self.application(rid, self.acc, tol=0.5)
        out = release.run_application(self.conn, aid, csv_path=self.acc)
        self.assertEqual(out.status, "online")
        return out.online_version

    def test_swap_before_conclusion_triggers_one_recheck(self):
        rid_a = self.finished_run(1.0, 0.0)
        aid_a = self.application(rid_a, self.acc, tol=0.5)
        reached1, allow1 = threading.Event(), threading.Event()
        reached2, allow2 = threading.Event(), threading.Event()

        def hook(stage, info):
            if stage == "before_finalize" and info["pass"] == 1:
                reached1.set()
                self.assertTrue(allow1.wait(5))
            if stage == "before_finalize" and info["pass"] == 2:
                reached2.set()
                self.assertTrue(allow2.wait(5))

        t = threading.Thread(target=self.run_thread, args=(aid_a, self.acc, hook))
        t.start()
        try:
            self.assertTrue(reached1.wait(5))
            v2 = self._quick_online_app()       # other app verifies + goes live
            self.assertEqual(v2, 2)
            allow1.set()
            self.assertTrue(reached2.wait(5))    # A rechecks same CSV vs v2
            allow2.set()
            t.join(10)
        finally:
            allow1.set(); allow2.set(); t.join(5)

        row = release.get_application(self.conn, aid_a)
        self.assertEqual(row["status"], "online", row["message"])
        self.assertEqual(row["pass_count"], 2)
        self.assertEqual(row["baseline_version"], 2)
        self.assertEqual(row["online_version"], 3)
        self.assertIsNotNone(row["first_report_json"])
        first = json.loads(row["first_report_json"])
        self.assertEqual(first["baseline_version"], 1)
        self.assertEqual(release.active_version(self.conn)["version"], 3)

    def test_second_swap_during_recheck_returns_application(self):
        rid_a = self.finished_run(1.0, 0.0)
        aid_a = self.application(rid_a, self.acc, tol=0.5)
        reached1, allow1 = threading.Event(), threading.Event()
        reached2, allow2 = threading.Event(), threading.Event()

        def hook(stage, info):
            if stage == "before_finalize" and info["pass"] == 1:
                reached1.set(); self.assertTrue(allow1.wait(5))
            elif stage == "before_finalize" and info["pass"] == 2:
                reached2.set(); self.assertTrue(allow2.wait(5))

        t = threading.Thread(target=self.run_thread, args=(aid_a, self.acc, hook))
        t.start()
        try:
            self.assertTrue(reached1.wait(5))
            self.assertEqual(self._quick_online_app(), 2)   # first swap
            allow1.set()
            self.assertTrue(reached2.wait(5))
            self.assertEqual(self._quick_online_app(), 3)   # swap during recheck
            allow2.set()
            t.join(10)
        finally:
            allow1.set(); allow2.set(); t.join(5)

        row = release.get_application(self.conn, aid_a)
        self.assertEqual(row["status"], "returned")
        self.assertEqual(row["pass_count"], 2)
        self.assertEqual(row["baseline_version"], 2)  # recheck baseline retained
        self.assertIsNone(row["online_version"])
        self.assertEqual(release.active_version(self.conn)["version"], 3)

    def test_two_apps_verify_concurrently_one_baseline_both_release(self):
        rid_d = self.finished_run(1.0, 0.0)
        rid_e = self.finished_run(1.0, 0.0)
        aid_d = self.application(rid_d, self.acc, tol=0.5)
        aid_e = self.application(rid_e, self.acc, tol=0.5)
        barrier = threading.Barrier(2, timeout=10)

        def hook(stage, info):
            if stage == "before_finalize" and info["pass"] == 1:
                barrier.wait()

        td = threading.Thread(target=self.run_thread, args=(aid_d, self.acc, hook))
        te = threading.Thread(target=self.run_thread, args=(aid_e, self.acc, hook))
        td.start(); te.start()
        td.join(20); te.join(20)
        self.assertFalse(td.is_alive() or te.is_alive())

        d = release.get_application(self.conn, aid_d)
        e = release.get_application(self.conn, aid_e)
        self.assertEqual(d["status"], "online", d["message"])
        self.assertEqual(e["status"], "online", e["message"])
        versions = {d["online_version"], e["online_version"]}
        self.assertEqual(versions, {2, 3})
        # Exactly one of them lost the baseline CAS and did one recheck.
        self.assertEqual(sorted([d["pass_count"], e["pass_count"]]), [1, 2])
        self.assertEqual(release.active_version(self.conn)["version"], 3)

    def test_verification_holds_no_global_lock(self):
        """A verifier blocked mid-scan must not block another application."""
        big = write_csv(os.path.join(self.tmp, "big.csv"),
                        [(float(i % 13) * 0.3, float(i % 13) * 0.3)
                         for i in range(120_000)])
        rid_slow = self.finished_run(1.0, 0.0)
        aid_slow = self.application(rid_slow, big, tol=0.5)

        reached, allow = threading.Event(), threading.Event()
        latched = {"done": False}

        def hook(stage, info):
            # Block once, mid-stream, while holding no database transaction.
            if stage == "row" and not latched["done"]:
                latched["done"] = True
                reached.set()
                self.assertTrue(allow.wait(5))

        t = threading.Thread(target=self.run_thread, args=(aid_slow, big, hook))
        t.start()
        try:
            self.assertTrue(reached.wait(5))
            # While the slow scan is parked, another app verifies + releases.
            quick_version = self._quick_online_app()
            self.assertEqual(quick_version, 2)
            allow.set()
            t.join(30)
            self.assertFalse(t.is_alive())
        finally:
            allow.set()
            t.join(5)
        slow = release.get_application(self.conn, aid_slow)
        # baseline moved underneath -> protocol rechecked and still released
        self.assertEqual(slow["status"], "online", slow["message"])
        self.assertEqual(slow["online_version"], 3)
        self.assertEqual(slow["pass_count"], 2)


class TestWebRelease(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="release-web-")
        self.app = create_app({
            "DB_PATH": os.path.join(self.tmp, "db.sqlite3"),
            "UPLOAD_DIR": os.path.join(self.tmp, "uploads"),
            "SECRET_KEY": "test", "TESTING": True,
        })
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def finished_run(self, w=1.0, b=0.0) -> int:
        path = os.path.join(self.tmp, "d.csv")
        with open(path, "w") as fh:
            fh.write("x,y\n0,0\n1,1\n")
        with engine.session(self.app.config["DB_PATH"]) as conn:
            rid = engine.create_run(
                conn, path, "d.csv", path, group_size=2, chunk_limit=2,
                lr=.01, momentum=0.0, init_w=w, init_b=b,
            )
            with engine.transaction(conn):
                conn.execute(
                    "UPDATE runs SET status='finished', w=?, b=? WHERE id=?",
                    (w, b, rid),
                )
        return rid

    def wait_app(self, aid: int, timeout: float = 30.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            body = self.client.get(f"/api/applications/{aid}").get_json()
            a = body["application"]
            if not a["worker_running"] and a["status"] not in (
                    "queued", "verifying", "rechecking"):
                return a
            time.sleep(0.03)
        raise AssertionError("verify worker did not finish")

    def test_workstation_endpoint_lifecycle_and_aliases(self):
        r = self.client.get("/api/workstation/coefficients")
        self.assertEqual(r.status_code, 200)
        self.assertFalse(r.get_json()["active"])

        rid = self.finished_run(1.25, -0.5)
        page = self.client.get("/").get_data(as_text=True)
        self.assertIn("首次可直接选择一个已完成作业上线", page)
        r = self.client.post("/release/first", data={"run_id": str(rid)})
        self.assertEqual(r.status_code, 302)

        # every main page must render with an active version in context
        for path in ("/", "/release", "/versions", "/deploy"):
            page = self.client.get(path)
            self.assertEqual(page.status_code, 200, path)
        self.assertIn("当前工位生效版本", self.client.get("/").get_data(as_text=True))
        self.assertIn("新建上线申请", self.client.get("/release").get_data(as_text=True))

        payload = self.client.get("/api/workstation/coefficients").get_json()
        self.assertTrue(payload["active"])
        self.assertEqual(payload["version"], 1)
        self.assertAlmostEqual(payload["w"], 1.25)
        self.assertAlmostEqual(payload["b"], -0.5)
        self.assertEqual(payload["coefficients"]["w"], 1.25)
        # every documented alias returns the same payload
        for alias in ("/api/active-model", "/api/model/current",
                      "/api/coefficients/current", "/api/station/coefficients",
                      "/api/v1/workstation/coefficients"):
            j = self.client.get(alias).get_json()
            self.assertEqual(j["version"], 1, alias)
            self.assertAlmostEqual(j["b"], -0.5, msg=alias)

    def test_web_regression_is_reported_and_active_kept(self):
        active = self.finished_run(1.0, 0.0)
        self.client.post("/release/first", data={"run_id": str(active)})
        bad = self.finished_run(2.0, 0.0)
        csv_bytes = b"measured,reference\n0,0\n1,1\n2,2\n"
        r = self.client.post("/applications", data={
            "candidate_run_id": str(bad), "tolerance": "0.5",
            "csv": (io.BytesIO(csv_bytes), "accept.csv"),
        }, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 302)
        aid = int(r.headers["Location"].rstrip("/").split("/")[-1])
        a = self.wait_app(aid)
        self.assertEqual(a["status"], "rejected")
        self.assertEqual(a["fr_line"], 3)
        self.assertAlmostEqual(a["fr_cand_err"], 1.0)

        page = self.client.get(f"/applications/{aid}").get_data(as_text=True)
        self.assertIn("第 3 行", page)
        self.assertIn("保留现用模型", page)
        # workstation still serves v1 / (1, 0)
        ws = self.client.get("/api/workstation/coefficients").get_json()
        self.assertEqual(ws["version"], 1)
        self.assertAlmostEqual(ws["w"], 1.0)

    def test_web_passing_application_auto_onlines(self):
        active = self.finished_run(1.0, 0.0)
        self.client.post("/release/first", data={"run_id": str(active)})
        cand = self.finished_run(1.0, 0.0)
        r = self.client.post("/api/applications", data={
            "candidate_run_id": str(cand), "tolerance": "0.5",
            "csv": (io.BytesIO(b"x,y\n0,0\n1,1\n"), "a.csv"),
        }, content_type="multipart/form-data")
        self.assertEqual(r.status_code, 201)
        aid = r.get_json()["application"]["id"]
        a = self.wait_app(aid)
        self.assertEqual(a["status"], "online")
        self.assertEqual(a["online_version"], 2)
        self.assertEqual(
            self.client.get("/api/workstation/coefficients").get_json()["version"], 2
        )

    def test_web_manual_publish_button_flow(self):
        active = self.finished_run(1.0, 0.0)
        self.client.post("/release/first", data={"run_id": str(active)})
        cand = self.finished_run(1.0, 0.0)
        r = self.client.post("/applications", data={
            "candidate_run_id": str(cand), "tolerance": "0.5",
            "auto_publish": "0",
            "csv": (io.BytesIO(b"x,y\n0,0\n1,1\n"), "a.csv"),
        }, content_type="multipart/form-data")
        aid = int(r.headers["Location"].rstrip("/").split("/")[-1])
        a = self.wait_app(aid)
        self.assertEqual(a["status"], "passed")
        page = self.client.get(f"/applications/{aid}").get_data(as_text=True)
        self.assertIn("确认上线", page)
        r = self.client.post(f"/applications/{aid}/publish")
        self.assertEqual(r.status_code, 302)
        self.assertEqual(
            self.client.get("/api/workstation/coefficients").get_json()["version"], 2
        )

    def test_bad_acceptance_csv_flashes_and_no_application(self):
        active = self.finished_run(1.0, 0.0)
        self.client.post("/release/first", data={"run_id": str(active)})
        r = self.client.post("/applications", data={
            "candidate_run_id": str(active), "tolerance": "0.5",
            "csv": (io.BytesIO(b"x,y\n1,2\n3\n"), "bad.csv"),
        }, content_type="multipart/form-data", follow_redirects=True)
        self.assertEqual(r.status_code, 200)
        self.assertIn("2 列", r.get_data(as_text=True))
        listing = self.client.get("/api/applications").get_json()["applications"]
        self.assertEqual(listing, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
