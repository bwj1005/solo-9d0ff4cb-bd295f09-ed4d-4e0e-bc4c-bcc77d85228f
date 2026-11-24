#!/usr/bin/env python3
"""End-to-end checks for the calibration release-bench protocol.

This is the readable companion of ``tests/test_release.py``.  It builds a
temporary SQLite database and demonstrates, with real threads:

1. a point qualified by the active model but out of tolerance for the
   candidate is reported with its first row and both errors, and the active
   model is retained;
2. two applications verifying at the same time: one releases first and swaps
   the active version, so the other automatically re-verifies once against
   the new version and then releases as well (CAS, no lost update);
3. when the version changes *again* during that re-verification, the pending
   application is returned (退回).

Run:  python3 scripts/check_release.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import tracemalloc

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trainer import engine, release  # noqa: E402


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="release-check-")
    conn = engine.connect(os.path.join(tmp, "check.sqlite3"))
    release.init_schema(conn)
    seq = 0

    def finished_run(w: float, b: float) -> int:
        nonlocal seq
        seq += 1
        path = os.path.join(tmp, f"run{seq}.csv")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("x,y\n0,0\n1,1\n")
        rid = engine.create_run(
            conn, path, f"run{seq}.csv", path, group_size=2, chunk_limit=2,
            lr=0.01, momentum=0.0, init_w=w, init_b=b,
        )
        with engine.transaction(conn):
            conn.execute(
                "UPDATE runs SET status='finished', w=?, b=?, "
                "samples_done=2, updates_done=1 WHERE id=?",
                (w, b, rid),
            )
        return rid

    acc = os.path.join(tmp, "acceptance.csv")
    with open(acc, "w", encoding="utf-8") as fh:
        fh.write("measured,reference\n0,0\n1,1\n2,2\n")

    print("=" * 72)
    print("场景 1：一个原本合格的点被候选算成超差")
    print("=" * 72)
    v1_run = finished_run(1.0, 0.0)
    v1 = release.activate_first(conn, v1_run)
    bad_run = finished_run(2.0, 0.0)
    aid = release.create_application(
        conn, candidate_run_id=bad_run, csv_path=acc,
        csv_original="acceptance.csv", csv_stored=acc, tolerance=0.5,
    )
    out = release.run_application(conn, aid, csv_path=acc)
    row = release.get_application(conn, aid)
    print(f"  结论状态      : {out.status}")
    print(f"  第一处行号    : CSV 第 {row['fr_line']} 行"
          f"（第 {row['fr_data_row']} 个数据行）")
    print(f"  现用模型误差  : {row['fr_base_err']:.6g}  (<= {row['tolerance']:g}，合格)")
    print(f"  候选模型误差  : {row['fr_cand_err']:.6g}  (> {row['tolerance']:g}，超差)")
    print(f"  现用版本      : v{release.active_version(conn)['version']}（保持不变）")
    assert out.status == "rejected"
    assert (row["fr_line"], row["fr_data_row"]) == (3, 2)
    assert release.active_version(conn)["version"] == v1 == 1

    # A passing model is needed as the "other application" in scenario 2/3.
    good_rows = [(float(i % 5), float(i % 5)) for i in range(40)]
    big_acc = os.path.join(tmp, "acceptance40.csv")
    with open(big_acc, "w", encoding="utf-8") as fh:
        fh.write("x,y\n")
        for x, y in good_rows:
            fh.write(f"{x},{y}\n")

    def quick_release() -> int:
        rid = finished_run(1.0, 0.0)
        qid = release.create_application(
            conn, candidate_run_id=rid, csv_path=big_acc,
            csv_original="a40.csv", csv_stored=big_acc, tolerance=0.5,
        )
        qout = release.run_application(conn, qid, csv_path=big_acc)
        assert qout.status == "online", qout.message
        return qout.online_version

    def worker(app_id, hooks):
        c = engine.connect(os.path.join(tmp, "check.sqlite3"))
        try:
            return release.run_application(
                c, app_id, csv_path=big_acc, hook=hooks
            )
        finally:
            c.close()

    print()
    print("=" * 72)
    print("场景 2：两个申请同时核验，其中一个先上线引发换版")
    print("=" * 72)
    rid_a = finished_run(1.0, 0.0)
    rid_b = finished_run(1.0, 0.0)
    id_a = release.create_application(
        conn, candidate_run_id=rid_a, csv_path=big_acc,
        csv_original="a40.csv", csv_stored=big_acc, tolerance=0.5,
    )
    id_b = release.create_application(
        conn, candidate_run_id=rid_b, csv_path=big_acc,
        csv_original="a40.csv", csv_stored=big_acc, tolerance=0.5,
    )
    barrier = threading.Barrier(2, timeout=10)

    def hook(stage, info):
        if stage == "before_finalize" and info["pass"] == 1:
            barrier.wait()

    ta = threading.Thread(target=worker, args=(id_a, hook))
    tb = threading.Thread(target=worker, args=(id_b, hook))
    ta.start(); tb.start(); ta.join(20); tb.join(20)
    a = release.get_application(conn, id_a)
    b = release.get_application(conn, id_b)
    print(f"  申请 #{id_a}: {a['status']:<8} 上线 v{a['online_version']}"
          f"  核验次数={a['pass_count']}")
    print(f"  申请 #{id_b}: {b['status']:<8} 上线 v{b['online_version']}"
          f"  核验次数={b['pass_count']}")
    print(f"  当前生效版本: v{release.active_version(conn)['version']}")
    assert a["status"] == b["status"] == "online"
    assert {a["online_version"], b["online_version"]} == {2, 3}
    assert sorted((a["pass_count"], b["pass_count"])) == [1, 2]

    print()
    print("=" * 72)
    print("场景 3：复核期间再次换版 -> 退回申请")
    print("=" * 72)
    rid_c = finished_run(1.0, 0.0)
    id_c = release.create_application(
        conn, candidate_run_id=rid_c, csv_path=big_acc,
        csv_original="a40.csv", csv_stored=big_acc, tolerance=0.5,
    )
    reached1, allow1 = threading.Event(), threading.Event()
    reached2, allow2 = threading.Event(), threading.Event()

    def hook_c(stage, info):
        if stage == "before_finalize" and info["pass"] == 1:
            reached1.set(); assert allow1.wait(10)
        elif stage == "before_finalize" and info["pass"] == 2:
            reached2.set(); assert allow2.wait(10)

    tc = threading.Thread(target=worker, args=(id_c, hook_c))
    tc.start()
    assert reached1.wait(5)
    print(f"  C 首次核验完成前，另一申请上线 -> v{quick_release()}（第一次换版）")
    allow1.set()
    assert reached2.wait(5)
    print(f"  C 已用同一 CSV 开始对照新版本复核；复核收尾前再上线 -> "
          f"v{quick_release()}（第二次换版）")
    allow2.set(); tc.join(10)
    c_row = release.get_application(conn, id_c)
    print(f"  C 最终状态: {c_row['status']}（核验次数={c_row['pass_count']}）")
    print(f"  说明      : {c_row['message']}")
    assert c_row["status"] == "returned"
    assert release.active_version(conn)["version"] == 5

    print()
    print("=" * 72)
    print("附：内存不随行数增长（tracemalloc 峰值）")
    print("=" * 72)

    def peak(n: int) -> int:
        p = os.path.join(tmp, f"mem{n}.csv")
        with open(p, "w") as fh:
            fh.write("x,y\n")
            for i in range(n):
                fh.write(f"{(i % 97) * .1:.4f},{(i % 89) * .11 + .01:.4f}\n")
        tracemalloc.start()
        release.verify_csv(p, 1.0, 0.0, 1.01, 0.02, 0.5)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return peak_bytes

    p2k, p200k = peak(2_000), peak(200_000)
    print(f"  2,000 行峰值   : {p2k/1024:8.1f} KiB")
    print(f"  200,000 行峰值 : {p200k/1024:8.1f} KiB（100 倍行数）")
    assert p200k - p2k < 1_500_000
    print()
    print("全部核验脚本断言通过 ✔")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
