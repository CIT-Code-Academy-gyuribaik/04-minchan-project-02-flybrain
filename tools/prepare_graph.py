"""FlyBrain 웹 시각화용 서브그래프 생성기.

fly-brain 레포(https://github.com/eonsystemspbc/fly-brain)의 연결성 데이터에서
웹에서 가볍게 돌릴 수 있는 부분 그래프를 뽑아 data/graph.json 으로 저장합니다.

사용법:
    python tools/prepare_graph.py --repo <fly-brain 클론 경로>

필요 패키지: pandas, pyarrow, numpy
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

MIN_SYNAPSES = 3        # 이보다 적은 연결(시냅스 수)은 무시
TOP_K_PER_SOURCE = 6    # 뉴런 하나당 따라갈 가장 강한 다음 뉴런 수
MAX_DEPTH = 3           # 자극 지점에서 몇 단계까지 퍼뜨릴지
MAX_NODES = 1500        # 웹에서 다룰 최대 뉴런 수


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="fly-brain 레포 경로")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "graph.json"))
    args = ap.parse_args()

    repo = Path(args.repo)
    groups_raw = pickle.load(open(repo / "data" / "sez_neurons.pickle", "rb"))
    groups = {name: [int(x) for x in ids] for name, ids in groups_raw.items()}

    conn = pd.read_parquet(
        repo / "data" / "2025_Connectivity_783.parquet",
        columns=["Presynaptic_ID", "Postsynaptic_ID", "Connectivity", "Excitatory"],
    )
    conn = conn[conn["Connectivity"] >= MIN_SYNAPSES]
    # 원본 데이터: 한 쌍(pre, post)당 행 하나. 뉴런별 출력 연결을 빠르게 찾기 위해 정렬.
    conn = conn.sort_values(["Presynaptic_ID", "Connectivity"], ascending=[True, False])
    grouped = {k: v for k, v in conn.groupby("Presynaptic_ID", sort=False)}

    seeds = {nid for ids in groups.values() for nid in ids}
    # 모든 그룹 뉴런이 자극 시작점이 되도록 BFS 로 단계별 확장 (노드 수 상한 적용)
    depth = {nid: 0 for nid in seeds}
    edges = {}
    frontier = list(seeds)
    for d in range(1, MAX_DEPTH + 1):
        nxt = []
        for pre in frontier:
            sub = grouped.get(pre)
            if sub is None:
                continue
            for row in sub.head(TOP_K_PER_SOURCE).itertuples(index=False):
                post = int(row.Postsynaptic_ID)
                if len(depth) >= MAX_NODES and post not in depth:
                    continue
                key = (pre, post)
                if key in edges:
                    continue
                edges[key] = (int(row.Connectivity), int(row.Excitatory))
                if post not in depth:
                    depth[post] = d
                    nxt.append(post)
        frontier = nxt
        if not frontier or len(depth) >= MAX_NODES:
            break

    # 양 끝이 모두 노드에 포함된 간선만 사용
    edges = {k: v for k, v in edges.items() if k[0] in depth and k[1] in depth}
    # 간선이 하나도 없는 고립 뉴런은 제외 (레이아웃에서 테두리로 밀려나 보기 흉함)
    connected = {n for k in edges for n in k}
    depth = {n: d for n, d in depth.items() if n in connected}
    node_ids = sorted(depth, key=lambda n: (depth[n], n))
    index = {nid: i for i, nid in enumerate(node_ids)}

    pos = layout(len(node_ids), [(index[a], index[b]) for a, b in edges], depth, node_ids)

    # 뉴런별 연결 통계 (레포에는 세포 유형 주석이 없어서 구조 정보만 요약)
    stats = {i: {"in": 0, "out": 0, "exc_out": 0, "inh_out": 0, "syn_out": 0,
                 "top": []} for i in range(len(node_ids))}
    for (a, b), (c, e) in edges.items():
        ia, ib = index[a], index[b]
        stats[ib]["in"] += 1
        stats[ia]["out"] += 1
        stats[ia]["syn_out"] += c
        if e > 0:
            stats[ia]["exc_out"] += 1
        else:
            stats[ia]["inh_out"] += 1
        stats[ia]["top"].append((c, ib))
    for st in stats.values():
        st["top"] = [t for _, t in sorted(st["top"], reverse=True)[:3]]

    def describe(i, nid, gnames):
        st = stats[i]
        where = "자극 " + str(depth[nid]) + "단계" if depth[nid] == 0 else "자극으로부터 " + str(depth[nid]) + "단계"
        parts = [where]
        if gnames:
            parts.append("그룹 " + ", ".join(gnames))
        parts.append("입력 연결 " + str(st["in"]) + "개")
        parts.append("출력 연결 " + str(st["out"]) + "개 (흥분성 " + str(st["exc_out"])
                     + ", 억제성 " + str(st["inh_out"]) + ", 시냅스 합계 " + str(st["syn_out"]) + ")")
        if st["top"]:
            parts.append("가장 강한 출력 대상 " + ", ".join(str(node_ids[t]) for t in st["top"]))
        return " · ".join(parts)

    groups_names = list(groups.keys())
    membership = {nid: [] for nid in node_ids}
    for gi, (name, ids) in enumerate(groups.items()):
        for nid in ids:
            if nid in membership:
                membership[nid].append(gi)

    out = {
        "source": "eonsystemspbc/fly-brain: sez_neurons.pickle, 2025_Connectivity_783.parquet",
        "params": {"minSynapses": MIN_SYNAPSES, "topKPerSource": TOP_K_PER_SOURCE,
                   "maxDepth": MAX_DEPTH, "maxNodes": MAX_NODES},
        "groups": [{"name": n, "size": len(ids)} for n, ids in groups.items()],
        "nodes": [
            {"id": str(nid), "depth": depth[nid], "x": round(float(pos[i, 0]), 4),
             "y": round(float(pos[i, 1]), 4), "groups": membership[nid],
             "in": stats[i]["in"], "out": stats[i]["out"],
             "desc": describe(i, nid, [groups_names[g] for g in membership[nid]])}
            for i, nid in enumerate(node_ids)
        ],
        "edges": [
            {"s": index[a], "t": index[b], "syn": c, "sign": e}
            for (a, b), (c, e) in edges.items()
        ],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(payload)
    # file:// 로 index.html 을 열어도 로드되도록 JS 버전도 함께 저장
    with open(Path(args.out).with_suffix(".js"), "w", encoding="utf-8") as f:
        f.write("window.FLYBRAIN_GRAPH = " + payload + ";\n")
    # 뉴런별 설명을 표로도 볼 수 있도록 CSV 저장
    import csv
    with open(Path(args.out).with_name("neurons.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["neuron_id", "depth", "groups", "in_degree", "out_degree", "description"])
        for n in out["nodes"]:
            w.writerow([n["id"], n["depth"], ";".join(groups_names[g] for g in n["groups"]),
                        n["in"], n["out"], n["desc"]])
    print(f"nodes={len(node_ids)} edges={len(out['edges'])} groups={len(groups)} -> {args.out}")


def layout(n, edge_idx, depth, node_ids, iters=300, seed=7):
    """간단한 Fruchterman-Reingold 배치 (중심 인력 포함)."""
    rng = np.random.default_rng(seed)
    radius = np.array([depth[nid] for nid in node_ids], dtype=float)
    theta = rng.uniform(0, 2 * np.pi, n)
    r = (radius + 0.5) * 0.25 + rng.uniform(0, 0.05, n)
    p = np.stack([np.cos(theta) * r, np.sin(theta) * r], axis=1)
    k = 1.0 / np.sqrt(max(n, 1))
    e = np.array(edge_idx, dtype=int).reshape(-1, 2)
    t = 0.1
    for _ in range(iters):
        diff = p[:, None, :] - p[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1)) + 1e-6
        rep = (k * k / dist ** 2)[..., None] * diff
        disp = rep.sum(1)
        if len(e):
            d = p[e[:, 0]] - p[e[:, 1]]
            dl = np.sqrt((d ** 2).sum(-1)) + 1e-6
            f = (dl ** 2 / k)[:, None] * d / dl[:, None]
            np.add.at(disp, e[:, 0], -f)
            np.add.at(disp, e[:, 1], f)
        # 깊이가 깊을수록 바깥쪽으로 당김 (뇌 영역 모양 흉내)
        # 중심으로 약하게 당김 (멀리 떨어진 고립 노드가 테두리를 따라 흩어지는 것 방지)
        disp += -0.02 * p
        length = np.sqrt((disp ** 2).sum(1)) + 1e-9
        p += disp / length[:, None] * np.minimum(length, t)[:, None]
        t *= 0.985
    p -= p.mean(0)
    p /= np.abs(p).max() + 1e-9
    return p


if __name__ == "__main__":
    main()
