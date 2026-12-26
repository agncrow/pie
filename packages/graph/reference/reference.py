#!/usr/bin/env python3
"""What graph's compare.co is held to: networkx's answers for two graphs of
each kind — undirected, directed, acyclic — written to expected/ beside
this script.

    ~/.venvs/finch_ml/bin/python packages/graph/reference/reference.py

Needs: Python with networkx (3.6.1 wrote the files checked in) and scipy,
which its pagerank runs on. A graph's edges are in edges_, dedges_ and
dag_, in the order networkx was given them. The second graph of each kind
gives four of its edges again with another weight, joins two nodes to
themselves (not the acyclic one) and has weights of a few sizes, so paths
tie. nodes_ and dnodes_ hold a row a node: hops, dist and path are from
node 0, -1 and `none` where it is not reached, and a component is named by
its least node. Floats are written as Python prints them, the shortest
text that reads back to the same double.
"""
import csv
import random
from pathlib import Path

import networkx as nx

OUT = Path(__file__).resolve().parent / "expected"


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows([[repr(v) if isinstance(v, float) else v for v in row] for row in rows])


def edges_of(rng, n, m, kind, second):
    """m edges between different nodes, drawn at random; the acyclic kind's
    run forward in an order drawn first"""
    order = list(range(n))
    rng.shuffle(order)
    place = {v: i for i, v in enumerate(order)}
    edges, seen = [], set()
    while len(edges) < m:
        a, b = rng.randrange(n), rng.randrange(n)
        if kind == "acyclic" and place[a] > place[b]:
            a, b = b, a
        key = (a, b) if kind != "undirected" else (min(a, b), max(a, b))
        if a == b or key in seen:
            continue
        seen.add(key)
        edges.append((str(a), str(b), weight(rng, second)))
    if second:
        for a, b, _ in rng.sample(edges, 4):
            if kind == "undirected":
                a, b = b, a
            edges.append((a, b, weight(rng, second)))
        if kind != "acyclic":
            for v in rng.sample(range(n), 2):
                edges.append((str(v), str(v), weight(rng, second)))
    return edges


def weight(rng, second):
    return rng.choice([0.5, 1.0, 1.0, 1.5, 2.0]) if second else round(rng.uniform(0.1, 10.0), 3)


def graph_of(kind, edges, n):
    g = nx.Graph() if kind == "undirected" else nx.DiGraph()
    for a, b, w in edges:
        g.add_edge(a, b, weight=w)
    if kind != "acyclic":
        g.add_nodes_from(str(v) for v in range(n))
    return g


def labels(pieces):
    return {v: min(int(u) for u in piece) for piece in pieces for v in piece}


def from_zero(g):
    hops = nx.single_source_shortest_path_length(g, "0")
    dist, path = nx.single_source_dijkstra(g, "0")
    return {
        v: (hops.get(v, -1), float(dist.get(v, -1.0)), "-".join(path[v]) if v in path else "none")
        for v in g
    }


def walks(g):
    return [
        ("bfs", "-".join(["0"] + [v for _, v in nx.bfs_edges(g, "0")])),
        ("dfs", "-".join(nx.dfs_preorder_nodes(g, "0"))),
    ]


def main():
    OUT.mkdir(exist_ok=True)
    for s in (1, 2):
        rng = random.Random(s)
        edges = edges_of(rng, 40, 90 if s == 1 else 44, "undirected", s == 2)
        g = graph_of("undirected", edges, 40)
        write(f"edges_{s}.csv", ["a", "b", "w"], edges)
        pr, cl = nx.pagerank(g), nx.clustering(g)
        bet, clo = nx.betweenness_centrality(g), nx.closeness_centrality(g)
        comp, found = labels(nx.connected_components(g)), from_zero(g)
        write(
            f"nodes_{s}.csv",
            ["node", "pagerank", "clustering", "betweenness", "closeness", "hops", "dist", "path", "component"],
            [[v, pr[v], float(cl[v]), bet[v], clo[v], *found[v], comp[v]] for v in g],
        )
        tree = list(nx.minimum_spanning_edges(g, algorithm="kruskal", data=True))
        write(
            f"scalars_{s}.csv",
            ["name", "value"],
            walks(g)
            + [
                ("mst", f"{sum(d['weight'] for _, _, d in tree):.3f}"),
                ("mst_edges", len(tree)),
                ("components", nx.number_connected_components(g)),
            ],
        )

        edges = edges_of(rng, 30, 70, "directed", s == 2)
        g = graph_of("directed", edges, 30)
        write(f"dedges_{s}.csv", ["a", "b", "w"], edges)
        pr, cl = nx.pagerank(g), nx.clustering(g)
        bet, clo = nx.betweenness_centrality(g), nx.closeness_centrality(g)
        scc, found = labels(nx.strongly_connected_components(g)), from_zero(g)
        write(
            f"dnodes_{s}.csv",
            ["node", "pagerank", "clustering", "betweenness", "closeness", "indeg", "outdeg", "scc", "hops", "dist", "path"],
            [
                [v, pr[v], float(cl[v]), bet[v], clo[v], g.in_degree(v), g.out_degree(v), scc[v], *found[v]]
                for v in g
            ],
        )
        sccs = nx.number_strongly_connected_components(g)
        write(f"dscalars_{s}.csv", ["name", "value"], walks(g) + [("sccs", sccs)])

        edges = edges_of(rng, 25, 60, "acyclic", s == 2)
        g = graph_of("acyclic", edges, 25)
        write(f"dag_{s}.csv", ["a", "b", "w"], edges)
        write(
            f"dagscalars_{s}.csv",
            ["name", "value"],
            [
                ("topo", "-".join(nx.lexicographical_topological_sort(g))),
                ("longest", nx.dag_longest_path_length(g, weight=None, default_weight=1)),
            ],
        )
        print(f"graphs {s} written with networkx {nx.__version__}")


if __name__ == "__main__":
    main()
