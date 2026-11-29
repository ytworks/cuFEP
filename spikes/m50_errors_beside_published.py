"""Where the error of a recorded relative benchmark lies, from its report files alone (nothing is run): the edges
by their difference from experiment beside the differences of the published predictions the report holds for the
same edges, how the errors of cuFEP go with those of each published set of predictions, the cycle closures of the
network, and the ligands by the difference of their network dG. Numbers, without a verdict.

An error that an independent program shares on the same edge is not one of cuFEP's sampling or topology alone; one
that cuFEP has alone is. The published predictions are those of the report (`rbfe_report_edges.csv`,
`rbfe_report_ligands.csv`; their sources are in the report).

    scripts/in_docker.sh python spikes/m50_errors_beside_published.py benchmarks/results/tyk2_rbfe [DIR ...]
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

#: the columns of the report with the ddG of a published set of predictions, and how the table names each
PUBLISHED = (("fepplus_bennett_ddg", "published map"), ("openfe_ddg", "OpenFE"))


def number(row: dict, key: str) -> float | None:
    return float(row[key]) if row.get(key) not in (None, "") else None


def main(*directories: str) -> None:
    import networkx as nx

    for directory in (Path(d) for d in directories):
        with open(directory / "rbfe_report_edges.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        table = []
        for row in rows:
            exp, mine = number(row, "exp_ddg"), number(row, "cufep_ddg")
            others = [None if number(row, key) is None else number(row, key) - exp for key, _name in PUBLISHED]
            table.append((abs(mine - exp), row["edge"], exp, mine, mine - exp, *others))
        table.sort(reverse=True)
        squares = sum(t[4] ** 2 for t in table)
        print(f"== {directory}: {len(table)} edges, root mean square difference from experiment "
              f"{math.sqrt(squares / len(table)):.2f} kcal/mol")
        print("| edge | experiment | cuFEP | cuFEP - experiment | " + " | ".join(f"{name} - experiment"
                                                                                  for _key, name in PUBLISHED)
              + " | share of the squared error |")
        print("|---|---|---|---|" + "---|" * (len(PUBLISHED) + 1))
        for _size, edge, exp, mine, difference, *others in table:
            cells = " | ".join("-" if o is None else f"{o:+.2f}" for o in others)
            print(f"| {edge} | {exp:+.2f} | {mine:+.2f} | {difference:+.2f} | {cells} | "
                  f"{100 * difference ** 2 / squares:.0f} % |")
        for column, (_key, name) in enumerate(PUBLISHED):
            pairs = [(t[4], t[5 + column]) for t in table if t[5 + column] is not None]
            if len(pairs) < 3:
                continue
            mean_a, mean_b = (sum(p[k] for p in pairs) / len(pairs) for k in (0, 1))
            covariance = sum((a - mean_a) * (b - mean_b) for a, b in pairs)
            spread = math.sqrt(sum((a - mean_a) ** 2 for a, _b in pairs) * sum((b - mean_b) ** 2 for _a, b in pairs))
            rmse = [math.sqrt(sum(p[k] ** 2 for p in pairs) / len(pairs)) for k in (0, 1)]
            print(f"the {len(pairs)} edges with {name}: root mean square difference cuFEP {rmse[0]:.2f}, {name} "
                  f"{rmse[1]:.2f}; Pearson correlation of the two differences {covariance / spread:.2f}; mean of "
                  f"cuFEP's difference minus {name}'s {mean_a - mean_b:+.2f}, root mean square "
                  f"{math.sqrt(sum((a - b) ** 2 for a, b in pairs) / len(pairs)):.2f}")
        graph, value = nx.Graph(), {}
        for row in rows:
            graph.add_edge(row["ligand_a"], row["ligand_b"])
            value[row["ligand_a"], row["ligand_b"]] = (number(row, "cufep_ddg"), number(row, "cufep_error"))
        closures = []
        for members in nx.minimum_cycle_basis(graph):
            total, variance, names = 0.0, 0.0, []
            for a, b in nx.find_cycle(graph.subgraph(members)):
                ddg, error = value[a, b] if (a, b) in value else value[b, a]
                total += ddg if (a, b) in value else -ddg
                variance += error ** 2
                names.append(a)
            closures.append((abs(total), total, math.sqrt(variance), names))
        print(f"cycle closures of cuFEP ({len(closures)} cycles of the minimum cycle basis): "
              + "; ".join(f"{total:+.2f} ± {error:.2f} ({'-'.join(names)})"
                          for _size, total, error, names in sorted(closures, reverse=True)))
        with open(directory / "rbfe_report_ligands.csv", newline="") as f:
            ligands = sorted(csv.DictReader(f), key=lambda r: -abs(float(r["cufep_minus_exp"])))
        print("| ligand | cuFEP - experiment (network dG) | published map - experiment | OpenFE - experiment |")
        print("|---|---|---|---|")
        for row in ligands:
            cells = ["-" if row.get(k) in (None, "") else f"{float(row[k]):+.2f}"
                     for k in ("fepplus_minus_exp", "openfe_minus_exp")]
            print(f"| {row['ligand']} | {float(row['cufep_minus_exp']):+.2f} | {cells[0]} | {cells[1]} |")


if __name__ == "__main__":
    main(*sys.argv[1:])
