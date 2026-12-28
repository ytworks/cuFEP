"""Resolve an ordinary RBFE network before selecting workers or writing any output."""
from __future__ import annotations

from functools import cached_property
from itertools import combinations

import numpy as np

from cufep.rbfe import mapping
from cufep.workflow import WorkflowError


class _UnsafePose(WorkflowError):
    """A candidate unmapped pair does not establish a common binding site."""


class _BindingSite:
    """Check the input coordinate frame without fitting poses or invoking MD."""

    def __init__(self, cfg, ligands):
        self.cfg = cfg
        self.ligands = ligands
        self.contacts = {}

    @cached_property
    def heavy(self):
        return {lig.name: lig.positions_nm()[lig.heavy_atom_indices()] for lig in self.ligands}

    @cached_property
    def protein(self):
        from scipy.spatial import cKDTree

        from cufep.prep.protein import input_peptide_atoms

        positions, residues = input_peptide_atoms(self.cfg)
        if not residues:
            raise WorkflowError(f"{self.cfg.system.protein}: no protein heavy atoms for a binding site check")
        return cKDTree(positions), residues

    def pocket(self, name):
        if name not in self.contacts:
            tree, residues = self.protein
            near = tree.query_ball_point(self.heavy[name], self.cfg.sampling.rest2.pocket_cutoff_nm)
            self.contacts[name] = {residues[i] for neighbors in near for i in neighbors}
        return self.contacts[name]

    def distance(self, a, b):
        from scipy.spatial.distance import cdist

        distance = 10 * cdist(self.heavy[a], self.heavy[b]).min(initial=np.inf)
        if not np.isfinite(distance) or distance > self.cfg.mapping.atom_max_distance_A:
            raise _UnsafePose(f"{a} -> {b}: no overlapping heavy atoms, check that the poses are in the "
                              "same coordinate frame")
        if not self.pocket(a).intersection(self.pocket(b)):
            raise _UnsafePose(f"{a} -> {b}: no common protein residue near both poses, check the binding site")
        return distance


def _heavy_core(a, b, core):
    heavy_a, heavy_b = set(a.heavy_atom_indices()), set(b.heavy_atom_indices())
    return any(i in heavy_a and j in heavy_b for i, j in core.items())


def _connect(cfg, ligands, edges, site, explicit, gcmc_given, auto_topology):
    """Join components with mapped heavy cores first, then eligible SepTop pairs."""
    import networkx as nx

    from cufep.rbfe.charge import check_edge_charge
    from cufep.workflow import has_guest_anchors

    groups = nx.utils.UnionFind(lig.name for lig in ligands)
    for a, b in edges:
        groups.union(a, b)
    if len(list(groups.to_sets())) == 1:
        return []
    if len(ligands) == 2:
        # Report a required hybrid's mapping failure before looking for a
        # shared pocket. No pose check can repair an explicit protocol.
        if not auto_topology:
            mapping.kartograf_mapping(*ligands, cfg.mapping.settings())
        pair = (ligands[0].name, ligands[1].name)
        site.distance(*pair)
        return [pair]
    # Test the same charge protocol each potential bridge would use if selected.
    charged = cfg.model_copy(deep=True)
    if "charge_change" not in explicit:
        charged.alchemy.charge_change = "water_to_ion"
    if not gcmc_given:
        charged.sampling.gcmc.enabled = False
    allow_sep = auto_topology and not (charged.sampling.gcmc.enabled or cfg.sampling.water_swap.enabled
                                       or cfg.sampling.gamd.enabled)
    candidates, anchors = [], {}
    for a, b in combinations(ligands, 2):
        if groups[a.name] == groups[b.name]:
            continue
        if a.formal_charge != b.formal_charge:
            if cfg.sampling.water_swap.enabled:
                continue
            try:
                check_edge_charge(charged, a, b)
            except WorkflowError:
                continue  # ineligible bridge, try other pairs
        try:
            distance = site.distance(a.name, b.name)
        except _UnsafePose:
            continue
        try:
            core = mapping.kartograf_mapping(a, b, cfg.mapping.settings())
        except mapping.NoAtomMapping:
            core = {}
        if _heavy_core(a, b, core):
            if any(cfg.alchemy.septop_multiplicity.get(lig.name, 1) != 1 for lig in (a, b)):
                continue
            score = mapping.lomap_score(a, b, core)
            if np.isfinite(score):
                candidates.append((False, -score, distance, a.name, b.name))
            continue
        if not allow_sep:
            continue
        if cfg.alchemy.septop_restraints.selection in ("interactions", "auto"):
            for ligand in (a, b):
                if ligand.name not in anchors:
                    anchors[ligand.name] = has_guest_anchors(ligand)
            if not (anchors[a.name] and anchors[b.name]):
                continue
        candidates.append((True, 0, distance, a.name, b.name))
    bridges = []
    # Stable sorting breaks ties by the original ligand order.
    for _, _, _, a, b in sorted(candidates, key=lambda item: item[:3]):
        if groups[a] != groups[b]:
            bridges.append((a, b))
            groups.union(a, b)
    if len(list(groups.to_sets())) != 1:
        raise WorkflowError("Mapped bridges do not connect all ligands and no safe SepTop edges can complete "
                            "the network. Check pose alignment, the common binding site and charge settings.")
    return bridges


def _planned_edges(cfg, ligands, decision):
    """Explicit SepTop pairs are mandatory, including their orientation."""
    required = {frozenset(pair): pair for pair in cfg.alchemy.septop_edges}
    unknown = {n for pair in required for n in pair} - {lig.name for lig in ligands}
    if unknown:
        raise WorkflowError(f"alchemy.septop_edges names unknown ligands: {', '.join(sorted(unknown))}")
    if len(ligands) == 2 and required:
        return list(required.values())
    n = cfg.network
    planned = mapping.plan_network(ligands, cfg.mapping.settings(), n.distance_cutoff, n.max_path_length,
                                   n.require_cycle_covering, allow_disconnected=True)
    if not required:
        return planned
    by_name = {lig.name: lig for lig in ligands}
    edges = []
    for a, b in planned:
        specified = required.pop(frozenset((a, b)), None)
        if specified:
            edges.append(specified)
            continue
        # LOMAP can suggest unmappable pairs to close a cycle. With an explicit
        # SepTop list the rest must be viable hybrids. Recheck connectivity below.
        if any(cfg.alchemy.septop_multiplicity.get(name, 1) != 1 for name in (a, b)):
            decision("network.edges", f"omitted {a} -> {b}", "a hybrid requires multiplicity one")
            continue
        try:
            mapping.kartograf_mapping(by_name[a], by_name[b], cfg.mapping.settings())
        except mapping.NoAtomMapping:
            decision("network.edges", f"omitted {a} -> {b}", "unmapped LOMAP pair outside alchemy.septop_edges")
            continue
        edges.append((a, b))
    return edges + list(required.values())


def resolve_network(cfg, ligands, edges, explicit, gcmc_given, decision):
    """Update the detached configuration, preserving the orientation of every existing edge."""
    from cufep.rbfe.charge import check_edge_charge, check_ion_distance

    site = _BindingSite(cfg, ligands)
    auto_topology = "topology" not in explicit and not cfg.alchemy.septop_edges
    bridges = []
    if edges is None:
        edges = _planned_edges(cfg, ligands, decision)
        bridges = _connect(cfg, ligands, edges, site, explicit, gcmc_given, auto_topology)
        if bridges:
            edges += bridges
            decision("network.edges", str(bridges), "connected LOMAP components, preferring mapped heavy atoms")
        if bridges or cfg.alchemy.septop_edges:
            cfg.network.edges = edges  # do not rerun LOMAP and lose bridges or the requested directions
    if not set(cfg.alchemy.septop_edges) <= set(edges):
        raise WorkflowError("alchemy.septop_edges must match the direction and selection of the planned network")
    if cfg.alchemy.septop_edges:
        hybrid = set(edges) - set(cfg.alchemy.septop_edges)
        conflicts = {name for edge in hybrid for name in edge if cfg.alchemy.septop_multiplicity.get(name, 1) != 1}
        if conflicts:
            raise WorkflowError("alchemy.septop_multiplicity must be 1 for ligands on hybrid edges: "
                                + ", ".join(sorted(conflicts)))
    by_name = {lig.name: lig for lig in ligands}
    separated = []
    changes = []
    for left, right in edges:
        a, b = by_name[left], by_name[right]
        delta = b.formal_charge - a.formal_charge
        if delta:
            changes.append(f"{left} -> {right} changes charge by {delta:+d} e")
        if mapping.edge_config(cfg, left, right).alchemy.topology == "septop":
            continue
        try:
            core = mapping.kartograf_mapping(a, b, cfg.mapping.settings())
        except mapping.NoAtomMapping:
            if not auto_topology:
                raise
            reason = "no mapped atoms"
        else:
            if _heavy_core(a, b, core):
                continue
            reason = "only hydrogen atoms map"
            if not auto_topology or (cfg.mapping.hydrogen_only == "hybrid" and (left, right) not in bridges):
                decision("alchemy.topology", "hybrid", f"{left} -> {right}: {reason}")
                continue
        distance = site.distance(left, right)
        separated.append((left, right))
        decision("alchemy.topology" if len(edges) == 1 else "alchemy.septop_edges", "septop",
                 f"{left} -> {right}: {reason}, shared contact and heavy atoms {distance:.3f} A apart")
    if changes and "charge_change" not in explicit:
        cfg.alchemy.charge_change = "water_to_ion"
        decision("alchemy.charge_change", "water_to_ion", "; ".join(changes))
    if separated:
        cfg.network.edges = edges  # pin the directed pairs used by the per-edge decisions on replay
        if len(edges) == 1:
            cfg.alchemy.topology = "septop"
        else:
            cfg.alchemy.septop_edges = separated
        if cfg.alchemy.septop_restraints.selection == "auto":
            cfg.alchemy.septop_restraints.selection = "interactions"
            decision("alchemy.septop_restraints.selection", "interactions", "automatic SepTop endpoint restraints")
    if (cfg.alchemy.topology == "hybrid" and not cfg.alchemy.septop_edges
            and cfg.alchemy.septop_restraints.selection != "auto"):
        raise WorkflowError("alchemy.septop_restraints requires at least one SepTop edge")
    check_ion_distance(cfg, ligands, edges)
    if (changes or separated) and cfg.sampling.gcmc.enabled and not gcmc_given:
        cfg.sampling.gcmc.enabled = False
        reason = "charge-changing edge" if changes else "separated topologies"
        decision("sampling.gcmc.enabled", "false", reason)
    for a, b in edges:
        check_edge_charge(cfg, by_name[a], by_name[b])
