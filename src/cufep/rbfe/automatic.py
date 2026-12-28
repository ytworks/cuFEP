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
        import openmm.app as app
        import openmm.unit as unit
        from scipy.spatial import cKDTree

        from cufep.prep.protein import peptide_residues

        pdb = app.PDBFile(str(self.cfg.system.protein))
        atoms = [atom for residue in peptide_residues(pdb.topology)
                 if residue.chain.id not in self.cfg.system.cofactor_chains
                 for atom in residue.atoms() if atom.element and atom.element.atomic_number > 1]
        positions = np.asarray(pdb.positions.value_in_unit(unit.nanometer))
        return cKDTree(positions[[atom.index for atom in atoms]]), [atom.residue.index for atom in atoms]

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


def _connect(cfg, ligands, edges, site, explicit):
    """Keep every LOMAP edge, adding a minimum spanning forest over its components."""
    import networkx as nx

    from cufep.workflow import has_guest_anchors

    groups = nx.utils.UnionFind(lig.name for lig in ligands)
    for a, b in edges:
        groups.union(a, b)
    if len(list(groups.to_sets())) == 1:
        return []
    candidates, anchors = [], {}
    max_change = 0 if "charge_change" in explicit and cfg.alchemy.charge_change == "reject" else 2
    for a, b in combinations(ligands, 2):
        if groups[a.name] == groups[b.name] or abs(a.formal_charge - b.formal_charge) > max_change:
            continue
        try:
            distance = site.distance(a.name, b.name)
        except _UnsafePose:
            continue
        try:
            mapping.kartograf_mapping(a, b, cfg.mapping.settings())
        except mapping.NoAtomMapping:
            if cfg.alchemy.septop_restraints.selection != "pose":
                for ligand in (a, b):
                    if ligand.name not in anchors:
                        anchors[ligand.name] = has_guest_anchors(ligand)
                if not (anchors[a.name] and anchors[b.name]):
                    continue
            candidates.append((distance, a.name, b.name))
    bridges = []
    # Stable sorting breaks ties by the original ligand order.
    for _, a, b in sorted(candidates, key=lambda item: item[0]):
        if groups[a] != groups[b]:
            bridges.append((a, b))
            groups.union(a, b)
    if len(list(groups.to_sets())) != 1:
        raise WorkflowError("LOMAP did not connect all ligands and no safe SepTop edges connect the components. "
                            "Check that all poses share a coordinate frame and a common protein binding site.")
    return bridges


def resolve_network(cfg, ligands, edges, explicit, gcmc_given, decision):
    """Update the detached configuration, preserving the orientation of every existing edge."""
    from cufep.rbfe.charge import check_edge_charge, check_ion_distance

    site = _BindingSite(cfg, ligands)
    auto_topology = "topology" not in explicit and not cfg.alchemy.septop_edges
    if edges is None:
        n = cfg.network
        edges = mapping.plan_network(ligands, cfg.mapping.settings(), n.distance_cutoff, n.max_path_length,
                                     n.require_cycle_covering, allow_disconnected=True)
        bridges = _connect(cfg, ligands, edges, site, explicit)
        if bridges:
            edges += bridges
            decision("network.edges", str(bridges), "added only the SepTop edges needed to connect LOMAP components")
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
    charge_change = False
    for left, right in edges:
        a, b = by_name[left], by_name[right]
        delta = b.formal_charge - a.formal_charge
        if delta:
            charge_change = True
            if "charge_change" not in explicit:
                cfg.alchemy.charge_change = "water_to_ion"
                decision("alchemy.charge_change", "water_to_ion", f"{left} -> {right} changes charge by {delta:+d} e")
        if mapping.edge_config(cfg, left, right).alchemy.topology == "septop":
            continue
        try:
            core = mapping.kartograf_mapping(a, b, cfg.mapping.settings())
        except mapping.NoAtomMapping:
            if not auto_topology:
                raise
            distance = site.distance(left, right)
            separated.append((left, right))
            decision("alchemy.topology" if len(edges) == 1 else "alchemy.septop_edges", "septop",
                     f"{left} -> {right}: no mapped atoms, shared contact and heavy atoms {distance:.3f} A apart")
        else:
            heavy_a, heavy_b = set(a.heavy_atom_indices()), set(b.heavy_atom_indices())
            if not any(i in heavy_a and j in heavy_b for i, j in core.items()):
                decision("alchemy.topology", "hybrid", f"{left} -> {right}: only hydrogen atoms map")
    if separated:
        if len(edges) == 1:
            cfg.alchemy.topology = "septop"
        else:
            cfg.network.edges = edges  # pin the directed pairs used by the per-edge decisions on replay
            cfg.alchemy.septop_edges = separated
        if cfg.alchemy.septop_restraints.selection == "auto":
            cfg.alchemy.septop_restraints.selection = "interactions"
            decision("alchemy.septop_restraints.selection", "interactions", "automatic SepTop endpoint restraints")
    if (cfg.alchemy.topology == "hybrid" and not cfg.alchemy.septop_edges
            and cfg.alchemy.septop_restraints.selection != "auto"):
        raise WorkflowError("alchemy.septop_restraints requires at least one SepTop edge")
    check_ion_distance(cfg, ligands, edges)
    if (charge_change or separated) and cfg.sampling.gcmc.enabled and not gcmc_given:
        cfg.sampling.gcmc.enabled = False
        reason = "charge-changing edge" if charge_change else "separated topologies"
        decision("sampling.gcmc.enabled", "false", reason)
    for a, b in edges:
        check_edge_charge(cfg, by_name[a], by_name[b])
