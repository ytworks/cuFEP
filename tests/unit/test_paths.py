"""The path of a leg: the reference table, the states at (stage, lambda), the schedule of a path."""
import numpy as np
import pytest
from conftest import PATH_CHECK_CASES, path_check_case, potential, record_equilibration, reference_context

from cufep.alchemy.path_check import UNITS, beyond_tolerance, path_state_record
from cufep.alchemy.paths import BOUND_ROWS, FREE_ROWS, LegPath, bound_table, free_table
from cufep.alchemy.schedule import Schedule, schedule_from_table, schedule_from_windows
from cufep.sampling.states import AlchemicalState, stage_state, validate_states

STAGED = LegPath("complex", "staged")
#: the windows of a leg given as the rows of the reference table of its path
TABLE = {"lambda_schedule": {"mode": "reference_table"}}


def _vector(state) -> np.ndarray:
    c = state.coefficients()
    return np.array([c["lambda_electrostatics"], c["lambda_sterics"], c["lambda_restraint_dihedrals"],
                     c["lambda_restraint_angles"], c["lambda_restraints"], c["lambda_torsions"]])


# ----------------------------------------------------------------------------- the table
def test_the_reference_table_is_table_s1():
    bound, free = bound_table(), free_table()
    assert bound.shape == (64, 4) == (BOUND_ROWS, 4) and free.shape == (48, 3) == (FREE_ROWS, 3)
    # the two rows issue #34 quotes (windows 31 and 32, counted from 0): Coul, vdW, angle/bond, dihedral
    assert list(bound[31]) == [1.0, 0.2923, 0.0, 1.0] and list(bound[32]) == [1.0, 0.3164, 0.0100, 1.0]
    assert list(bound[0]) == [0.0, 0.0, 0.0, 0.0] and list(bound[-1]) == [1.0, 1.0, 1.0, 1.0]
    assert list(bound[20]) == [1.0, 0.0, 0.0, 0.1848] and list(bound[21]) == [1.0, 0.0436, 0.0, 0.2154]
    assert list(free[23]) == [1.0, 0.0, 23 / 47] and list(free[24])[:2] == [1.0, 0.0687]
    assert list(free[0]) == [0.0, 0.0, 0.0] and list(free[-1]) == [1.0, 1.0, 1.0]
    for table in (bound, free):
        # nothing goes back, and the charges are gone before the Lennard-Jones interactions are scaled
        assert np.all(np.diff(table, axis=0) >= 0.0)
        assert np.all(table[table[:, 1] > 0.0, 0] == 1.0)
        # every row differs from the one before in the charges or the Lennard-Jones interactions
        assert np.all(np.diff(table[:, 0] + table[:, 1]) > 0.0)
    # the dihedrals are on before the distance and the angles start
    assert np.all(bound[bound[:, 2] > 0.0, 3] == 1.0)


def test_the_windows_of_a_staged_leg_are_the_rows_of_the_table():
    schedule = schedule_from_table(STAGED)
    table = bound_table()
    assert schedule.stages == ["discharge", "vanish"] and len(schedule.states) == 64
    assert schedule.stage_of_state == [0] * 21 + [1] * 43
    for row, state in zip(table, schedule.states, strict=True):
        # the columns Coul and vdW are what is removed; a state has what is left
        # the angles come on with the dihedrals (issue #37), the distance with the column angle/bond
        assert _vector(state) == pytest.approx([1.0 - row[0], 1.0 - row[1], row[3], row[3], row[2], 1.0], abs=1e-12)
    # the rows of the issue in the coefficients of cuFEP: (q, v, dihedrals, angles, distance)
    assert _vector(schedule.states[31])[:5] == pytest.approx([0.0, 0.7077, 1.0, 1.0, 0.0])
    assert _vector(schedule.states[32])[:5] == pytest.approx([0.0, 0.6836, 1.0, 1.0, 0.0100])
    # issue #37: no state has the dihedrals of the restraint without its angles. Reference-table rows only: the windows
    # of an adaptive run are not these rows, and the states of its faults are read with the state IDs and the
    # coefficients its schedule records (spikes/m73_fault_events.py)
    assert all(s.restraint_angles == s.restraint_dihedrals for s in schedule.states)
    assert [schedule.states[k].restraint_angles for k in (13, 18, 21, 24)] == pytest.approx(
        [0.0631, 0.1359, 0.2154, 0.3415])
    # the ends are the ends of the complex leg as it always was
    assert schedule.states[0] == AlchemicalState(0.0, 1.0, 1.0) == stage_state("restrain", 0.0)
    assert schedule.states[-1] == AlchemicalState(1.0, 0.0, 0.0) == stage_state("vanish", 1.0)
    validate_states(schedule.states)
    assert schedule.path == {"leg": "complex", "restraint_schedule": "staged", "torsion_softening": "off",
                             "version": 2}
    # every row has its ID and its progress t_i = i / (N - 1), and the file of the schedule holds both
    assert schedule.state_ids == list(range(64))
    assert schedule.t == pytest.approx([i / 63 for i in range(64)], abs=1e-12)
    written = schedule.to_dict()
    assert written["state_ids"] == schedule.state_ids and written["t"] == schedule.t
    assert schedule.stage_state_ids() == {"discharge": [0, 20], "vanish": [20, 63]}
    # one function gives a row per state with everything of it: ID, parent, t and every coefficient
    row = schedule.state_table()[32]
    assert row == {"state_id": 32, "parent_state_id": None, "t": pytest.approx(32 / 63),
                   "lambda_electrostatics": 0.0, "lambda_sterics": pytest.approx(0.6836),
                   "lambda_restraint_angles": 1.0, "lambda_restraint_dihedrals": 1.0,
                   "lambda_restraints": pytest.approx(0.0100), "lambda_torsions": 1.0, "rest2_scale": 1.0}


def test_the_windows_of_the_solvent_leg_are_the_rows_of_the_free_table():
    schedule = schedule_from_table(LegPath("solvent", "staged", "rotatable"))
    table = free_table()
    assert schedule.stages == ["discharge", "vanish"] and len(schedule.states) == 48
    for row, state in zip(table, schedule.states, strict=True):
        assert _vector(state) == pytest.approx([1.0 - row[0], 1.0 - row[1], 1.0, 1.0, 1.0, 1.0 - row[2]], abs=1e-12)
    # without softened torsions the solvent leg is on the path of the first versions, whatever the restraint does
    plain = schedule_from_table(LegPath("solvent", "staged"))
    assert plain.path is None and "path" not in plain.to_dict()
    assert all(s == stage_state("discharge" if k == 0 else "vanish", lam)
               for s, k, lam in zip(plain.states, plain.stage_of_state, plain.stage_lambda, strict=True))


@pytest.mark.parametrize("path, rows", [(LegPath("complex", "staged", "rotatable"), 64),
                                        (LegPath("complex", "synchronous", "rotatable"), 64),
                                        (LegPath("solvent", "sequential", "rotatable"), 48),
                                        (LegPath("complex", "sequential", "rotatable"), 69)])
def test_softened_torsions_go_linearly_with_the_rows_of_the_table(path, rows):
    schedule = schedule_from_table(path)
    assert len(schedule.states) == rows == path.rows
    left = [s.lambda_torsions for s in schedule.states]
    assert left == pytest.approx([1.0 - i / (rows - 1) for i in range(rows)], abs=1e-12)
    # the progress of the rows, which the schedule holds: a = 1 - t
    assert schedule.t == pytest.approx([i / (rows - 1) for i in range(rows)], abs=1e-12)
    assert schedule.state_ids == list(range(rows))
    if path.restraint_schedule == "synchronous":
        # the whole restraint comes on with the progress of the leg
        assert [s.lambda_restraints for s in schedule.states] == pytest.approx([1.0 - a for a in left], abs=1e-12)
        assert all(s.lambda_restraint_dihedrals is None and s.lambda_restraint_angles is None
                   for s in schedule.states)
    if path.restraint_schedule == "sequential" and path.leg == "complex":
        # the restraint first, in six rows, then the charges and the Lennard-Jones interactions of the table
        assert schedule.stages == ["restrain", "discharge", "vanish"]
        assert [s.lambda_restraints for s in schedule.states[:6]] == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        table = bound_table()
        for row, state in zip(table, schedule.states[5:], strict=True):
            assert _vector(state)[:5] == pytest.approx([1.0 - row[0], 1.0 - row[1], 1.0, 1.0, 1.0], abs=1e-12)


def test_a_window_between_two_rows_is_linear_in_the_progress_and_moves_no_other_window():
    path = LegPath("complex", "staged", "rotatable")
    rows = schedule_from_table(path)
    windows = path.reference_windows()
    for stage, first in (("discharge", 0), ("vanish", 20)):
        knots = windows[stage]
        for j in (0, 5, 11, 12, len(knots) - 2):
            lam = 0.5 * (knots[j] + knots[j + 1])
            middle = path.state(stage, lam)
            mean = 0.5 * (_vector(rows.states[first + j]) + _vector(rows.states[first + j + 1]))
            assert _vector(middle) == pytest.approx(mean, abs=1e-12)
            assert path.progress(stage, lam) == pytest.approx((first + j + 0.5) / 63)
    # a schedule with one more window in the vanish stage: every other state is the one of the table
    more = {name: list(values) for name, values in windows.items()}
    more["vanish"].insert(13, 0.5 * (windows["vanish"][12] + windows["vanish"][13]))
    longer = schedule_from_windows(list(path.stages), more, more, path=path)
    assert len(longer.states) == 65
    assert longer.states[:33] == rows.states[:33] and longer.states[34:] == rows.states[33:]
    # the same window put into the schedule of the rows (issue #34, 1.4): it gets an ID no row has, and every row
    # keeps its ID, its coefficients (so its forces) and its t; the t of the new window lies between its neighbours
    lam = more["vanish"][13]
    put_in = rows.with_window("vanish", lam)
    assert put_in.states == longer.states and put_in.states[33] == path.state("vanish", lam)
    assert put_in.state_ids == [*range(33), 64, *range(33, 64)] and rows.state_ids == list(range(64))
    of_id = dict(zip(put_in.state_ids, zip(put_in.states, put_in.t, strict=True), strict=True))
    assert all(of_id[i] == (state, t) for i, state, t in zip(rows.state_ids, rows.states, rows.t, strict=True))
    assert of_id[64][1] == pytest.approx(32.5 / 63) and rows.t[32] < of_id[64][1] < rows.t[33]
    assert put_in.stage_state_ids() == rows.stage_state_ids() == {"discharge": [0, 20], "vanish": [20, 63]}
    # one more: the next number, wherever the window lies
    two = put_in.with_window("discharge", 0.025)
    assert two.state_ids == [0, 65, *range(1, 33), 64, *range(33, 64)]
    assert two.states[1] == path.state("discharge", 0.025) and two.states[2:] == put_in.states[1:]
    # (a schedule made at once has the IDs of its positions: it is another schedule than the one of the rows)
    assert longer.state_ids == list(range(65))
    for stage, at in (("vanish", lam), ("vanish", 1.0), ("discharge", 0.0), ("restrain", 0.5)):
        with pytest.raises(ValueError, match="a window is added inside a stage|not a stage of this schedule"):
            put_in.with_window(stage, at)


@pytest.mark.parametrize("leg, stages", [("complex", ["restrain", "discharge", "vanish"]),
                                         ("solvent", ["discharge", "vanish"])])
def test_the_path_of_the_first_versions_gives_the_states_of_before(leg, stages):
    path = LegPath(leg)
    assert path.is_first_path and list(path.stages) == stages
    for stage in stages:
        for lam in (0.0, 0.13, 0.5, 1.0):
            for scale in (1.0, 1.5):
                assert path.state(stage, lam, scale) == stage_state(stage, lam, stages, scale)
    windows = {"restrain": 4, "discharge": 5, "vanish": [0.0, 0.3, 0.7, 1.0]}
    recommended = {"restrain": 6, "discharge": 11, "vanish": 15}
    with_path = schedule_from_windows(stages, windows, recommended, 1.5, path=path)
    assert with_path.to_dict() == schedule_from_windows(stages, windows, recommended, 1.5).to_dict()
    assert with_path.path is None and "path" not in with_path.to_dict()


def test_rest2_on_a_staged_leg_is_off_at_both_ends_and_highest_where_the_stages_meet():
    schedule = schedule_from_table(STAGED, rest2_scale=1.5)
    scales = [s.rest2_scale for s in schedule.states]
    assert scales[0] == 1.0 == scales[-1] and max(scales) == pytest.approx(1.5) == scales[20]
    validate_states(schedule.states)
    # the other coefficients are those without REST2
    plain = schedule_from_table(STAGED)
    assert [_vector(s) for s in schedule.states] == [pytest.approx(_vector(s)) for s in plain.states]


def test_a_schedule_is_of_one_path(tmp_path):
    softened = LegPath("complex", "staged", "rotatable")
    schedule = schedule_from_table(softened, rest2_scale=1.5)
    schedule.save(tmp_path / "schedule.yaml", leg="complex")
    again = Schedule.load(tmp_path / "schedule.yaml")
    assert again.states == schedule.states and again.path == softened.to_dict() and again.leg == "complex"
    assert LegPath.from_dict(again.path) == softened
    again.check_leg("complex", list(softened.stages), softened)
    # run with another path, the states between the ends would be those of the wrong Hamiltonian
    for other in (None, LegPath("complex"), STAGED, LegPath("complex", "synchronous", "rotatable")):
        with pytest.raises(ValueError, match="another path"):
            again.check_leg("complex", ["discharge", "vanish"] if other is None else list(other.stages), other)
    # a schedule of the first versions names no path and is refused for a leg on another one
    first = schedule_from_windows(["restrain", "discharge", "vanish"], {"restrain": 3, "discharge": 3, "vanish": 3},
                                  {"restrain": 6, "discharge": 11, "vanish": 15})
    first.check_leg("complex", ["restrain", "discharge", "vanish"])
    first.check_leg("complex", ["restrain", "discharge", "vanish"], LegPath("complex"))
    with pytest.raises(ValueError, match="another path"):
        first.check_leg("complex", list(STAGED.stages), STAGED)
    # the ends are compared in every coefficient: torsions left softened at the physical end are not an end
    bad = schedule_from_table(softened)
    bad.states[0] = AlchemicalState(0.0, 1.0, 1.0, lambda_torsions=0.9)
    with pytest.raises(ValueError, match="first state"):
        bad.check_leg("complex", list(softened.stages), softened)
    with pytest.raises(ValueError, match="version"):
        LegPath.from_dict({**softened.to_dict(), "version": 0})


def test_names_that_are_no_path_are_refused():
    with pytest.raises(ValueError, match="restraint_schedule"):
        LegPath("complex", "parallel")
    with pytest.raises(ValueError, match="torsion_softening"):
        LegPath("complex", "staged", "all")
    with pytest.raises(ValueError, match="complex or of the solvent"):
        LegPath("apo")
    with pytest.raises(ValueError, match="not a stage of this path"):
        STAGED.state("restrain", 0.5)
    with pytest.raises(ValueError, match="not those of the path"):
        schedule_from_windows(["restrain", "discharge", "vanish"], {"restrain": 3, "discharge": 3, "vanish": 3},
                              {"restrain": 6, "discharge": 11, "vanish": 15}, path=STAGED)


# ----------------------------------------------------------------------------- from the configuration to a leg
def _config(**sections):
    """A configuration on the first path of cuFEP (``sequential`` and no softening), which this module compares the
    other paths with; ``alchemy`` given here is merged onto it (the defaults are `staged` and `rotatable` since
    2026-12-17, the paths both benchmark sets were run with)."""
    from cufep.config.schema import Config

    alchemy = {"restraint_schedule": "sequential", "torsion_softening": "off", **sections.pop("alchemy", {})}
    return Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"}, "resources": {"gpus": []},
                                  "alchemy": alchemy, **sections})


@pytest.fixture(scope="module")
def prepared_ligand(tmp_path_factory):
    """A prepared solvent system as a run writes it: 1-butoxybutane-like ether in water, with its ligand.json;
    and the same ligand in the same water as a prepared system "complex", in which it has other atom numbers
    (after the water, as the ligand of a complex comes after the protein). Returns (prep directory, the molecule,
    the box)."""
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    from openff.toolkit import Molecule
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from cufep.prep.forcefield import ForceFieldSpec, SystemSpec, create_system, make_forcefield
    from cufep.workflow import _write_system

    class Ligand:
        pass

    mol = Chem.AddHs(Chem.MolFromSmiles("CCOCCc1ccccc1"))
    AllChem.EmbedMolecule(mol, randomSeed=5)
    ligand = Ligand()
    ligand.offmol = Molecule.from_rdkit(mol, allow_undefined_stereo=True)
    ligand.offmol.assign_partial_charges("gasteiger")
    field = make_forcefield(ForceFieldSpec(), [ligand])
    modeller = app.Modeller(ligand.offmol.to_topology().to_openmm(),
                            (ligand.offmol.conformers[0].m_as("nanometer") + 1.0) * u.nanometer)
    modeller.addSolvent(field, boxSize=mm.Vec3(2.4, 2.4, 2.4) * u.nanometer)
    system = create_system(field, modeller.topology, SystemSpec(cutoff_nm=0.9))
    prep_dir = tmp_path_factory.mktemp("prepared") / "prep"
    prep_dir.mkdir()
    _write_system(prep_dir, "solvent", modeller, system, list(range(ligand.offmol.n_atoms)))
    (prep_dir / "ligand.json").write_text(ligand.offmol.to_json())
    other = app.Modeller(modeller.topology, modeller.positions)
    other.delete([next(other.topology.residues())])
    other.add(ligand.offmol.to_topology().to_openmm(),
              (ligand.offmol.conformers[0].m_as("nanometer") + 1.0) * u.nanometer)
    n = other.topology.getNumAtoms()
    _write_system(prep_dir, "complex", other, create_system(field, other.topology, SystemSpec(cutoff_nm=0.9)),
                  list(range(n - ligand.offmol.n_atoms, n)))
    box = np.asarray(modeller.topology.getPeriodicBoxVectors().value_in_unit(u.nanometer))
    return prep_dir, ligand.offmol, box


def test_the_settings_of_the_path_reach_the_system_of_a_leg(prepared_ligand):
    """From a Config to what runs: without this the record of the samples would name a path the System did not have."""
    import openmm as mm

    from cufep.alchemy.factory import SOFTENED_TORSION_FORCE_NAME
    from cufep.alchemy.restraints import BoreschRestraint
    from cufep.alchemy.torsions import rotatable_axes
    from cufep.workflow import alchemical_leg, load_prepared, path_record, samples_settings

    prep_dir, molecule, box = prepared_ligand
    prep = load_prepared(prep_dir, "solvent")
    axes = rotatable_axes(molecule.to_rdkit())
    assert len(axes) == 4                                  # C-O, O-C, C-C and C-C(aromatic) of the chain

    def built(cfg, restraint=None, is_complex=False):
        return alchemical_leg(cfg, mm.XmlSerializer.deserialize(prep["system_xml"]), prep, box, restraint, is_complex)

    def names(system):
        return [force.getName() for force in system.getForces()]

    plain, soft = built(_config()), built(_config(alchemy={"torsion_softening": "rotatable"}, **TABLE))
    assert plain.path.is_first_path and SOFTENED_TORSION_FORCE_NAME not in names(plain.alch.system)
    assert soft.path.softened and SOFTENED_TORSION_FORCE_NAME in names(soft.alch.system) and soft.xml != plain.xml
    # the bonds are those of the prepared ligand, in the atoms of the System of the leg
    assert soft.ligand_axes == list(axes)
    assert soft.alch.softened_axes == tuple(sorted((prep["ligand"][i], prep["ligand"][j]) for i, j in axes))
    record = path_record(soft, prep)
    assert record["path"] == {"leg": "solvent", "restraint_schedule": "sequential", "torsion_softening": "rotatable",
                              "version": 1}
    assert record["stages"] == ["discharge", "vanish"] and record["reference_rows"] == 48
    bonds = record["softened_torsions"]["bonds"]
    assert [tuple(b["ligand_atoms"]) for b in bonds] == list(axes) and all(b["torsion_terms"] > 0 for b in bonds)
    assert sum(b["torsion_terms"] for b in bonds) == soft.alch.softened_torsions > 0
    # the conditions of the samples name the path; those of the path of the first versions are as they were
    assert samples_settings(_config(), "solvent") == {key: value for key, value in samples_settings(
        _config(alchemy={"torsion_softening": "rotatable"}, **TABLE), "solvent").items() if key != "path"} | {
        "alchemy": {"softcore_alpha": 0.5}}
    assert samples_settings(_config(alchemy={"torsion_softening": "rotatable"}, **TABLE), "solvent")["path"] == record[
        "path"]
    # without the prepared ligand the bonds cannot be chosen
    from cufep.workflow import WorkflowError

    with pytest.raises(WorkflowError, match="prepared ligand"):
        alchemical_leg(_config(alchemy={"torsion_softening": "rotatable"}, **TABLE),
                       mm.XmlSerializer.deserialize(prep["system_xml"]), {**prep, "ligand_json": None}, box, None,
                       False)

    # the restraint: in parts on a staged complex leg, in one on every other
    waters = [a.index for a in prep["topology"].atoms() if a.name == "O" and a.residue.name == "HOH"][:3]
    restraint = BoreschRestraint(tuple(waters), tuple(prep["ligand"][:3]), 0.5, 1.5, 1.5, 0.0, 0.0, 0.0)
    no_rest2 = {"rest2": {"scale": 1.0}}

    def restraint_parameters(**alchemy):
        leg = built(_config(sampling=no_rest2, alchemy=alchemy, **TABLE), restraint, True)     # holds the System
        force = next(f for f in leg.alch.system.getForces() if f.getName() == "cufep_boresch_restraint")
        return [force.getGlobalParameterName(i) for i in range(force.getNumGlobalParameters())]

    assert restraint_parameters() == ["lambda_restraints"]
    assert restraint_parameters(restraint_schedule="synchronous") == ["lambda_restraints"]
    assert restraint_parameters(restraint_schedule="staged") == ["lambda_restraints", "lambda_restraint_angles",
                                                                 "lambda_restraint_dihedrals"]


def test_the_windows_of_the_configuration_are_on_the_path_of_the_leg():
    from cufep.workflow import alchemy_record, configured_schedule, path_of, samples_settings, windows_settings

    table = {"lambda_schedule": {"mode": "reference_table"}}
    assert configured_schedule(_config(), "complex") is None                    # adaptive: a precalculation decides
    assert len(configured_schedule(_config(**table), "complex").states) == 69
    assert len(configured_schedule(_config(**table), "solvent").states) == 48
    staged = _config(alchemy={"restraint_schedule": "staged", "torsion_softening": "rotatable"}, **table)
    schedule = configured_schedule(staged, "complex")
    assert len(schedule.states) == 64 and schedule.path == path_of(staged, "complex").to_dict()
    assert schedule.states == schedule_from_table(LegPath("complex", "staged", "rotatable"), 1.5).states
    # mode fixed: the windows of lambda_schedule.windows, the states of the path (no restrain stage on this one)
    fixed = _config(alchemy={"restraint_schedule": "staged"}, lambda_schedule={
        "mode": "fixed", "windows": {"complex": {"discharge": 3, "vanish": [0.0, 0.2923, 0.6, 1.0]}}})
    states = configured_schedule(fixed, "complex").states
    assert len(states) == 6 and states[3].lambda_restraint_dihedrals == 1.0 and states[3].lambda_restraints == 0.0
    assert states[3].lambda_restraint_angles == 1.0
    # the solvent leg has no restraint: its path, its windows and its record do not depend on the restraint schedule
    assert path_of(staged, "solvent") == LegPath("solvent", "sequential", "rotatable")
    only_staged = _config(alchemy={"restraint_schedule": "staged"}, **table)
    assert configured_schedule(only_staged, "solvent").to_dict() == configured_schedule(_config(**table),
                                                                                         "solvent").to_dict()
    assert alchemy_record(only_staged, "solvent") == alchemy_record(_config(), "solvent") == {"softcore_alpha": 0.5}
    assert alchemy_record(only_staged, "complex") == {"softcore_alpha": 0.5, "restraint_schedule": "staged"}
    assert windows_settings(only_staged, "solvent") == windows_settings(_config(), "solvent")
    assert samples_settings(only_staged, "solvent") == samples_settings(_config(), "solvent")
    assert samples_settings(only_staged, "complex")["path"]["restraint_schedule"] == "staged"


def test_settings_a_path_cannot_be_run_with_are_refused(tmp_path):
    from pydantic import ValidationError

    from cufep.config.schema import load_config

    # YAML reads a bare off as false: it is the setting "off"
    file = tmp_path / "config.yaml"
    file.write_text("system: {protein: p.pdb, ligand: l.sdf}\nalchemy: {torsion_softening: off}\n")
    assert load_config(file).alchemy.torsion_softening == "off"
    file.write_text("system: {protein: p.pdb, ligand: l.sdf}\nalchemy: {torsion_softening: on}\n")
    with pytest.raises(ValidationError):
        load_config(file)
    with pytest.raises(ValidationError, match="restraint_schedule"):
        _config(alchemy={"restraint_schedule": "parallel"})
    # every mode of the windows goes with every path (a precalculation chooses its windows on the path of the leg)
    for mode in ("adaptive", "fixed", "thermodynamic_length", "reference_table",
                 {"complex": "reference_table", "solvent": "adaptive"}):
        cfg = _config(alchemy={"restraint_schedule": "staged", "torsion_softening": "rotatable"},
                      lambda_schedule={"mode": mode})
        assert cfg.alchemy.restraint_schedule == "staged"
    # boosted replicas are attached to the restrained coupled state, which only a sequential leg passes through
    with pytest.raises(ValidationError, match="boosted_end_replicas"):
        _config(alchemy={"restraint_schedule": "staged"}, lambda_schedule={"mode": "reference_table"},
                sampling={"boosted_end_replicas": 2})


def test_the_legs_of_a_ligand_must_agree_in_the_softened_torsions():
    from cufep.analysis.mbar import stage_boundaries
    from cufep.workflow import cycle_differences, torsion_softening_of

    common = {"temperature_K": 298.15, "pressure_bar": 1.0, "prepared_systems_sha256": "a", "lrc_method": "none"}
    soft, kept = dict(common, torsion_softening="rotatable"), dict(common, torsion_softening="off")
    earlier = dict(common)                              # a result of a version before torsions could be softened
    differing, not_compared = cycle_differences([("complex leg", soft), ("solvent leg", kept)])
    assert len(differing) == 1 and "rotatable" in differing[0] and "off" in differing[0] and not not_compared
    assert cycle_differences([("complex leg", soft), ("solvent leg", earlier)])[0] == differing
    assert cycle_differences([("complex leg", kept), ("solvent leg", earlier)]) == ([], [])
    assert cycle_differences([("complex leg", soft), ("solvent leg", dict(soft))]) == ([], [])
    assert torsion_softening_of({"settings": {"alchemy": {"torsion_softening": "rotatable"}}}) == "rotatable"
    assert torsion_softening_of({"settings": {"alchemy": {"softcore_alpha": 0.5}}}) == "off"
    assert torsion_softening_of(None) == "off"
    # the stages of a leg on another path are still told by its charges and its Lennard-Jones interactions
    staged = [s.to_dict() for s in schedule_from_table(LegPath("complex", "staged", "rotatable")).states]
    assert stage_boundaries(staged) == {"discharge": (0, 20), "vanish": (20, 63)}
    sequential = [s.to_dict() for s in schedule_from_table(LegPath("complex", "sequential", "rotatable")).states]
    assert stage_boundaries(sequential) == {"restrain": (0, 5), "discharge": (5, 25), "vanish": (25, 68)}
    # samples that name the stages of their path by the IDs of their windows (issue #34, 1.4) have the same ranges
    # on every path, in the same order, so the free energies of the stages are what they were; the IDs are looked
    # up, not taken as positions
    for path in (LegPath("complex"), LegPath("solvent"), LegPath("complex", "staged"),
                 LegPath("complex", "synchronous", "rotatable"), LegPath("complex", "sequential", "rotatable"),
                 LegPath("solvent", "sequential", "rotatable")):
        rows = schedule_from_table(path)
        for schedule in (rows, rows.with_window("vanish", 0.5).with_window("discharge", 0.512)):
            dicts = [s.to_dict() for s in schedule.states]
            named = stage_boundaries(dicts, schedule.state_ids, schedule.stage_state_ids())
            assert named == stage_boundaries(dicts) and list(named) == list(stage_boundaries(dicts)) == list(
                path.stages)
    assert schedule.state_ids != sorted(schedule.state_ids)
    with pytest.raises(ValueError, match="by the IDs of states they do not have"):
        stage_boundaries(dicts, schedule.state_ids, {"discharge": [0, 999], "vanish": [999, 47]})


# ----------------------------------------------------------------------------- the decoupled end of the two legs
#: both legs with softened torsions, the windows the rows of the table (REST2 off: the complex has no protein)
SOFT = {"alchemy": {"torsion_softening": "rotatable"}, "sampling": {"rest2": {"scale": 1.0}}, **TABLE}


def _path_records(prepared_ligand, edit=None, **sections) -> dict:
    """What each leg writes as ``path.json``, from the System it runs: ``{"complex": ..., "solvent": ...}``.
    ``edit(system, prep)`` changes the prepared System of the complex leg first."""
    import openmm as mm

    from cufep.workflow import alchemical_leg, load_prepared, path_record

    prep_dir, _molecule, box = prepared_ligand
    records = {}
    for leg in ("complex", "solvent"):
        prep = load_prepared(prep_dir, leg)
        system = mm.XmlSerializer.deserialize(prep["system_xml"])
        if edit is not None and leg == "complex":
            edit(system, prep)
        built = alchemical_leg(_config(**(sections or SOFT)), system, prep, box, None, leg == "complex")
        records[leg] = path_record(built, prep)
    return records


def _one_term_about_an_axis(system, prep, molecule, change) -> tuple[list[int], int]:
    """Change one proper torsion term about the first rotatable bond of the ligand in a prepared System:
    ``change(force, index)``. Returns the term as a record names it: (its four ligand atoms, its periodicity)."""
    import openmm as mm
    import openmm.unit as u

    from cufep.alchemy.factory import bonded_pairs
    from cufep.alchemy.torsions import rotatable_axes

    local = {atom: i for i, atom in enumerate(prep["ligand"])}
    axis = rotatable_axes(molecule.to_rdkit())[0]
    bonds = bonded_pairs(system)
    force = next(f for f in system.getForces() if type(f) is mm.PeriodicTorsionForce)
    for t in range(force.getNumTorsions()):
        i, j, k, l, n, _phase, kval = force.getTorsionParameters(t)
        if not all(a in local for a in (i, j, k, l)) or kval.value_in_unit(u.kilojoule_per_mole) == 0.0:
            continue
        quad = [local[a] for a in (i, j, k, l)]
        proper = all((min(a, b), max(a, b)) in bonds for a, b in ((i, j), (j, k), (k, l)))
        if proper and tuple(sorted(quad[1:3])) == axis:
            change(force, t)
            return (quad if quad[1] < quad[2] else quad[::-1]), int(n)
    raise AssertionError("no proper torsion about the axis")


def test_the_record_of_a_path_holds_every_softened_term_in_the_atoms_of_the_ligand(prepared_ligand):
    """Issue #34, 1.5 and 1.2: what a leg writes of the end it decouples the ligand to is the same record in both
    legs, whose Systems number the ligand differently."""
    import math

    import openmm as mm
    import openmm.unit as u

    from cufep.alchemy.factory import bonded_pairs
    from cufep.alchemy.torsions import rotatable_axes
    from cufep.workflow import load_prepared

    prep_dir, molecule, _box = prepared_ligand
    records = _path_records(prepared_ligand)
    c, s = records["complex"], records["solvent"]
    preps = {leg: load_prepared(prep_dir, leg) for leg in records}
    assert preps["complex"]["ligand"] != preps["solvent"]["ligand"]            # other atoms of another System
    axes = rotatable_axes(molecule.to_rdkit())

    # the terms: those of the force field about the axes, by hand, in the atom numbers of the ligand (the ligand
    # of the solvent leg is the first molecule of its System, so its atoms have the numbers of the ligand)
    system = mm.XmlSerializer.deserialize(preps["solvent"]["system_xml"])
    bonds, n_atoms = bonded_pairs(system), molecule.n_atoms
    by_hand = []
    force = next(f for f in system.getForces() if type(f) is mm.PeriodicTorsionForce)
    for t in range(force.getNumTorsions()):
        i, j, k, l, n, phase, kval = force.getTorsionParameters(t)
        proper = all((min(a, b), max(a, b)) in bonds for a, b in ((i, j), (j, k), (k, l)))
        kval = kval.value_in_unit(u.kilojoule_per_mole)
        if max(i, j, k, l) < n_atoms and proper and (min(j, k), max(j, k)) in axes and kval != 0.0:
            quad = [i, j, k, l] if j < k else [l, k, j, i]
            by_hand.append((*quad, n, phase.value_in_unit(u.radian) % (2 * math.pi), kval))
    for record in (c, s):
        terms = record["softened_torsions"]["terms"]
        assert [(*t["ligand_atoms"], t["periodicity"], t["phase"], t["k"]) for t in terms] == sorted(by_hand)
        assert len(terms) == record["softened_torsions"]["torsion_terms"] > 0
        assert record["softened_torsions"]["terms_units"] == {"phase": "rad", "k": "kJ/mol"}
        assert record["record_version"] == 2
    # the ligand has what the record must treat: several terms of one torsion, and torsions that end in a hydrogen
    quads = [tuple(t[:4]) for t in by_hand]
    hydrogens = {a.molecule_atom_index for a in molecule.atoms if a.atomic_number == 1}
    assert len(quads) > len(set(quads)) and any({q[0], q[3]} & hydrogens for q in quads)

    # the bonds: the same atoms of the ligand, other atoms of the System
    for one, other in zip(c["softened_torsions"]["bonds"], s["softened_torsions"]["bonds"], strict=True):
        assert one["ligand_atoms"] == other["ligand_atoms"] and one["torsion_terms"] == other["torsion_terms"]
        assert one["system_atoms"] != other["system_atoms"]
        assert one["torsion_terms"] == sum(tuple(q[1:3]) == tuple(one["ligand_atoms"]) for q in quads)
    # the coefficients of the decoupled end: nothing left of the charges, the Lennard-Jones interactions and the
    # softened torsions, in both legs
    for record in (c, s):
        assert record["decoupled_end"]["coefficients"] == {
            "lambda_restraints": 1.0, "lambda_restraint_angles": 1.0, "lambda_restraint_dihedrals": 1.0,
            "lambda_electrostatics": 0.0, "lambda_sterics": 0.0, "lambda_torsions": 0.0, "rest2_scale": 1.0}
    # the atoms: the molecule the patterns are matched on, the prepared ligand, the System of the leg
    heavy = [a.molecule_atom_index for a in molecule.atoms if a.atomic_number > 1]
    for leg, record in records.items():
        assert record["atom_maps"] == {"rdkit_without_hydrogens_to_rdkit": heavy,
                                       "rdkit_to_ligand": list(range(n_atoms)),
                                       "ligand_to_system": preps[leg]["ligand"]}
    assert all(i in heavy and j in heavy for i, j in axes)
    # a leg on another path that softens nothing records its end, and no term and no atom
    staged = _path_records(prepared_ligand, alchemy={"restraint_schedule": "staged"},
                           sampling={"rest2": {"scale": 1.0}}, **TABLE)["complex"]
    assert staged["decoupled_end"]["coefficients"]["lambda_torsions"] == 1.0
    assert "softened_torsions" not in staged and "atom_maps" not in staged


def _softened_ligand(lig_dir, records, softening="rotatable", **fields):
    """The two finished legs of a ligand, each with its ``path.json`` (None: the leg has none)."""
    import json

    for leg, dg in (("complex", 160.0), ("solvent", 80.0)):
        d = lig_dir / "repeat_0" / leg
        d.mkdir(parents=True, exist_ok=True)
        (d / "result.json").write_text(json.dumps({
            "leg": leg, "delta_g_decouple": dg, "delta_g_mbar_error": 0.4, "restraint_release": 0.0, "lrc": 0.0,
            "backend": "openmm", "analysis": {"stage_delta_g": {"vanish": dg}, "min_overlap": 0.2}, "n_states": 15,
            "production_ns": 5.0, "notes": [], "units": "kJ/mol", "temperature_K": 298.15, "pressure_bar": 1.0,
            "prepared_systems_sha256": "a", "lrc_method": "none", "annihilate_electrostatics": False,
            "torsion_softening": softening, **fields}))
        (d / "path.json").unlink(missing_ok=True)
        if records.get(leg) is not None:
            (d / "path.json").write_text(json.dumps(records[leg], indent=1))
    return lig_dir


def _as_version_1(record: dict) -> dict:
    """The record of a path as the first version of the file held it: the bonds and the numbers of their terms."""
    softened = {key: value for key, value in record["softened_torsions"].items()
                if key not in ("terms", "terms_units")}
    return {key: value for key, value in record.items()
            if key not in ("record_version", "decoupled_end", "atom_maps")} | {"softened_torsions": softened}


def test_legs_that_decouple_the_ligand_to_another_end_are_not_combined(prepared_ligand, tmp_path):
    """Issue #34, 1.5: the two legs agreed in ``torsion_softening`` and were combined whatever each had softened
    in its own System. With the phase of one torsion term changed in the System of the complex leg alone, the
    ligand gets no binding free energy and the term is named."""
    import openmm.unit as u

    from cufep.run import failed_legs
    from cufep.workflow import combine_ligand

    _prep_dir, molecule, _box = prepared_ligand
    records = _path_records(prepared_ligand)
    out = combine_ligand(_softened_ligand(tmp_path / "same", records), "lig", 1)
    assert out["dg_bind"] == pytest.approx((80.0 - 160.0) / 4.184) and out["inconsistent_legs"] == []
    assert out["decoupled_end_compared"] == {
        "by": "terms", "record_versions": {"complex leg": 2, "solvent leg": 2},
        "compared": "every softened torsion term (the four ligand atoms, periodicity, phase, force constant) and "
                    "the coefficients of the decoupled end (lambda_electrostatics, lambda_sterics, lambda_torsions)"}
    assert "decoupled_end" in out["cycle_conditions"]

    # the phase of one term, in the complex leg only
    named = []

    def turned(force, t):
        i, j, k, l, n, phase, kval = force.getTorsionParameters(t)
        force.setTorsionParameters(t, i, j, k, l, n, phase + 0.5 * u.radian, kval)

    changed = _path_records(prepared_ligand, edit=lambda system, prep: named.append(
        _one_term_about_an_axis(system, prep, molecule, turned)))
    (atoms, periodicity), = named
    out = combine_ligand(_softened_ligand(tmp_path / "phase", {**records, "complex": changed["complex"]}), "lig", 1)
    assert "dg_bind" not in out and out["n_repeats"] == 0
    term = f"softened torsion term about the ligand atoms {'-'.join(str(a) for a in atoms)} with periodicity " \
           f"{periodicity}: complex leg (phase "
    assert len(out["inconsistent_legs"]) == 1 and out["inconsistent_legs"][0].startswith(term)
    assert " rad, force constant " in out["inconsistent_legs"][0] and "solvent leg (phase " in out[
        "inconsistent_legs"][0]
    assert out["warnings"][0].startswith("NO BINDING FREE ENERGY: the legs do not decouple the ligand to the same "
                                         "end (" + term)
    assert failed_legs([dict(out, selected_legs=[[0, "complex"]])]) != []          # the command ends with an error

    # a term that one leg does not have
    def removed(force, t):
        i, j, k, l, n, phase, _kval = force.getTorsionParameters(t)
        force.setTorsionParameters(t, i, j, k, l, n, phase, 0.0)

    fewer = _path_records(prepared_ligand, edit=lambda system, prep: _one_term_about_an_axis(
        system, prep, molecule, removed))
    out = combine_ligand(_softened_ligand(tmp_path / "fewer", {**records, "complex": fewer["complex"]}), "lig", 1)
    assert "dg_bind" not in out and "complex leg (no such term), solvent leg (phase " in out["inconsistent_legs"][0]
    # the coefficients of the last window
    other_end = {**records["complex"], "decoupled_end": {"coefficients": dict(
        records["complex"]["decoupled_end"]["coefficients"], lambda_torsions=0.5)}}
    out = combine_ligand(_softened_ligand(tmp_path / "end", {**records, "complex": other_end}), "lig", 1)
    assert "dg_bind" not in out and out["inconsistent_legs"] == [
        "coefficient lambda_torsions of the decoupled end: complex leg 0.5, solvent leg 0"]

    # records of the first version of the file hold the bonds and the numbers of their terms: legs with such a
    # record are compared by those, as far as the record of the time goes, and the result says so
    for name, versions in (("old", {"complex": 1, "solvent": 1}), ("mixed", {"complex": 2, "solvent": 1})):
        legs = {leg: _as_version_1(record) if versions[leg] == 1 else record
                for leg, record in {**records, "complex": changed["complex"]}.items()}
        out = combine_ligand(_softened_ligand(tmp_path / name, legs), "lig", 1)
        assert out["dg_bind"] == pytest.approx((80.0 - 160.0) / 4.184) and out["inconsistent_legs"] == []
        assert out["decoupled_end_compared"] == {
            "by": "bonds", "compared": "the rotatable bonds and the number of softened torsion terms about each",
            "record_versions": {f"{leg} leg": version for leg, version in versions.items()}}
        assert sum("were compared by the rotatable bonds and the number of softened torsion terms about each "
                   "alone: path.json of the " in w for w in out["warnings"]) == 1
    old = {"complex": _as_version_1(fewer["complex"]), "solvent": _as_version_1(records["solvent"])}
    out = combine_ligand(_softened_ligand(tmp_path / "old_fewer", old), "lig", 1)
    bond = old["solvent"]["softened_torsions"]["bonds"][0]
    assert "dg_bind" not in out and out["inconsistent_legs"] == [
        "softened torsion terms about the rotatable bond between the ligand atoms "
        f"{bond['ligand_atoms'][0]}-{bond['ligand_atoms'][1]}: complex leg {bond['torsion_terms'] - 1}, "
        f"solvent leg {bond['torsion_terms']}"]

    # a leg that softens torsions and has no record of them: combined, and the result says what was not compared
    out = combine_ligand(_softened_ligand(tmp_path / "none", {**records, "complex": None}), "lig", 1)
    assert "dg_bind" in out and out["not_compared"] == [
        "softened torsions of the ligand at its decoupled end: not recorded for the complex leg (path.json of the "
        "leg is not there, or is not of its samples)"]
    # legs that soften nothing are not asked, whatever their directories hold (a leg on the path of the first
    # versions writes no record and can keep the one of samples it had before)
    out = combine_ligand(_softened_ligand(tmp_path / "off", {**records, "complex": changed["complex"]},
                                          softening="off"), "lig", 1)
    assert "dg_bind" in out and "decoupled_end_compared" not in out and out["not_compared"] == []


# ----------------------------------------------------------------------------- the states of a path on a platform
#: the tolerances on OpenMM's Reference platform, which computes in double precision. The largest numbers of the
#: twelve cells on it (spikes/m63_path_state_record.py Reference, 2026-12-12): 2e-11 kT, 2e-12 kJ/mol and
#: 9e-11 kJ/mol/nm. One torsion term or one part of the restraint that a side lacks is 1e-2 or more
REFERENCE_TOLERANCES = dict.fromkeys(UNITS, 1e-6)


def _on_reference(case: dict, **more) -> dict:
    return path_state_record(context_of=lambda system: reference_context(system, case["positions"], case["box"]),
                             backend="OpenMM Reference platform", tolerances=REFERENCE_TOLERANCES, pressure_bar=1.0,
                             **{**case, **more})


@pytest.mark.parametrize("rest2, coefficients, softened", PATH_CHECK_CASES)
def test_the_states_of_a_path_are_those_of_a_context_set_to_each(dipeptides_in_water, rest2, coefficients, softened):
    """The test matrix of issue #34 (work 1) on the Reference platform: REST2 off and on, the two coefficients
    of the restraint equal and different in the windows between the ends, with no rotatable bond, with several
    Fourier terms of one torsion, and with an improper torsion about a softened bond. In every cell the energies
    the replica exchange reads are those of the Context set to each window; the physical end is the System of
    the path of the first versions in energy and forces; the restraint with two equal coefficients is the
    restraint with one; and a ligand moved by a cell vector has the same energies and forces."""
    record = _on_reference(path_check_case(dipeptides_in_water, rest2, coefficients, softened))
    assert beyond_tolerance(record) == []
    # every number is in the record, with its unit and the tolerance it was held to, and where it was made
    assert {name: number["unit"] for name, number in record["differences"].items()} == UNITS
    assert all(number["tolerance"] == 1e-6 and number["value"] is not None
               for number in record["differences"].values())
    assert record["platform"] == "Reference" and record["backend"] == "OpenMM Reference platform"
    assert record["largest_force"]["value"] > 100.0 and record["largest_force"]["unit"] == "kJ/mol/nm"
    # the cell is the one it is said to be
    states = record["states"]
    assert len(states) == 6 and record["state_in_the_middle"] == 3
    in_parts = [s for s in states if s["lambda_restraints"] != s["lambda_restraint_dihedrals"]]
    assert len(in_parts) == (4 if coefficients == "different" else 0)
    assert len(record["states_with_equal_restraint_coefficients"]) == (1 if coefficients == "different" else 5)
    assert 0.0 < states[3]["lambda_restraints"] < 1.0 and 0.0 < states[3]["lambda_torsions"] < 1.0
    assert (max(s["rest2_scale"] for s in states) == 2.0) == rest2 == record["system"]["rest2"]
    assert record["system"]["restraint_in_parts"]
    if softened == "no_axis":
        assert record["system"]["softened_terms"] == 0
    else:
        assert record["system"]["softened_terms"] > 4 and record["system"]["most_terms_of_a_torsion"] > 1
    assert (record["input"]["impropers_about_the_softened_bonds"] > 0) == (softened == "impropers")


def test_the_record_of_the_states_of_a_path_shows_what_differs(dipeptides_in_water):
    """The numbers of the record are not small by construction: with one torsion term of the ligand and the
    reference distance of the restraint changed in the System the path is compared with, the numbers of the
    physical end and of the restraint are beyond their tolerances, and no other."""
    import openmm as mm
    import openmm.unit as u

    case = path_check_case(dipeptides_in_water, False, "equal", "impropers")
    other = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(case["first_path_system"]))
    ligand = set(case["ligand"])
    torsions = next(f for f in other.getForces() if type(f) is mm.PeriodicTorsionForce)
    t = next(t for t in range(torsions.getNumTorsions())
             if set(torsions.getTorsionParameters(t)[:4]) <= ligand
             and torsions.getTorsionParameters(t)[6].value_in_unit(u.kilojoule_per_mole) != 0.0)
    i, j, k, l, n, phase, kval = torsions.getTorsionParameters(t)
    torsions.setTorsionParameters(t, i, j, k, l, n, phase, 1.5 * kval)
    restraint = next(f for f in other.getForces() if f.getName() == "cufep_boresch_restraint")
    atoms, values = restraint.getBondParameters(0)
    names = [restraint.getPerBondParameterName(p) for p in range(restraint.getNumPerBondParameters())]
    values = list(values)
    values[names.index("r0")] += 0.02
    restraint.setBondParameters(0, atoms, values)
    record = _on_reference(case, first_path_system=other)
    assert sorted(line.split(":")[0] for line in beyond_tolerance(record)) == [
        "physical_end_energy", "physical_end_force", "restraint_energy", "restraint_force"]
    assert record["differences"]["physical_end_force"]["value"] > 1.0          # kJ/mol/nm
    # what the record cannot be asked for
    with pytest.raises(ValueError, match="no number of the record"):
        path_state_record(context_of=None, backend="x", tolerances={"energy": 1.0}, **case)
    with pytest.raises(ValueError, match="physical end"):
        path_state_record(context_of=None, backend="x", tolerances={}, **{**case, "states": case["states"][1:]})


def test_a_leg_on_another_path_resumes_in_the_states_of_its_path(tmp_path, dipeptides_in_water):
    """Issue #34, work 1 (a leg that is interrupted and run again): a staged leg with softened torsions and REST2
    is run, stopped and resumed from its checkpoint. The rows stored before are kept, the states of the samples
    are those of the path with every coefficient, and the energies stored after the restart are those of the
    configurations of the replicas in the states of the path, on a Context set to each."""
    import openmm as mm

    from cufep.sampling.hrex import ReplicaExchangeSampler
    from cufep.sampling.states import BAR_NM3_TO_KJ_MOL, R_GAS, set_state
    from cufep.sampling.storage import read_samples
    from cufep.sampling.worker import LegSpec

    case = path_check_case(dipeptides_in_water, True, "different", "impropers")
    states = case["states"]
    path = LegPath("complex", "staged", "rotatable")
    spec = LegSpec(name="path", system_xml=mm.XmlSerializer.serialize(case["system"]),
                   states=[s.to_dict() for s in states], n_atoms=case["system"].getNumParticles(), backend="openmm",
                   platform="CPU", precision="mixed", temperature_K=300.0, pressure_bar=1.0, barostat="isotropic",
                   barostat_frequency=5, timestep_fs=2.0, steps_per_iteration=10, seed=5, cpu_threads=1,
                   settings={"path": path.to_dict()}, frame_atoms=list(case["ligand"]))
    assert any("lambda_torsions" in s for s in spec.states) and any(
        "lambda_restraint_dihedrals" in s for s in spec.states)
    leg = tmp_path / "hrex"
    with ReplicaExchangeSampler(spec, leg, devices=[None], inline=True, log=lambda m: None) as s:
        s.initialize(case["positions"], case["box"])
        s.run(3, record_stride=1, checkpoint_stride=3)
    first = read_samples(leg)
    assert first["u"].shape == (3, 6, 6)
    with ReplicaExchangeSampler(spec, leg, devices=[None], inline=True, log=lambda m: None) as s:
        assert s.restore() and s.iteration == 3
        s.run(3, record_stride=1, checkpoint_stride=3)
        positions, boxes, _assigned = s.current_configurations()
    data = read_samples(leg)
    assert data["u"].shape == (6, 6, 6)
    for key in ("u", "states", "volume"):
        np.testing.assert_array_equal(data[key][:3], first[key])            # the rows before are kept as they were
    assert data["attrs"]["states"] == spec.states and data["attrs"]["conditions"]["settings"] == spec.settings

    # the last row: the energies of the configuration of every replica at every state of the path
    ctx = mm.Context(case["system"], mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"),
                     {"Threads": "1", "DeterministicForces": "true"})
    beta = 1.0 / (R_GAS * 300.0)
    direct, first_path = np.zeros((6, 6)), np.zeros((6, 6))
    for r in range(6):
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in boxes[r]])
        ctx.setPositions(positions[r])
        pv = 1.0 * float(np.linalg.det(boxes[r])) * BAR_NM3_TO_KJ_MOL
        for k, state in enumerate(states):
            set_state(ctx, state)
            direct[r, k] = beta * (potential(ctx) + pv)
            # (the state of the path of the first versions with the same charges, sterics and REST2 scale)
            set_state(ctx, AlchemicalState(state.lambda_restraints, state.lambda_electrostatics,
                                           state.lambda_sterics, rest2_scale=state.rest2_scale))
            first_path[r, k] = beta * (potential(ctx) + pv)
    stored = data["u"][-1]
    # kT. The CPU platform computes in single precision: 0.0003 and 0.0006 in two runs; the same states without
    # the coefficients of the path are 12.8 away
    assert np.max(np.abs(stored - direct)) < 0.01
    assert np.max(np.abs(stored - first_path)) > 1.0


def test_the_record_of_every_window_of_a_leg_is_made_from_the_configuration(prepared_ligand):
    """``sampling.record_torsions`` from a Config to what the workers of a leg are given, in both legs."""
    from cufep.alchemy.torsions import rotatable_axes
    from cufep.workflow import WorkflowError, load_prepared, window_record

    prep_dir, molecule, _box = prepared_ligand
    prep = load_prepared(prep_dir, "solvent")
    assert window_record(_config(), prep, False) == (None, None)
    # the numbers of the binding site are of the complex leg alone: the solvent leg records nothing with them
    assert window_record(_config(sampling={"record_every_window": True}), prep, False) == (None, None)
    spec, record = window_record(_config(sampling={"record_torsions": True}), prep, False)
    axes = rotatable_axes(molecule.to_rdkit())
    assert [tuple(quad[1:3]) for quad in record["ligand_torsions"]["atoms"]] == list(axes)
    assert spec["torsions"] == [[prep["ligand"][i] for i in quad] for quad in record["ligand_torsions"]["atoms"]]
    assert record["columns"] == spec["columns"] and len(spec["columns"]) == len(axes) == 4
    assert all(name.startswith("ligand_torsion_rad ") for name in spec["columns"]) and "waters" not in spec
    assert len(record["ligand_torsions"]["symmetry"]) == 4
    with pytest.raises(WorkflowError, match="prepared ligand"):
        window_record(_config(sampling={"record_torsions": True}), {**prep, "ligand_json": None}, False)


def test_a_precalculation_chooses_windows_on_the_path_of_the_leg(dipeptides_in_water):
    """Adaptive lambda scheduling on a staged leg with softened torsions: its windows and the candidates whose
    energies it records are states of the path, and the schedule it gives is of that path."""
    import openmm as mm

    from cufep.alchemy.factory import make_alchemical_system
    from cufep.alchemy.restraints import BoreschRestraint
    from cufep.alchemy.schedule import (
        AlsSettings,
        adaptive_schedule,
        candidate_energies,
        first_iteration_states,
        state_at,
    )
    from cufep.sampling.states import R_GAS, StateEnergyEvaluator

    system, top, pos, box, ligand, other = dipeptides_in_water
    names = {(a.residue.chain.index, a.residue.name, a.name): a.index for a in top.atoms()}
    host = tuple(names[0, "ALA", n] for n in ("CA", "N", "C"))
    guest = tuple(names[1, "ALA", n] for n in ("CA", "N", "C"))
    restraint = BoreschRestraint(host, guest, *(float(v) + 0.05 for v in BoreschRestraint(
        host, guest, 0, 0, 0, 0, 0, 0).values(pos)))
    alch = make_alchemical_system(system, ligand, softened_axes=[(names[1, "ALA", "N"], names[1, "ALA", "CA"])])
    alch.system.addForce(restraint.create_force(parts=True))
    path = LegPath("complex", "staged", "rotatable")
    integ = mm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
    integ.setRandomNumberSeed(3)
    # (one thread and deterministic forces: two evaluations of a state are then the same number, and the windows
    # the precalculation chooses do not depend on the load of the machine)
    ctx = mm.Context(alch.system, integ, mm.Platform.getPlatformByName("CPU"),
                     {"Threads": "1", "DeterministicForces": "true"})
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300.0, 2)

    # the candidates of a stage are states of the path: their energies are those of the path's states
    grid = np.linspace(0.0, 1.0, 5)
    beta = 1.0 / (R_GAS * 300.0)
    recorded = candidate_energies(ctx, "vanish", grid, beta, list(path.stages), 1.0, path.to_dict())
    direct = StateEnergyEvaluator(ctx, [path.state("vanish", lam) for lam in grid], 300.0, None).reduced_potentials()[0]
    assert recorded == pytest.approx(direct, abs=1e-9)
    first_path = candidate_energies(ctx, "vanish", grid, beta, list(path.stages), 1.0)
    assert np.max(np.abs((recorded - recorded[0]) - (first_path - first_path[0]))) > 0.1       # kT
    assert state_at("vanish", 0.5, list(path.stages), 1.0, path.to_dict()) == path.state("vanish", 0.5)
    assert state_at("vanish", 0.5, ["discharge", "vanish"]) == stage_state("vanish", 0.5)
    start = {"restrain": 3, "discharge": 3, "vanish": 3}
    assert first_iteration_states(list(path.stages), start, 11, path=path.to_dict()) == [
        path.state(stage, lam) for stage, lam in (("discharge", 0.0), ("discharge", 0.5), ("vanish", 0.0),
                                                   ("vanish", 0.5), ("vanish", 1.0))]

    settings = AlsSettings(overlap_threshold=0.04, candidates=11, initial_windows=start, window_ps=0.2,
                           sample_interval_ps=0.02, walk_ps=0.02, max_windows=7, path=path.to_dict())
    schedule, configs = adaptive_schedule(ctx, integ, list(path.stages), 300.0, 2.0, settings, lambda m: None)
    assert schedule.mode == "adaptive" and schedule.path == path.to_dict() and len(configs) == len(schedule.states)
    assert schedule.stages == ["discharge", "vanish"] and 5 <= len(schedule.states) <= 7
    for state, lam, k in zip(schedule.states, schedule.stage_lambda, schedule.stage_of_state, strict=True):
        assert state == path.state(schedule.stages[k], lam)
    # the five windows of the start are 0 to 4 in their order; a window the precalculation added has a later
    # number, and every window has its progress on the path
    started = [("discharge", 0.0), ("discharge", 0.5), ("discharge", 1.0), ("vanish", 0.5), ("vanish", 1.0)]
    places = [(schedule.stages[k], round(lam, 6)) for k, lam in zip(schedule.stage_of_state, schedule.stage_lambda)]
    assert len(set(schedule.state_ids)) == len(places)
    assert all(i == started.index(place) if place in started else i >= 5
               for i, place in zip(schedule.state_ids, places, strict=True))
    assert schedule.t == pytest.approx([path.progress(*place) for place in places]) and schedule.t == sorted(schedule.t)
    schedule.check_leg("complex", list(path.stages), path)
    assert schedule.states[0] == AlchemicalState(0.0, 1.0, 1.0) and schedule.states[-1] == AlchemicalState(
        1.0, 0.0, 0.0, lambda_torsions=0.0)


def test_the_precalculation_of_a_run_is_given_the_path_of_the_leg():
    from cufep.workflow import als_settings

    assert als_settings(_config(), "complex").path is None
    staged = _config(alchemy={"restraint_schedule": "staged"})          # adaptive windows, the default mode
    assert als_settings(staged, "complex").path == LegPath("complex", "staged").to_dict()
    assert als_settings(staged, "solvent").path is None                  # no restraint: the path of the first versions
    soft = _config(alchemy={"torsion_softening": "rotatable"}, lambda_schedule={"mode": "thermodynamic_length"})
    assert als_settings(soft, "solvent").path == LegPath("solvent", "sequential", "rotatable").to_dict()
    # the decoupled side of the first windows of a staged leg is counted on its own stages
    end = {"decoupled_end_start": {"enabled": True}}
    from_the_end = _config(alchemy={"restraint_schedule": "staged"}, lambda_schedule=end)
    assert from_the_end.lambda_schedule.decoupled_end_start.enabled


@pytest.mark.parametrize("path", ["sequential", "staged", "synchronous"])
@pytest.mark.parametrize("leg", ["complex", "solvent"])
def test_the_validation_softens_the_torsions_as_the_path_of_its_leg_does(prepared_ligand, path, leg):
    """The owner's reviews of e0fe611 and cf59499: the windows `cufep validate` compares the backends on had every
    `lambda_torsions` at 1 although the run scales them to 0, and then those of a solvent leg for both legs, while
    the softening follows the reference table of each leg (a complex leg on `sequential` has a restrain stage before
    the two stages the validation compares, so its coefficients start below 1). The windows stay those two stages
    without a restraint, each one's coefficient is that of the leg's own path, and `off` keeps them all at 1."""
    import dataclasses

    import openmm as mm

    from cufep.alchemy.paths import LegPath
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.sampling.states import STAGES_SOLVENT
    from cufep.validate import validation_system
    from cufep.workflow import load_prepared

    prep_dir, _molecule, box = prepared_ligand
    prep = load_prepared(prep_dir, leg)
    system = mm.XmlSerializer.deserialize(prep["system_xml"])
    plain = fixed_schedule(list(STAGES_SOLVENT), {"discharge": 4, "vanish": 6}, 1.0)
    for softening in ("off", "rotatable"):
        cfg = _config(alchemy={"restraint_schedule": path, "torsion_softening": softening},
                      analysis={"lrc": "none"}, sampling={"rest2": {"scale": 1.0}})
        _built, schedule = validation_system(cfg, system, prep, box, leg)
        assert schedule.stages == list(STAGES_SOLVENT) and len(schedule.states) == len(plain.states)
        wanted = LegPath(leg, path, softening)
        for state, stage, lam, flat in zip(schedule.states, (schedule.stages[k] for k in schedule.stage_of_state),
                                           schedule.stage_lambda, plain.states, strict=True):
            assert state.lambda_torsions == pytest.approx(wanted.state(stage, lam, 1.0).lambda_torsions)
            # every other coefficient is that of the windows this diagnostic always compared
            assert dataclasses.replace(state, lambda_torsions=1.0) == dataclasses.replace(flat, lambda_torsions=1.0)
        if softening == "off":
            assert all(state.lambda_torsions == 1.0 for state in schedule.states)


def test_windows_of_the_first_version_of_the_path_staged_are_refused_before_the_run_writes_anything(tmp_path):
    """Independent review of 1e5f569: a staged complex leg whose windows are of version 1 of the path (the angles of the
    restraint with the distance) and that has no samples yet passed the check before the run, and run_leg refused it
    only after the scheduler had begun the leg and its path.json had been written with version 2. The check before the
    run reads the windows of the leg as the run does (with their path); the windows of version 2 still pass."""
    from dataclasses import replace

    from cufep.workflow import WorkflowError, check_leg_reuse

    cfg = _config(alchemy={"restraint_schedule": "staged", "torsion_softening": "rotatable"},
                  lambda_schedule={"mode": "reference_table"})
    path = LegPath("complex", "staged", "rotatable")
    now = schedule_from_table(path, rest2_scale=cfg.sampling.rest2.scale)
    leg_dir = tmp_path / "lig" / "repeat_0" / "complex"
    leg_dir.mkdir(parents=True)
    sched_file = leg_dir / "schedule.yaml"
    production = cfg.sampling.production("complex")
    record_equilibration(leg_dir, cfg)
    now.save(sched_file, leg="complex")
    check_leg_reuse(cfg, tmp_path / "lig", "complex", 0, {"made_from": {}}, production)
    # the same windows as version 1 wrote them: the angles not named, the version 1
    first = replace(now, states=[replace(s, lambda_restraint_angles=None) for s in now.states],
                    path={**path.to_dict(), "version": 1})
    first.save(sched_file, leg="complex")
    written = {p: p.read_bytes() for p in leg_dir.rglob("*") if p.is_file()}
    with pytest.raises(WorkflowError, match="another path"):
        check_leg_reuse(cfg, tmp_path / "lig", "complex", 0, {"made_from": {}}, production)
    assert {p: p.read_bytes() for p in leg_dir.rglob("*") if p.is_file()} == written


def test_a_schedule_of_a_path_whose_states_are_not_those_of_the_path_is_refused():
    """The owner's review of 1e5f569: a schedule of the path staged (version 2) whose state 21 left out
    lambda_restraint_angles (the angles then at the coefficient of the distance, 0, with the dihedrals at 0.2154)
    passed validate_states and Schedule.check_leg, its ends and path being right. Every state of a schedule on a path
    is the state of the path at its stage and lambda."""
    from dataclasses import replace

    path = LegPath("complex", "staged", "rotatable")
    schedule = schedule_from_table(path, rest2_scale=1.5)
    schedule.check_leg("complex", list(path.stages), path)
    for k, changed in ((21, {"lambda_restraint_angles": None}), (30, {"lambda_torsions": 1.0}),
                       (40, {"lambda_restraints": 0.5})):
        states = list(schedule.states)
        states[k] = replace(states[k], **changed)
        validate_states(states)                                      # each a legal state on its own
        with pytest.raises(ValueError, match=f"its state {k} .* is not the state of its path"):
            replace(schedule, states=states).check_leg("complex", list(path.stages), path)


def test_the_windows_a_leg_has_are_held_to_its_path_and_read_safely_before_the_run_writes_anything(tmp_path):
    """The owner's reviews of 1e5f569 and 2728474, through the check before a run (check_leg_reuse), each refusal with
    the file it is of and nothing written: a file of the path staged (version 2) whose state 21 leaves out the angles
    of the restraint, named by the coefficient; a stage number -1, arrays one short, a lambda of 1.1 (taken as the last
    stage, an IndexError, the end of the stage before). A window that differs from the path in its REST2 scale alone
    is accepted, as Schedule.t allows several scales at one lambda."""
    from dataclasses import replace

    import yaml

    from cufep.workflow import WorkflowError, check_leg_reuse

    cfg = _config(alchemy={"restraint_schedule": "staged", "torsion_softening": "rotatable"},
                  lambda_schedule={"mode": "reference_table"})
    path = LegPath("complex", "staged", "rotatable")
    now = schedule_from_table(path, rest2_scale=cfg.sampling.rest2.scale)
    leg_dir = tmp_path / "lig" / "repeat_0" / "complex"
    leg_dir.mkdir(parents=True)
    sched_file = leg_dir / "schedule.yaml"
    production = cfg.sampling.production("complex")
    record_equilibration(leg_dir, cfg)

    def check():
        check_leg_reuse(cfg, tmp_path / "lig", "complex", 0, {"made_from": {}}, production)

    states = list(now.states)
    states[30] = replace(states[30], rest2_scale=1.25)
    replace(now, states=states).save(sched_file, leg="complex")
    check()                                                       # the REST2 scale of a window is its own
    states = list(now.states)
    states[21] = replace(states[21], lambda_restraint_angles=None)
    replace(now, states=states).save(sched_file, leg="complex")
    with pytest.raises(WorkflowError, match=r"schedule.yaml.*state 21 \(ID 21\).*lambda_restraint_angles 0 where "
                                            r"the path has 0\.21"):
        check()
    now.save(sched_file, leg="complex")
    good = yaml.safe_load(sched_file.read_text())
    for name, change in (("stage -1", lambda d: d["stage_of_state"].__setitem__(-1, -1)),
                         ("one short", lambda d: d["stage_lambda"].pop()),
                         ("lambda 1.1", lambda d: d["stage_lambda"].__setitem__(-1, 1.1))):
        bad = {**good, "stage_of_state": list(good["stage_of_state"]), "stage_lambda": list(good["stage_lambda"])}
        change(bad)
        sched_file.write_text(yaml.safe_dump(bad, sort_keys=False))
        written = sched_file.read_bytes()
        with pytest.raises(WorkflowError, match="schedule.yaml"):
            check()
        assert sched_file.read_bytes() == written, name
    # review of 97bd6a7: a file that cannot be read at all (a coefficient above 1) is refused with the file and what
    # to do, as the others are
    bad = {**good, "states": [dict(s) for s in good["states"]]}
    bad["states"][21]["lambda_restraint_angles"] = 1.2
    sched_file.write_text(yaml.safe_dump(bad, sort_keys=False))
    written = sched_file.read_bytes()
    with pytest.raises(WorkflowError, match=r"schedule\.yaml.*--reschedule"):
        check()
    assert sched_file.read_bytes() == written


@pytest.mark.parametrize("leg", ["complex", "solvent"])
def test_a_check_before_a_run_names_a_schedule_it_cannot_read_and_what_to_do(tmp_path, leg):
    """Independent review of 39076f5, the class of the owner's review of 97bd6a7: with
    lambda_schedule.decoupled_end_start the check of the decoupled side of a complex leg, and with start_from
    representative_frame the check of the start of a solvent leg, read the windows of the leg before the check that
    names the file, and a state with lambda_sterics 1.2 was refused as a bare ValueError, without the file or what to
    do. Every check before a run reads them by one reader; nothing is written."""
    from cufep.workflow import WorkflowError, check_leg_reuse, check_solvent_start_of_the_representative_frame

    if leg == "complex":
        cfg = _config(lambda_schedule={"mode": {"complex": "fixed", "solvent": "adaptive"},
                                       "start_configurations": "precalculation",
                                       "decoupled_end_start": {"enabled": True}})
    else:
        cfg = _config(lambda_schedule={"start_from": "representative_frame"},
                      sampling={"record_whole_system_frames": True})
    lig = tmp_path / "lig"
    leg_dir = lig / "repeat_0" / leg
    leg_dir.mkdir(parents=True)
    sched_file = leg_dir / "schedule.yaml"
    schedule_from_table(LegPath(leg), rest2_scale=cfg.sampling.rest2.scale).save(sched_file, leg=leg)
    sched_file.write_text(sched_file.read_text().replace("lambda_sterics: 1.0", "lambda_sterics: 1.2", 1))
    written = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(WorkflowError, match=rf"schedule\.yaml cannot be read for the {leg} leg: .*lambda outside "
                                            r"\[0, 1\].*--reschedule"):
        if leg == "complex":
            check_leg_reuse(cfg, lig, leg, 0, {"made_from": {}}, cfg.sampling.production(leg))
        else:
            check_solvent_start_of_the_representative_frame(cfg, lig, leg, 0, False, None)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == written


def _restrained_window(schedule) -> int:
    """The first window of ``schedule`` whose restraint is partly on."""
    return next(k for k, s in enumerate(schedule.states) if 0.0 < s.lambda_restraints < 1.0)


@pytest.mark.parametrize("given", [False, True])
def test_a_window_with_a_rest2_scale_is_refused_for_a_leg_without_rest2(tmp_path, given):
    """Review of 97bd6a7: with REST2 off (sampling.rest2.scale 1) a file of scale 1 with one window at 1.25 passed the
    checks, the leg's own at a resume and a given one before --reschedule set the windows and samples of the leg aside;
    the System of the leg is built without REST2 and refused the window when the run set it. It is refused there, and
    with REST2 on a window of a scale of its own is still taken. Review of 39076f5: so are a file of scale nan (neither
    on nor off), a window at 1.0000000005 in a file of scale 1 (within the tolerance of 1e-9, while the run sets a
    window of exactly 1 only), and a file of scale 1.0000000005 (REST2 on) for a leg without REST2."""
    from dataclasses import replace

    from cufep.workflow import WorkflowError, check_given_schedule, check_leg_reuse

    path = LegPath("complex", "staged", "rotatable")
    lig = tmp_path / "lig"
    leg_dir = lig / "repeat_0" / "complex"
    leg_dir.mkdir(parents=True)
    # (the scale of the file, that of window 30, that of the run, the refusal)
    for of_file, window, run, refused in (
            (1.0, 1.25, 1.0, r"state 30 has a REST2 scale of 1\.25"),
            (float("nan"), 1.25, 1.0, r"its REST2 scale is nan"),
            (1.0, 1.0000000005, 1.0, r"state 30 has a REST2 scale of 1\.0000000005"),
            (1.0000000005, 1.0, 1.0, r"REST2 scale of 1\.0000000005 but .* 1\b"),
            (1.5, 1.25, 1.5, None)):
        schedule = schedule_from_table(path, rest2_scale=1.5 if of_file == 1.5 else 1.0)
        states = list(schedule.states)
        states[30] = replace(states[30], rest2_scale=window)
        target = tmp_path / "given.yaml" if given else leg_dir / "schedule.yaml"
        replace(schedule, states=states, rest2_scale=of_file).save(target, leg="complex")
        settings = {"file": str(target)} if given else {"mode": "reference_table"}
        cfg = _config(alchemy={"restraint_schedule": "staged", "torsion_softening": "rotatable"},
                      lambda_schedule=settings, sampling={"rest2": {"scale": run}})
        if not given:
            record_equilibration(leg_dir, cfg)
        written = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

        def check(cfg=cfg):
            if given:
                check_given_schedule(cfg, lig, "complex", 0, reschedule=True)
            else:
                check_leg_reuse(cfg, lig, "complex", 0, {"made_from": {}}, cfg.sampling.production("complex"))

        if refused:
            with pytest.raises(WorkflowError, match=r"(given|schedule)\.yaml.*" + refused):
                check()
        else:
            check()
        assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == written


def test_a_window_with_a_part_of_the_restraint_of_its_own_is_refused_on_the_path_of_the_first_versions(tmp_path):
    """Review of 97bd6a7: on the path `sequential` without softening the restraint is built whole, and a given file
    whose window of the restrain stage at lambda_restraints 0.2 had lambda_restraint_angles 0.1 passed the check before
    --reschedule, its ends being right; the energies of the window and its setting refused it when the run came to it.
    It is refused there, as is softened torsions on this path; the angles at 0.2, or not named, pass."""
    from dataclasses import replace

    from cufep.workflow import WorkflowError, check_given_schedule

    schedule = schedule_from_table(LegPath("complex"), rest2_scale=1.0)
    k = _restrained_window(schedule)
    given = tmp_path / "given.yaml"
    cfg = _config(lambda_schedule={"file": str(given)}, sampling={"rest2": {"scale": 1.0}})
    lig = tmp_path / "lig"
    distance = schedule.states[k].lambda_restraints
    for changed, refused in (({"lambda_restraint_angles": distance / 2}, "lambda_restraint_angles"),
                             ({"lambda_restraint_dihedrals": distance / 2}, "lambda_restraint_dihedrals"),
                             ({"lambda_torsions": 0.5}, "lambda_torsions"),
                             ({"lambda_restraint_angles": distance}, None), ({}, None)):
        states = list(schedule.states)
        states[k] = replace(states[k], **changed)
        replace(schedule, states=states).save(given, leg="complex")
        if refused:
            with pytest.raises(WorkflowError, match=rf"given\.yaml.*its state {k} \(ID {k}\) has {refused}"):
                check_given_schedule(cfg, lig, "complex", 0, reschedule=True)
        else:
            check_given_schedule(cfg, lig, "complex", 0, reschedule=True)
