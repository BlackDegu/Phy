# noinspection SpellCheckingInspection
from __future__ import annotations

import math
import random
from typing import Dict, List

import geant4_pybind as g4


# ============================================================
# Detector and physics parameters (Tasks 4, 6, 11, 12)
# ============================================================
R_DET = 2.0 * g4.m           # detector sphere radius
N_PMTS = 100                 # number of PMTs
PMT_RADIUS = 0.08 * g4.m     # PMT radius (8 cm)
PMT_HALF_Z = 0.01 * g4.m     # PMT half thickness (1 cm)

SCINT_YIELD = 10000.0        # photons / MeV (SCINTILLATIONYIELD)
SCINT_TIME = 10.0 * g4.ns    # decay time (SCINTILLATIONTIMECONSTANT1)
RESOLUTION_SCALE = 1.0       # statistical fluctuations

RINDEX_VAL = 1.5             # refractive index
ABSLENGTH_VAL = 8.0 * g4.m   # attenuation length (Task 6 / 11)

ELECTRON_ENERGY = 2.0 * g4.MeV  # primary electron energy (Task 12)
A_PE = 0.2                   # mean PE per incident photon (Task 3)

N_EVENTS = 20                # number of events (each ~20000 photons)
SEED = 42


# ============================================================
# Poisson generator for photoelectrons
# ============================================================
def sample_poisson(lam: float, rng: random.Random) -> int:
    if lam <= 0.0:
        return 0
    if lam > 30.0:
        val = rng.gauss(lam, math.sqrt(lam))
        return max(0, int(round(val)))

    L = math.exp(-lam)
    k = 0
    p = 1.0
    while p > L:
        k += 1
        p *= rng.random()
    return k - 1


# ============================================================
# Geometry + material + scintillation properties
# ============================================================
class ScintillatorGeometry(g4.G4VUserDetectorConstruction):

    def __init__(self) -> None:
        super().__init__()
        self._rotations = []
        self._pmt_logic = None
        self._scint_logic = None
        self._world_logic = None

    def Construct(self) -> g4.G4VPhysicalVolume:
        nist = g4.G4NistManager.Instance()

        # --- World ---
        world_solid = g4.G4Box(
            "World", 5.0 * g4.m, 5.0 * g4.m, 5.0 * g4.m
        )
        world_mat = nist.FindOrBuildMaterial("G4_Galactic")
        world_logic = g4.G4LogicalVolume(world_solid, world_mat, "World")
        self._world_logic = world_logic

        world_phys = g4.G4PVPlacement(
            None,
            g4.G4ThreeVector(),
            world_logic,
            "World",
            None,
            False,
            0,
        )

        # --- Liquid scintillator C9H12, rho = 0.876 g/cm3 ---
        el_c = nist.FindOrBuildElement("C")
        el_h = nist.FindOrBuildElement("H")

        scint_mat = g4.G4Material(
            "LiquidScintillator", 0.876 * g4.g / g4.cm3, 2
        )
        scint_mat.AddElement(el_c, 9)
        scint_mat.AddElement(el_h, 12)

        # Energy grid 2-4 eV (101 point, step 0.02 eV)
        n_grid = 101
        e_min_ev = 2.0
        e_max_ev = 4.0
        energies = [
            (e_min_ev + i * (e_max_ev - e_min_ev) / (n_grid - 1)) * g4.eV
            for i in range(n_grid)
        ]

        # Constant optical properties (Task 11)
        rindex = [RINDEX_VAL] * n_grid
        abslength = [ABSLENGTH_VAL] * n_grid

        # Emission spectrum: Gaussian peaked at 3 eV (Task 12)
        e0_ev = 3.0
        sigma_ev = 0.3
        scint_spectrum = []
        for e in energies:
            e_ev = e / g4.eV
            val = math.exp(-0.5 * ((e_ev - e0_ev) / sigma_ev) ** 2)
            scint_spectrum.append(val)

        # Material Properties Table
        mpt = g4.G4MaterialPropertiesTable()

        # Optical properties
        mpt.AddProperty("RINDEX", energies, rindex)
        mpt.AddProperty("ABSLENGTH", energies, abslength)

        # Scintillation properties (Task 12)
        mpt.AddConstProperty("SCINTILLATIONYIELD", SCINT_YIELD / g4.MeV)
        mpt.AddConstProperty(
            "SCINTILLATIONTIMECONSTANT1", SCINT_TIME
        )
        mpt.AddConstProperty("RESOLUTIONSCALE", RESOLUTION_SCALE)
        mpt.AddProperty(
            "SCINTILLATIONCOMPONENT1", energies, scint_spectrum
        )

        scint_mat.SetMaterialPropertiesTable(mpt)

        # --- Scintillator sphere ---
        scint_solid = g4.G4Sphere(
            "ScintSphere",
            0.0,
            R_DET,
            0.0,
            2.0 * math.pi,
            0.0,
            math.pi,
        )
        scint_logic = g4.G4LogicalVolume(
            scint_solid, scint_mat, "ScintSphere"
        )
        self._scint_logic = scint_logic

        g4.G4PVPlacement(
            None,
            g4.G4ThreeVector(),
            scint_logic,
            "ScintSphere",
            world_logic,
            False,
            0,
        )

        # --- PMTs: glass cylinders on sphere surface ---
        glass_mat = nist.FindOrBuildMaterial("G4_Pyrex_Glass")

        pmt_solid = g4.G4Tubs(
            "PMT",
            0.0,
            PMT_RADIUS,
            PMT_HALF_Z,
            0.0,
            2.0 * math.pi,
        )
        pmt_logic = g4.G4LogicalVolume(pmt_solid, glass_mat, "PMT")
        self._pmt_logic = pmt_logic

        golden_angle = math.pi * (3.0 - math.sqrt(5.0))

        for i in range(N_PMTS):
            z = 1.0 - 2.0 * (i + 0.5) / N_PMTS
            r_xy = math.sqrt(max(0.0, 1.0 - z * z))
            theta = golden_angle * i

            x = r_xy * math.cos(theta)
            y = r_xy * math.sin(theta)

            unit = g4.G4ThreeVector(x, y, z)
            pos = unit * (R_DET - PMT_HALF_Z)

            rot = g4.G4RotationMatrix()
            rot.rotateUz(unit)
            self._rotations.append(rot)

            g4.G4PVPlacement(
                rot,
                pos,
                pmt_logic,
                "PMT",
                scint_logic,
                False,
                i,
            )

        return world_phys


# ============================================================
# Primary generator: 2 MeV electron
# ============================================================
class ElectronGenerator(g4.G4VUserPrimaryGeneratorAction):

    def __init__(self) -> None:
        super().__init__()
        self.rng = random.Random(SEED)
        self.gun = g4.G4ParticleGun(1)

        ptable = g4.G4ParticleTable.GetParticleTable()
        electron = ptable.FindParticle("e-")

        self.gun.SetParticleDefinition(electron)
        self.gun.SetParticleEnergy(ELECTRON_ENERGY)
        self.gun.SetParticlePosition(g4.G4ThreeVector(0.0, 0.0, 0.0))
        self.gun.SetParticleMomentumDirection(g4.G4ThreeVector(0.0, 0.0, 1.0))

    def GeneratePrimaries(self, event: g4.G4Event) -> None:
        # Single 2 MeV electron per event
        self.gun.GeneratePrimaryVertex(event)


# ============================================================
# Tracking action: count created scintillation photons
# ============================================================
class ScintillationCountingAction(g4.G4UserTrackingAction):

    def __init__(self) -> None:
        super().__init__()
        self.n_scint_photons = 0

    def reset(self) -> None:
        self.n_scint_photons = 0

    def PreUserTrackingAction(self, track: g4.G4Track) -> None:
        if track.GetDefinition().GetParticleName() == "opticalphoton":
            self.n_scint_photons += 1


# ============================================================
# Stepping action: PMT hits and StopAndKill
# ============================================================
class PMTSteppingAction(g4.G4UserSteppingAction):

    def __init__(self) -> None:
        super().__init__()
        self.hit_counts: Dict[int, int] = {}

    def reset(self) -> None:
        self.hit_counts.clear()

    def UserSteppingAction(self, step: g4.G4Step) -> None:
        trk = step.GetTrack()
        if trk.GetDefinition().GetParticleName() != "opticalphoton":
            return

        post_pv = step.GetPostStepPoint().GetPhysicalVolume()
        if post_pv is None or post_pv.GetName() != "PMT":
            return

        pre_pv = step.GetPreStepPoint().GetPhysicalVolume()
        if pre_pv is not None and pre_pv.GetName() == "PMT":
            return

        copy_no = post_pv.GetCopyNo()
        self.hit_counts[copy_no] = self.hit_counts.get(copy_no, 0) + 1

        # Photon absorbed by PMT
        trk.SetTrackStatus(g4.G4TrackStatus.fStopAndKill)


# ============================================================
# Event action: photoelectrons per event
# ============================================================
class DetectorEventAction(g4.G4UserEventAction):

    def __init__(
        self,
        stepping: PMTSteppingAction,
        tracking: ScintillationCountingAction,
    ) -> None:
        super().__init__()
        self.stepping = stepping
        self.tracking = tracking
        self.rng = random.Random(SEED + 1)

        self.charges: List[int] = []
        self.generated_photons: List[int] = []
        self.hit_photons_list: List[int] = []

    def BeginOfEventAction(self, event: g4.G4Event) -> None:
        self.stepping.reset()
        self.tracking.reset()

    def EndOfEventAction(self, event: g4.G4Event) -> None:
        total_pe = 0
        total_hit_photons = 0

        for pmt_id, n_hits in self.stepping.hit_counts.items():
            total_hit_photons += n_hits
            mean_pe = A_PE * n_hits
            total_pe += sample_poisson(mean_pe, self.rng)

        n_gen = self.tracking.n_scint_photons

        self.charges.append(total_pe)
        self.generated_photons.append(n_gen)
        self.hit_photons_list.append(total_hit_photons)

        event_id = event.GetEventID()
        if event_id % 5 == 0 or event_id == 0:
            print(
                f"Event {event_id:3d}: "
                f"N_scint={n_gen:6d}, "
                f"N_hit_PMT={total_hit_photons:4d}, "
                f"Q_PE={total_pe:4d}"
            )


# ============================================================
# Run action: summary & comparison
# ============================================================
class DetectorRunAction(g4.G4UserRunAction):

    def __init__(self, event_action: DetectorEventAction) -> None:
        super().__init__()
        self.event_action = event_action

    def GenerateRun(self) -> g4.G4Run:
        return g4.G4Run()

    def BeginOfRunAction(self, run: g4.G4Run) -> None:
        print(f"\n##### Starting Run #{run.GetRunID()} #####")
        print(
            f"Scintillator: Y={SCINT_YIELD:.0f}/MeV, "
            f"tau={SCINT_TIME / g4.ns:.0f} ns, "
            f"L_att={ABSLENGTH_VAL / g4.m:.0f} m, RINDEX={RINDEX_VAL}"
        )
        print(
            f"Primary: e-, E={ELECTRON_ENERGY / g4.MeV:.1f} MeV, "
            f"N_events={N_EVENTS}"
        )

    def EndOfRunAction(self, run: g4.G4Run) -> None:
        charges = self.event_action.charges
        gen_ph = self.event_action.generated_photons
        hit_ph = self.event_action.hit_photons_list

        if not charges:
            return

        def stats(arr: List[int]):
            n = len(arr)
            mean = sum(arr) / n
            var = sum((x - mean) ** 2 for x in arr) / max(1, n - 1)
            std = math.sqrt(var)
            rel = std / mean if mean > 0 else float("nan")
            return mean, std, rel

        mean_gen, std_gen, rel_gen = stats(gen_ph)
        mean_hit, std_hit, rel_hit = stats(hit_ph)
        mean_q, std_q, rel_q = stats(charges)

        # Theoretical estimates for E = 2 MeV, R = 2 m, L = 8 m
        p_hit = N_PMTS * (PMT_RADIUS ** 2) / (4.0 * R_DET ** 2)
        att_factor = math.exp(-R_DET / ABSLENGTH_VAL)
        expected_gen = SCINT_YIELD * (ELECTRON_ENERGY / g4.MeV)
        expected_hit = expected_gen * p_hit * att_factor
        expected_q = A_PE * expected_hit

        print("\n=== Run Summary ===")
        print(f"Events processed: {len(charges)}")
        print(f"Mean generated scintillation photons: {mean_gen:.1f} "
              f"(expected ~{expected_gen:.1f})")
        print(f"  std / mean = {rel_gen:.4f} "
              f"(expected Poisson ~{1.0 / math.sqrt(max(1.0, mean_gen)):.4f})")
        print(f"Mean photons hitting PMTs: {mean_hit:.1f} "
              f"(expected ~{expected_hit:.1f})")
        print(f"Mean collected charge Q: {mean_q:.2f} PE "
              f"(expected ~{expected_q:.2f})")
        print(f"  std Q = {std_q:.2f} PE, "
              f"relative width sigma/mean = {rel_q:.4f}")
        print(f"##### Finished Run #{run.GetRunID()} #####")


# ============================================================
# Main
# ============================================================
def main() -> None:
    g4.G4Random.setTheSeed(SEED)

    print("... creating run manager ...")
    mgr = g4.G4RunManager()

    print("... setting physics list ...")
    physics_list = g4.FTFP_BERT()
    physics_list.RegisterPhysics(g4.G4OpticalPhysics())

    # Optionally disable Cherenkov so only scintillation is counted
    try:
        opt_params = g4.G4OpticalParameters.Instance()
        opt_params.SetProcessActivation("Cerenkov", False)
    except Exception:
        pass

    mgr.SetUserInitialization(physics_list)

    print("... setting geometry ...")
    mgr.SetUserInitialization(ScintillatorGeometry())

    print("... setting primary generator ...")
    mgr.SetUserAction(ElectronGenerator())

    stepping = PMTSteppingAction()
    tracking = ScintillationCountingAction()
    event_action = DetectorEventAction(stepping, tracking)
    run_action = DetectorRunAction(event_action)

    mgr.SetUserAction(run_action)
    mgr.SetUserAction(event_action)
    mgr.SetUserAction(stepping)
    mgr.SetUserAction(tracking)

    print("... initializing ...")
    mgr.Initialize()

    print("... running ...")
    mgr.BeamOn(N_EVENTS)
    print("Done!")


if __name__ == "__main__":
    main()