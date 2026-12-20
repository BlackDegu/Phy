# noinspection SpellCheckingInspection
from __future__ import annotations

import math
import random
from typing import Dict

import geant4_pybind as g4


# ============================================================
# Model & detector parameters
# ============================================================
R_DET = 2.0 * g4.m          # detector sphere radius (Task 1/3-6)
N_PMTS = 100                # number of PMTs (Task 4)
PMT_RADIUS = 0.08 * g4.m    # PMT radius 8 cm
PMT_HALF_Z = 0.01 * g4.m    # PMT half-thickness 1 cm

Y_PHOTONS_PER_MEV = 10000.0 # Task 2/4
A_PE = 0.2                  # mean photoelectrons per incident photon (Task 3)

PHOTONS_PER_EVENT = 100     # isotropic 3 eV photons per event
N_EVENTS = 100              # total events (100 * 100 = 10^4 photons)

SEED = 42


# ============================================================
# Poisson generator (Task 3/5)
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


def random_isotropic_direction(rng: random.Random) -> g4.G4ThreeVector:
    """Isotropic unit vector on sphere."""
    cos_theta = rng.uniform(-1.0, 1.0)
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    phi = rng.uniform(0.0, 2.0 * math.pi)

    ux = sin_theta * math.cos(phi)
    uy = sin_theta * math.sin(phi)
    uz = cos_theta
    return g4.G4ThreeVector(ux, uy, uz)


# ============================================================
# Detector geometry (Task 1 + Task 11)
# ============================================================
class ScintillatorGeometry(g4.G4VUserDetectorConstruction):

    def __init__(self) -> None:
        super().__init__()
        # Keep references to avoid Python garbage collection of C++ objects
        self._rotations = []
        self._pmt_logic = None
        self._world_logic = None
        self._scint_logic = None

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

        # Optical properties for photon energies 2-4 eV
        energies = [2.0 * g4.eV, 4.0 * g4.eV]
        rindex = [1.5, 1.5]
        abslength = [8.0 * g4.m, 8.0 * g4.m]

        mpt = g4.G4MaterialPropertiesTable()
        mpt.AddProperty("RINDEX", energies, rindex)
        mpt.AddProperty("ABSLENGTH", energies, abslength)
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
# Primary generator: isotropic 3 eV optical photons
# ============================================================
class OpticalPhotonGenerator(g4.G4VUserPrimaryGeneratorAction):

    def __init__(self) -> None:
        super().__init__()
        self.rng = random.Random(SEED)
        self.gun = g4.G4ParticleGun(1)

        ptable = g4.G4ParticleTable.GetParticleTable()
        photon = ptable.FindParticle("opticalphoton")

        self.gun.SetParticleDefinition(photon)
        self.gun.SetParticleEnergy(3.0 * g4.eV)
        self.gun.SetParticlePosition(g4.G4ThreeVector(0.0, 0.0, 0.0))

    def GeneratePrimaries(self, event: g4.G4Event) -> None:
        # Generate PHOTONS_PER_EVENT isotropic optical photons
        # as separate vertices in the same event
        for _ in range(PHOTONS_PER_EVENT):
            direction = random_isotropic_direction(self.rng)
            self.gun.SetParticleMomentumDirection(direction)
            self.gun.GeneratePrimaryVertex(event)


# ============================================================
# Stepping action: count incident photons on PMTs and kill them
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
        if post_pv is None:
            return

        if post_pv.GetName() != "PMT":
            return

        pre_pv = step.GetPreStepPoint().GetPhysicalVolume()
        if pre_pv is not None and pre_pv.GetName() == "PMT":
            return  # already inside PMT

        copy_no = post_pv.GetCopyNo()
        self.hit_counts[copy_no] = self.hit_counts.get(copy_no, 0) + 1

        # Photon is absorbed on the PMT
        trk.SetTrackStatus(g4.G4TrackStatus.fStopAndKill)


# ============================================================
# Event action: Poisson photoelectrons per PMT & total charge
# ============================================================
class DetectorEventAction(g4.G4UserEventAction):

    def __init__(self, stepping: PMTSteppingAction) -> None:
        super().__init__()
        self.stepping = stepping
        self.rng = random.Random(SEED + 1)
        self.all_charges = []

    def BeginOfEventAction(self, event: g4.G4Event) -> None:
        self.stepping.reset()

    def EndOfEventAction(self, event: g4.G4Event) -> None:
        total_pe = 0
        for pmt_id, n_hits in self.stepping.hit_counts.items():
            mean_pe = A_PE * n_hits
            total_pe += sample_poisson(mean_pe, self.rng)

        self.all_charges.append(total_pe)

        event_id = event.GetEventID()
        if event_id % 10 == 0 or event_id == 0:
            print(
                f"Event {event_id:3d}: "
                f"PMTs hit = {len(self.stepping.hit_counts):2d}, "
                f"total PE = {total_pe:3d}"
            )


# ============================================================
# Run action: print run summary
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
            f"Detector: R={R_DET / g4.m:.1f} m, "
            f"N_PMT={N_PMTS}, r_PMT={PMT_RADIUS / g4.m:.2f} m, "
            f"L_att=8 m, RINDEX=1.5"
        )
        print(
            f"Generator: {PHOTONS_PER_EVENT} photons/event, "
            f"E=3 eV, isotropic"
        )

    def EndOfRunAction(self, run: g4.G4Run) -> None:
        charges = self.event_action.all_charges
        if not charges:
            return

        n = len(charges)
        mean_q = sum(charges) / n
        var_q = sum((x - mean_q) ** 2 for x in charges) / max(1, n - 1)
        std_q = math.sqrt(var_q)
        rel = std_q / mean_q if mean_q > 0 else float("nan")

        total_pe = sum(charges)

        print("\n=== Run Summary ===")
        print(f"Events processed: {n}")
        print(f"Total photons simulated: {n * PHOTONS_PER_EVENT}")
        print(f"Total photoelectrons: {total_pe}")
        print(f"Mean Q per event: {mean_q:.2f} PE")
        print(f"Std Q: {std_q:.2f} PE")
        print(f"Relative width sigma/mean: {rel:.4f}")
        print(f"##### Finished Run #{run.GetRunID()} #####")


# ============================================================
# Main
# ============================================================
def main() -> None:
    g4.G4Random.setTheSeed(SEED)

    print("... creating run manager ...")
    mgr = g4.G4RunManager()

    print("... setting physics list ...")
    # Optical physics + standard electromagnetic/hadronic physics
    physics_list = g4.FTFP_BERT()
    physics_list.RegisterPhysics(g4.G4OpticalPhysics())
    mgr.SetUserInitialization(physics_list)

    print("... setting geometry ...")
    mgr.SetUserInitialization(ScintillatorGeometry())

    print("... setting primary generator ...")
    mgr.SetUserAction(OpticalPhotonGenerator())

    # Actions must be set before Initialize() in standard Geant4
    stepping = PMTSteppingAction()
    event_action = DetectorEventAction(stepping)
    run_action = DetectorRunAction(event_action)

    mgr.SetUserAction(run_action)
    mgr.SetUserAction(event_action)
    mgr.SetUserAction(stepping)

    print("... initializing ...")
    mgr.Initialize()

    print("... running ...")
    mgr.BeamOn(N_EVENTS)
    print("Done!")


if __name__ == "__main__":
    main()