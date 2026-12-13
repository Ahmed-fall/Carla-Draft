"""Bench2Drive Route Split Builder (Member 1).

Prepares the two official DriveSPLIT closed-loop CARLA evaluation splits:
  1. Dev10 (`configs/routes/dev10.xml`): 10 routes for fast debugging & screening.
  2. Stratified 44-route split (`configs/routes/stratified44.xml`): exactly 1 route
     per hazard skill across all 44 Bench2Drive interactive scenarios.

Also tags emergency-braking routes so Member 1 can report stopping distance
separately alongside DS, SR, RC, IS, and Comfortness.
"""

from __future__ import annotations

import copy
import json
import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

# Canonical 44 interactive hazard scenarios in Bench2Drive (220 routes = 44 scenarios x 5 routes).
BENCH2DRIVE_44_SCENARIOS: Tuple[str, ...] = (
    "Accident",
    "AccidentTwoWays",
    "BlockedIntersection",
    "ConstructionObstacle",
    "ConstructionObstacleTwoWays",
    "ControlLoss",
    "CrossingBicycleFlow",
    "DynamicObjectCrossing",
    "EnterActorFlow",
    "EnterActorFlowV2",
    "HardBreakRoute",
    "HazardAtSideLane",
    "HazardAtSideLaneTwoWays",
    "HighwayCutIn",
    "HighwayExit",
    "InterurbanActorFlow",
    "InterurbanAdvancedActorFlow",
    "InvadingTurn",
    "MergerIntoSlowTraffic",
    "MergerIntoSlowTrafficV2",
    "NonSignalizedJunctionLeftTurn",
    "NonSignalizedJunctionLeftTurnEnterFlow",
    "NonSignalizedJunctionRightTurn",
    "OppositeVehicleRunningRedLight",
    "OppositeVehicleTakingPriority",
    "ParkedObstacle",
    "ParkedObstacleTwoWays",
    "ParkingCrossingPedestrian",
    "ParkingCutIn",
    "ParkingExit",
    "PedestrianCrossing",
    "PriorityAtJunction",
    "RedLightWithoutLeadVehicle",
    "SignalizedJunctionLeftTurn",
    "SignalizedJunctionLeftTurnEnterFlow",
    "SignalizedJunctionRightTurn",
    "StaticCutIn",
    "VehicleOpensDoorTwoWays",
    "VehicleTurningRoute",
    "VehicleTurningRoutePedestrian",
    "YieldToEmergencyVehicle",
    "VanillaNonSignalizedTurn",
    "VanillaNonSignalizedTurnEncounterStopsign",
    "VanillaSignalizedTurnEncounterGreenLight",
)

# Subset of Bench2Drive scenarios primarily testing emergency braking & reaction lag.
EMERGENCY_BRAKE_SCENARIOS: Tuple[str, ...] = (
    "BlockedIntersection",
    "DynamicObjectCrossing",
    "HardBreakRoute",
    "OppositeVehicleRunningRedLight",
    "OppositeVehicleTakingPriority",
    "ParkingCrossingPedestrian",
    "PedestrianCrossing",
    "VehicleTurningRoutePedestrian",
)

# Default diverse 10-scenario Dev10 skill coverage if explicit Dev10 XML is not provided.
DEV10_DEFAULT_SCENARIOS: Tuple[str, ...] = (
    "HardBreakRoute",
    "DynamicObjectCrossing",
    "PedestrianCrossing",
    "HighwayCutIn",
    "MergerIntoSlowTraffic",
    "ConstructionObstacleTwoWays",
    "ParkedObstacleTwoWays",
    "OppositeVehicleRunningRedLight",
    "SignalizedJunctionLeftTurn",
    "YieldToEmergencyVehicle",
)


def _extract_route_scenario(route_elem: ET.Element) -> str:
    """Extract primary hazard scenario type from a CARLA/Bench2Drive `<route>` element."""
    scenarios_elem = route_elem.find("scenarios")
    if scenarios_elem is not None:
        for sc in scenarios_elem.findall("scenario"):
            sc_type = sc.attrib.get("type")
            if sc_type:
                return sc_type
    # Fallback to custom attribute if present
    return route_elem.attrib.get("scenario", "UnknownScenario")


def _write_routes_xml(routes: Sequence[ET.Element], output_path: Union[str, Path]) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("routes")
    for r in routes:
        root.append(copy.deepcopy(r))
    tree = ET.ElementTree(root)
    try:
        ET.indent(tree, space="  ")
    except AttributeError:  # Python < 3.9
        pass
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path


def _build_manifest(routes: Sequence[ET.Element], split_name: str, seed: int) -> Dict[str, object]:
    entries = []
    emergency_ids = []
    for r in routes:
        rid = str(r.attrib.get("id", ""))
        town = str(r.attrib.get("town", ""))
        scenario = _extract_route_scenario(r)
        is_eb = scenario in EMERGENCY_BRAKE_SCENARIOS
        if is_eb:
            emergency_ids.append(rid)
        entries.append(
            {
                "route_id": rid,
                "town": town,
                "scenario": scenario,
                "is_emergency_brake": is_eb,
            }
        )
    return {
        "split": split_name,
        "seed": seed,
        "num_routes": len(entries),
        "num_unique_scenarios": len({e["scenario"] for e in entries}),
        "emergency_brake_route_ids": emergency_ids,
        "routes": entries,
    }


def create_stratified44_split(
    source_xml: Union[str, Path],
    output_xml: Union[str, Path],
    *,
    seed: int = 42,
    manifest_path: Optional[Union[str, Path]] = None,
) -> Dict[str, object]:
    """Create the Stratified 44-route split (1 route per hazard skill) from Bench2Drive XML.

    Groups all routes in `source_xml` by their primary scenario type, then deterministically
    samples exactly 1 route per skill using `seed`.
    """
    tree = ET.parse(source_xml)
    root = tree.getroot()
    by_skill: Dict[str, List[ET.Element]] = defaultdict(list)
    for route in root.findall("route"):
        by_skill[_extract_route_scenario(route)].append(route)

    if not by_skill:
        raise ValueError(f"No <route> entries found in {source_xml}")

    rng = random.Random(seed)
    selected: List[ET.Element] = []
    for skill in sorted(by_skill.keys()):
        candidates = sorted(by_skill[skill], key=lambda el: str(el.attrib.get("id", "")))
        selected.append(rng.choice(candidates))

    selected.sort(key=lambda el: (int(el.attrib["id"]) if el.attrib.get("id", "").isdigit() else el.attrib.get("id", "")))
    _write_routes_xml(selected, output_xml)

    manifest = _build_manifest(selected, split_name="stratified44", seed=seed)
    mpath = Path(manifest_path) if manifest_path is not None else Path(output_xml).with_suffix(".json")
    mpath.parent.mkdir(parents=True, exist_ok=True)
    with mpath.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def create_dev10_split(
    source_xml: Union[str, Path],
    output_xml: Union[str, Path],
    *,
    route_ids: Optional[Sequence[str]] = None,
    seed: int = 42,
    manifest_path: Optional[Union[str, Path]] = None,
) -> Dict[str, object]:
    """Create the Dev10 split (10 routes) from Bench2Drive XML.

    If `route_ids` is provided, extracts those exact route IDs. Otherwise selects
    10 diverse hazard routes covering `DEV10_DEFAULT_SCENARIOS` (falling back to
    deterministic sampling across distinct skills if scenario names differ).
    """
    tree = ET.parse(source_xml)
    root = tree.getroot()
    all_routes = list(root.findall("route"))
    if len(all_routes) < 10:
        raise ValueError(f"Expected at least 10 routes in {source_xml}, found {len(all_routes)}")

    rng = random.Random(seed)
    selected: List[ET.Element] = []

    if route_ids is not None:
        id_set = {str(rid) for rid in route_ids}
        selected = [r for r in all_routes if str(r.attrib.get("id", "")) in id_set]
        if len(selected) != len(id_set):
            found = {str(r.attrib.get("id", "")) for r in selected}
            missing = sorted(id_set - found)
            raise ValueError(f"Requested Dev10 route_ids missing from XML: {missing}")
    else:
        by_skill: Dict[str, List[ET.Element]] = defaultdict(list)
        for route in all_routes:
            by_skill[_extract_route_scenario(route)].append(route)

        chosen_ids = set()
        for skill in DEV10_DEFAULT_SCENARIOS:
            if skill in by_skill:
                candidates = sorted(by_skill[skill], key=lambda el: str(el.attrib.get("id", "")))
                pick = rng.choice(candidates)
                selected.append(pick)
                chosen_ids.add(str(pick.attrib.get("id", "")))

        if len(selected) < 10:
            remaining_skills = [s for s in sorted(by_skill.keys()) if s not in DEV10_DEFAULT_SCENARIOS]
            rng.shuffle(remaining_skills)
            for skill in remaining_skills:
                if len(selected) >= 10:
                    break
                candidates = [
                    r for r in by_skill[skill] if str(r.attrib.get("id", "")) not in chosen_ids
                ]
                if candidates:
                    pick = rng.choice(candidates)
                    selected.append(pick)
                    chosen_ids.add(str(pick.attrib.get("id", "")))

    _write_routes_xml(selected[:10], output_xml)
    manifest = _build_manifest(selected[:10], split_name="dev10", seed=seed)
    mpath = Path(manifest_path) if manifest_path is not None else Path(output_xml).with_suffix(".json")
    mpath.parent.mkdir(parents=True, exist_ok=True)
    with mpath.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def generate_synthetic_bench2drive_xml(
    output_path: Union[str, Path],
    routes_per_skill: int = 5,
) -> Path:
    """Generate a synthetic 220-route (44 x 5) Bench2Drive XML fixture for offline testing."""
    towns = ("Town01", "Town02", "Town03", "Town04", "Town05", "Town10HD", "Town12")
    routes: List[ET.Element] = []
    rid = 0
    for s_idx, skill in enumerate(BENCH2DRIVE_44_SCENARIOS):
        for k in range(routes_per_skill):
            route = ET.Element(
                "route",
                attrib={
                    "id": str(rid),
                    "town": towns[(s_idx + k) % len(towns)],
                },
            )
            weathers = ET.SubElement(route, "weathers")
            ET.SubElement(weathers, "weather", attrib={"route_percentage": "0", "cloudiness": "10.0"})
            waypoints = ET.SubElement(route, "waypoints")
            ET.SubElement(waypoints, "position", attrib={"x": "0.0", "y": "0.0", "z": "0.0"})
            ET.SubElement(waypoints, "position", attrib={"x": "150.0", "y": "0.0", "z": "0.0"})
            scenarios = ET.SubElement(route, "scenarios")
            ET.SubElement(
                scenarios,
                "scenario",
                attrib={"name": f"{skill}_{k}", "type": skill},
            )
            routes.append(route)
            rid += 1
    return _write_routes_xml(routes, output_path)
