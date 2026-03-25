#!/usr/bin/env python3
"""
Boundary Condition Template Library
==================================
Predefined BC templates for common aircraft component types.
Provides parameterizable configurations with automatic matching.

Author: CAD BC Template Agent
Date: 2026-03-25
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
import json
import os


class AircraftComponent(Enum):
    """Aircraft component types for BC template matching"""
    WING_BOX = "wing_box"
    WING_SPAR = "wing_spar"
    WING_RIB = "wing_rib"
    FUSELAGE_SECTION = "fuselage_section"
    FUSELAGE_FRAME = "fuselage_frame"
    STABILIZER = "stabilizer"
    ENGINE_PYLON = "engine_pylon"
    LANDING_GEAR_BAY = "landing_gear_bay"
    FUEL_TANK = "fuel_tank"
    TURBINE_BLADE = "turbine_blade"
    TURBINE_VANE = "turbine_vane"
    COMPRESSOR_DISK = "compressor_disk"
    STRUCTURAL_JOINT = "structural_joint"
    FAIRING = "fairing"
    DOOR_FRAME = "door_frame"


@dataclass
class BCParameter:
    """Single BC parameter definition"""
    name: str
    value: Any
    unit: str = ""
    description: str = ""
    constraints: Optional[Dict[str, Any]] = None


@dataclass
class BCTemplate:
    """
    Boundary condition template for a specific component type.
    """
    name: str
    component_type: AircraftComponent
    description: str

    # BC definitions per region
    boundary_conditions: Dict[str, Dict[str, Any]]

    # Parameter ranges for this template
    parameter_ranges: Dict[str, Tuple[float, float]]

    # Default parameters
    default_parameters: Dict[str, Any]

    # Geometric applicability criteria
    applicability_criteria: Dict[str, Any]

    # Metadata
    author: str = "CAD System"
    version: str = "1.0"
    tags: List[str] = field(default_factory=list)


@dataclass
class MatchResult:
    """Result of template matching"""
    template: BCTemplate
    match_score: float  # 0-1 confidence of match
    matched_criteria: List[str]
    unmatched_criteria: List[str]
    suggested_parameters: Dict[str, Any]


class BCTemplateLibrary:
    """
    Library of predefined BC templates for aircraft components.
    Supports automatic matching based on geometry characteristics.
    """

    def __init__(self):
        self.templates: Dict[AircraftComponent, List[BCTemplate]] = {}
        self._load_standard_templates()

    def _load_standard_templates(self):
        """Load standard BC templates for aircraft components"""
        # Wing Box Template
        self.templates[AircraftComponent.WING_BOX] = [
            BCTemplate(
                name="Wing Box - Standard",
                component_type=AircraftComponent.WING_BOX,
                description="Standard wing box BC configuration for FEM analysis",
                boundary_conditions={
                    "root": {
                        "type": "fixed",
                        "description": "Root fixed boundary",
                        "constrained_dofs": ["tx", "ty", "tz", "rx", "ry", "rz"]
                    },
                    "spar_leading": {
                        "type": "symmetry",
                        "description": "Leading edge spar symmetry",
                        "symmetry_plane": "xz"
                    },
                    "spar_trailing": {
                        "type": "symmetry",
                        "description": "Trailing edge spar symmetry",
                        "symmetry_plane": "xz"
                    },
                    "skin": {
                        "type": "load",
                        "description": "Aerodynamic pressure distribution",
                        "load_type": "pressure",
                        "direction": "normal"
                    }
                },
                parameter_ranges={
                    "wing_span": (5.0, 40.0),  # meters
                    "thickness_ratio": (0.04, 0.15),
                    "spar_depth": (0.1, 0.5)  # meters
                },
                default_parameters={
                    "material": "Al-7075-T6",
                    "load_factor": 1.5,
                    "fuel_pressure": 35000.0  # Pa
                },
                applicability_criteria={
                    "aspect_ratio_range": (5.0, 12.0),
                    "taper_ratio_range": (0.3, 0.6),
                    "has_multiple_spars": True
                },
                tags=["wing", "primary_structure", "aeroelastic"]
            )
        ]

        # Wing Spar Template
        self.templates[AircraftComponent.WING_SPAR] = [
            BCTemplate(
                name="Wing Spar - Cantilever",
                component_type=AircraftComponent.WING_SPAR,
                description="Cantilever wing spar with root fixation",
                boundary_conditions={
                    "root": {
                        "type": "fixed",
                        "constrained_dofs": ["tx", "ty", "tz", "rx", "ry", "rz"]
                    },
                    "spanwise": {
                        "type": "free",
                        "description": "Free to expand spanwise"
                    },
                    "web": {
                        "type": "contact",
                        "description": "Web-skin contact",
                        "friction": 0.3
                    }
                },
                parameter_ranges={
                    "spar_height": (0.1, 0.8),
                    "flange_width": (0.02, 0.1),
                    "web_thickness": (0.002, 0.01)
                },
                default_parameters={
                    "allow_stress_redistribution": True,
                    "buckling_constraint": "active"
                },
                applicability_criteria={
                    "is_I_section": True,
                    "has_taper": False
                },
                tags=["wing", "spar", "beam"]
            )
        ]

        # Wing Rib Template
        self.templates[AircraftComponent.WING_RIB] = [
            BCTemplate(
                name="Wing Rib - Standard",
                component_type=AircraftComponent.WING_RIB,
                description="Standard wing rib BC with perimeter constraint",
                boundary_conditions={
                    "perimeter": {
                        "type": "fixed",
                        "description": "Rib perimeter fixed to skin/spars",
                        "constrained_dofs": ["tx", "ty", "tz"]
                    },
                    "lightening_holes": {
                        "type": "free",
                        "description": "Internal cutouts free surface"
                    },
                    "spar_connections": {
                        "type": "contact",
                        "description": "Rib-spar shear connections"
                    }
                },
                parameter_ranges={
                    "rib_height": (0.3, 2.0),
                    "pitch": (0.3, 1.5),
                    "thickness": (0.001, 0.005)
                },
                default_parameters={
                    "rivet_pattern": "standard",
                    "fastener_spacing": 0.025
                },
                applicability_criteria={
                    "has_perimeter_beads": True,
                    "is_aluminum_construction": True
                },
                tags=["wing", "rib", "primary_structure"]
            )
        ]

        # Fuselage Section Template
        self.templates[AircraftComponent.FUSELAGE_SECTION] = [
            BCTemplate(
                name="Fuselage Section - Pressurized",
                component_type=AircraftComponent.FUSELAGE_SECTION,
                description="Fuselage section with internal pressure and floor constraints",
                boundary_conditions={
                    "skin": {
                        "type": "load",
                        "description": "Internal pressure",
                        "load_type": "pressure",
                        "magnitude": 70000.0  # Pa (differential)
                    },
                    "floor_beam": {
                        "type": "symmetry",
                        "description": "Floor beam symmetry"
                    },
                    "frame": {
                        "type": "fixed",
                        "description": "Frame-ring constraint"
                    },
                    "longeron": {
                        "type": "beam",
                        "description": "Longeron axial constraint"
                    }
                },
                parameter_ranges={
                    "diameter": (1.0, 6.0),
                    "length": (2.0, 10.0),
                    "skin_thickness": (0.001, 0.005)
                },
                default_parameters={
                    "pressure_differential": 70000.0,
                    "cabin_altitude": 8000.0,  # meters
                    "safety_factor": 1.5
                },
                applicability_criteria={
                    "is_cylindrical": True,
                    "has_frames": True,
                    "is_pressurized": True
                },
                tags=["fuselage", "pressurized", "primary_structure"]
            ),
            BCTemplate(
                name="Fuselage Section - Unpressurized",
                component_type=AircraftComponent.FUSELAGE_SECTION,
                description="Non-pressurized fuselage section",
                boundary_conditions={
                    "skin": {
                        "type": "load",
                        "description": "Aerodynamic load"
                    },
                    "bulkhead": {
                        "type": "fixed",
                        "description": "End bulkhead constraint"
                    }
                },
                parameter_ranges={
                    "diameter": (0.5, 5.0),
                    "length": (1.0, 8.0)
                },
                default_parameters={
                    "load_factor": 1.0
                },
                applicability_criteria={
                    "is_cylindrical": True,
                    "is_pressurized": False
                },
                tags=["fuselage", "unpressurized"]
            )
        ]

        # Turbine Blade Template
        self.templates[AircraftComponent.TURBINE_BLADE] = [
            BCTemplate(
                name="Turbine Blade - Rotation",
                component_type=AircraftComponent.TURBINE_BLADE,
                description="Turbine blade with rotational BC and thermal loads",
                boundary_conditions={
                    "root": {
                        "type": "fixed",
                        "description": "Blade root fixed in dovetail",
                        "constrained_dofs": ["tx", "ty", "tz"]
                    },
                    "shroud": {
                        "type": "contact",
                        "description": "Inter-blade shroud contact",
                        "friction": 0.2
                    },
                    "tip": {
                        "type": "free",
                        "description": "Tip free surface"
                    }
                },
                parameter_ranges={
                    "blade_height": (0.02, 0.2),
                    "chord_length": (0.01, 0.1),
                    "tip_speed": (300.0, 600.0)  # m/s
                },
                default_parameters={
                    "rotational_speed": 10000.0,  # RPM
                    "inlet_temperature": 1500.0,  # K
                    "cooling_hole_pressure": 40000.0  # Pa
                },
                applicability_criteria={
                    "is_airsystem": True,
                    "has_cooling_holes": True,
                    "is_rotating": True
                },
                tags=["turbine", "rotating", "thermal"]
            )
        ]

        # Structural Joint Template
        self.templates[AircraftComponent.STRUCTURAL_JOINT] = [
            BCTemplate(
                name="Bolted Joint - Single Shear",
                component_type=AircraftComponent.STRUCTURAL_JOINT,
                description="Bolted structural joint in single shear",
                boundary_conditions={
                    "member_a": {
                        "type": "fixed",
                        "description": "First member fixed"
                    },
                    "member_b": {
                        "type": "load",
                        "description": "Second member loaded",
                        "load_type": "force",
                        "direction": "shear"
                    },
                    "fastener": {
                        "type": "contact",
                        "description": "Bolt-hole contact",
                        "friction": 0.3
                    }
                },
                parameter_ranges={
                    "bolt_diameter": (0.006, 0.025),
                    "plate_thickness": (0.003, 0.02),
                    "edge_distance": (2.0, 4.0)  # x bolt_diameter
                },
                default_parameters={
                    "bolt_preload": 50000.0,  # N
                    "safety_factor": 2.0,
                    "joint_efficiency": 0.85
                },
                applicability_criteria={
                    "fastener_type": "bolted",
                    "shear_plane_count": 1
                },
                tags=["joint", "fastened", "shear"]
            ),
            BCTemplate(
                name="Bolted Joint - Double Shear",
                component_type=AircraftComponent.STRUCTURAL_JOINT,
                description="Bolted structural joint in double shear",
                boundary_conditions={
                    "member_a": {
                        "type": "fixed",
                        "description": "Outer member fixed"
                    },
                    "member_b": {
                        "type": "load",
                        "description": "Center member loaded"
                    },
                    "fastener": {
                        "type": "contact",
                        "description": "Bolt-hole contact (double shear)",
                        "friction": 0.25
                    }
                },
                parameter_ranges={
                    "bolt_diameter": (0.008, 0.032),
                    "plate_thickness": (0.004, 0.025)
                },
                default_parameters={
                    "bolt_preload": 75000.0,
                    "shear_capacity": 150000.0
                },
                applicability_criteria={
                    "fastener_type": "bolted",
                    "shear_plane_count": 2
                },
                tags=["joint", "fastened", "double_shear"]
            )
        ]

        # Engine Pylon Template
        self.templates[AircraftComponent.ENGINE_PYLON] = [
            BCTemplate(
                name="Engine Pylon - Typical",
                component_type=AircraftComponent.ENGINE_PYLON,
                description="Typical engine pylon BC for thrust and weight loads",
                boundary_conditions={
                    "wing_attachment": {
                        "type": "fixed",
                        "description": "Wing pylon attachment",
                        "constrained_dofs": ["tx", "ty", "tz", "rx", "ry", "rz"]
                    },
                    "engine_attachment": {
                        "type": "load",
                        "description": "Engine mass and thrust loads",
                        "load_type": "force_moment"
                    },
                    "strut": {
                        "type": "beam",
                        "description": "Strut modeled as beam element"
                    }
                },
                parameter_ranges={
                    "pylon_length": (1.0, 4.0),
                    "thrust_rating": (50000.0, 500000.0),  # N
                    "engine_mass": (500.0, 8000.0)  # kg
                },
                default_parameters={
                    "thrust_limit": 250000.0,
                    "mass_margin": 0.1,
                    "flutter_clearance": 0.05
                },
                applicability_criteria={
                    "is_pylon": True,
                    "has_strut": True
                },
                tags=["pylon", "engine_mount", "thrust"]
            )
        ]

        # Landing Gear Bay Template
        self.templates[AircraftComponent.LANDING_GEAR_BAY] = [
            BCTemplate(
                name="Landing Gear Bay - Standard",
                component_type=AircraftComponent.LANDING_GEAR_BAY,
                description="Landing gear bay with reinforced cutout",
                boundary_conditions={
                    "skin": {
                        "type": "fixed",
                        "description": "Skin panel fixed at cutout"
                    },
                    "reinforcement": {
                        "type": "fixed",
                        "description": "Reinforcement frame"
                    },
                    "door_hinge": {
                        "type": "contact",
                        "description": "Door hinge connection"
                    },
                    "support_strut": {
                        "type": "load",
                        "description": "Gear reaction loads"
                    }
                },
                parameter_ranges={
                    "bay_length": (1.5, 5.0),
                    "bay_width": (0.8, 2.5),
                    "cutout_area": (0.5, 3.0)  # m^2
                },
                default_parameters={
                    "gear_load_factor": 2.5,
                    "door_mechanism_preload": 500.0
                },
                applicability_criteria={
                    "is_cutout": True,
                    "has_reinforcement": True,
                    "has_door": True
                },
                tags=["landing_gear", "cutout", "reinforced"]
            )
        ]

        # Fuel Tank Template
        self.templates[AircraftComponent.FUEL_TANK] = [
            BCTemplate(
                name="Fuel Tank - Integral",
                component_type=AircraftComponent.FUEL_TANK,
                description="Integral fuel tank with internal pressure",
                boundary_conditions={
                    "walls": {
                        "type": "load",
                        "description": "Fuel pressure on walls",
                        "load_type": "pressure",
                        "magnitude_variable": "fuel_head_pressure"
                    },
                    "structural_integration": {
                        "type": "symmetry",
                        "description": "Tank-skin structural continuity"
                    },
                    "baffle": {
                        "type": "contact",
                        "description": "Baffle-wall contact"
                    }
                },
                parameter_ranges={
                    "tank_volume": (500.0, 30000.0),  # liters
                    "operating_pressure": (30000.0, 50000.0),  # Pa
                    "ullage": (0.02, 0.05)  # fraction
                },
                default_parameters={
                    "fuel_density": 800.0,  # kg/m^3
                    "max_operating_temp": 320.0,  # K
                    "seal_pressure": 45000.0
                },
                applicability_criteria={
                    "is_fuel_tank": True,
                    "is_integral": True,
                    "has_sealant": True
                },
                tags=["fuel", "pressure", "wet_structure"]
            )
        ]

        # Add templates for remaining components with defaults
        remaining_components = [
            AircraftComponent.FUSELAGE_FRAME,
            AircraftComponent.STABILIZER,
            AircraftComponent.TURBINE_VANE,
            AircraftComponent.COMPRESSOR_DISK,
            AircraftComponent.FAIRING,
            AircraftComponent.DOOR_FRAME
        ]

        for comp in remaining_components:
            self.templates[comp] = [self._create_default_template(comp)]

    def _create_default_template(self, component: AircraftComponent) -> BCTemplate:
        """Create a default template for components without specific templates"""
        return BCTemplate(
            name=f"{component.value.replace('_', ' ').title()} - Default",
            component_type=component,
            description=f"Default BC template for {component.value}",
            boundary_conditions={
                "primary": {
                    "type": "fixed",
                    "description": "Primary boundary"
                },
                "secondary": {
                    "type": "free",
                    "description": "Secondary surface"
                }
            },
            parameter_ranges={},
            default_parameters={},
            applicability_criteria={},
            tags=["default", component.value]
        )

    def get_templates(self, component_type: AircraftComponent) -> List[BCTemplate]:
        """Get all templates for a component type"""
        return self.templates.get(component_type, [])

    def get_template_names(self, component_type: AircraftComponent) -> List[str]:
        """Get template names for a component type"""
        return [t.name for t in self.get_templates(component_type)]

    def find_matching_templates(
        self,
        geometry_characteristics: Dict[str, Any]
    ) -> List[MatchResult]:
        """
        Find templates matching given geometry characteristics.

        Args:
            geometry_characteristics: Dictionary of geometric properties:
                - aspect_ratio
                - thickness_ratio
                - is_cylindrical
                - is_pressurized
                - is_rotating
                - has_spars
                - has_frames
                - has_cutout
                - is_fuel_tank
                - etc.

        Returns:
            List of MatchResult sorted by match score
        """
        results = []

        for component_type, templates in self.templates.items():
            for template in templates:
                match_result = self._evaluate_match(template, geometry_characteristics)
                if match_result.match_score > 0.3:
                    results.append(match_result)

        # Sort by match score
        results.sort(key=lambda x: x.match_score, reverse=True)
        return results

    def _evaluate_match(
        self,
        template: BCTemplate,
        characteristics: Dict[str, Any]
    ) -> MatchResult:
        """Evaluate how well a template matches given characteristics"""
        matched = []
        unmatched = []
        score = 0.0
        total_weight = 0.0

        criteria = template.applicability_criteria

        # Define weights for different criteria
        weight_map = {
            "aspect_ratio_range": 1.5,
            "taper_ratio_range": 1.0,
            "is_cylindrical": 2.0,
            "is_pressurized": 1.5,
            "is_rotating": 1.5,
            "has_spars": 1.0,
            "has_frames": 1.0,
            "has_cutout": 1.0,
            "is_fuel_tank": 1.5,
            "is_airsystem": 1.0,
            "has_cooling_holes": 0.5
        }

        for key, expected_value in criteria.items():
            if key not in characteristics:
                unmatched.append(key)
                continue

            actual_value = characteristics[key]
            weight = weight_map.get(key, 1.0)

            if isinstance(expected_value, (list, tuple)) and isinstance(actual_value, (int, float)):
                # Range check
                if expected_value[0] <= actual_value <= expected_value[1]:
                    matched.append(key)
                    score += weight
                else:
                    unmatched.append(key)
                    # Partial score based on distance to range
                    dist_to_range = min(
                        abs(actual_value - expected_value[0]),
                        abs(actual_value - expected_value[1])
                    )
                    score += max(0, weight - dist_to_range * weight * 0.1)
            elif expected_value == actual_value or expected_value == True:
                matched.append(key)
                score += weight
            else:
                unmatched.append(key)

            total_weight += weight

        # Normalize score
        if total_weight > 0:
            normalized_score = score / total_weight
        else:
            normalized_score = 0.5  # Default if no criteria

        # Get suggested parameters from template
        suggested = template.default_parameters.copy()

        # Adjust parameters based on geometry characteristics
        if "wing_span" in characteristics:
            span = characteristics["wing_span"]
            suggested["bending_moment_at_root"] = span * 10000  # Simplified

        if "thickness_ratio" in characteristics:
            suggested["skin_thickness_estimate"] = characteristics["thickness_ratio"] * 0.1

        return MatchResult(
            template=template,
            match_score=normalized_score,
            matched_criteria=matched,
            unmatched_criteria=unmatched,
            suggested_parameters=suggested
        )

    def match_and_select(
        self,
        geometry_characteristics: Dict[str, Any]
    ) -> Tuple[Optional[BCTemplate], Dict[str, Any]]:
        """
        Match characteristics and return best template with parameters.

        Args:
            geometry_characteristics: Geometry characteristics

        Returns:
            Tuple of (best template, suggested parameters)
        """
        matches = self.find_matching_templates(geometry_characteristics)

        if not matches or matches[0].match_score < 0.4:
            return None, {}

        best_match = matches[0]
        return best_match.template, best_match.suggested_parameters

    def export_to_json(self, filepath: str):
        """Export template library to JSON"""
        data = {}
        for component, templates in self.templates.items():
            data[component.value] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "boundary_conditions": t.boundary_conditions,
                    "parameter_ranges": {k: list(v) for k, v in t.parameter_ranges.items()},
                    "default_parameters": t.default_parameters,
                    "applicability_criteria": t.applicability_criteria,
                    "tags": t.tags
                }
                for t in templates
            ]

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"Exported {len(data)} component types to {filepath}")

    @classmethod
    def load_from_json(cls, filepath: str) -> 'BCTemplateLibrary':
        """Load template library from JSON"""
        library = cls()

        with open(filepath, 'r') as f:
            data = json.load(f)

        # Rebuild would require full template reconstruction
        # This is a placeholder for serialization support
        return library


def create_geometry_characteristics_from_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    component_hints: Dict[str, Any] = None
) -> Dict[str, Any]:
    """
    Extract geometry characteristics from mesh for template matching.

    Args:
        vertices: Mesh vertices
        faces: Mesh faces
        component_hints: Optional hints about component type

    Returns:
        Dictionary of geometry characteristics
    """
    if len(vertices) == 0:
        return {}

    # Compute bounding box
    bbox_min = np.min(vertices, axis=0)
    bbox_max = np.max(vertices, axis=0)
    bbox_size = bbox_max - bbox_min

    # Compute volume (approximate)
    volume = np.prod(bbox_size)

    # Compute surface area
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    edges1 = v1 - v0
    edges2 = v2 - v0
    cross = np.cross(edges1, edges2)
    surface_area = 0.5 * np.sum(np.linalg.norm(cross, axis=1))

    # Aspect ratio
    aspect_ratio = np.max(bbox_size) / (np.min(bbox_size) + 1e-10)

    # Thickness ratio
    thickness_ratio = np.min(bbox_size) / (np.max(bbox_size) + 1e-10)

    # Determine if cylindrical (check if one dimension dominates)
    max_dim_idx = np.argmax(bbox_size)
    other_dims = [bbox_size[i] for i in range(3) if i != max_dim_idx]
    is_cylindrical = (other_dims[0] / (other_dims[1] + 1e-10) > 0.8 and
                      other_dims[1] / (other_dims[0] + 1e-10) > 0.8)

    # Determine if has internal cavity (volume/surface ratio)
    cavity_ratio = volume / (surface_area + 1e-10)
    has_internal_features = cavity_ratio > 0.05

    # Centroid location
    centroid = np.mean(vertices, axis=0)

    characteristics = {
        "bounding_box_size": bbox_size.tolist(),
        "volume": float(volume),
        "surface_area": float(surface_area),
        "aspect_ratio": float(aspect_ratio),
        "thickness_ratio": float(thickness_ratio),
        "is_cylindrical": bool(is_cylindrical),
        "has_internal_features": has_internal_features,
        "centroid": centroid.tolist(),
        "num_vertices": len(vertices),
        "num_faces": len(faces)
    }

    # Apply component hints if provided
    if component_hints:
        characteristics.update(component_hints)

    return characteristics


def test_template_library():
    """Test the BC template library"""
    print("Testing BC Template Library...")

    library = BCTemplateLibrary()

    # List all component types
    print("\nComponent types with templates:")
    for comp in AircraftComponent:
        templates = library.get_templates(comp)
        print(f"  {comp.value}: {len(templates)} template(s)")

    # Test template matching with synthetic characteristics
    test_characteristics = {
        "aspect_ratio": 8.5,
        "taper_ratio": 0.4,
        "thickness_ratio": 0.08,
        "is_cylindrical": False,
        "is_pressurized": False,
        "is_rotating": False,
        "has_spars": True,
        "has_multiple_spars": True
    }

    print("\nSearching for matching templates...")
    matches = library.find_matching_templates(test_characteristics)

    print(f"Found {len(matches)} matching templates:")
    for match in matches[:5]:
        print(f"  [{match.match_score:.1%}] {match.template.name}")
        print(f"    Matched: {match.matched_criteria}")
        print(f"    Unmatched: {match.unmatched_criteria}")

    # Test geometry characteristics extraction
    print("\nTesting geometry characteristics extraction...")

    # Create synthetic wing-like mesh
    vertices = np.array([
        [0, 0, 0], [5, 0, 0], [5, 1, 0], [0, 1, 0],
        [0, 0, 0.1], [5, 0, 0.1], [5, 1, 0.1], [0, 1, 0.1]
    ])
    faces = np.array([
        [0, 1, 2], [0, 2, 3],  # bottom
        [4, 6, 5], [4, 7, 6],  # top
        [0, 4, 5], [0, 5, 1],  # front
        [2, 6, 7], [2, 7, 3],  # back
    ])

    geom_chars = create_geometry_characteristics_from_mesh(vertices, faces)
    print(f"Extracted characteristics: {geom_chars}")

    # Export test
    print("\nTesting JSON export...")
    library.export_to_json("/tmp/bc_templates_export.json")

    print("\n✓ BC Template Library test complete")


if __name__ == "__main__":
    test_template_library()
