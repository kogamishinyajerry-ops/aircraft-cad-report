#!/usr/bin/env python3
"""
Rules Engine for CAD Recognition
=================================
YAML-based rule engine for CAD component recognition with hot reload support.

Features:
- YAML configuration for recognition rules
- Hot update without restart
- Priority-based conflict resolution
- Condition-action pattern

Author: CAD Recognition Agent
Date: 2026-03-25
"""

import yaml
import os
import time
from typing import Dict, List, Tuple, Optional, Any, Set, Callable
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
import threading
import warnings
import re

warnings.filterwarnings('ignore')


class RulePriority(Enum):
    """Rule priority levels (higher = more important)"""
    LOWEST = 0
    LOW = 25
    NORMAL = 50
    HIGH = 75
    CRITICAL = 100
    OVERRIDE = 1000  # Cannot be overridden by other rules


class RuleConditionType(Enum):
    """Types of conditions that can be checked"""
    GEOMETRIC = auto()
    TOPOLOGICAL = auto()
    CONTEXTUAL = auto()
    NAMED_PATTERN = auto()
    COMPOSITE = auto()


@dataclass
class RuleCondition:
    """A single condition in a rule"""
    feature: str  # e.g., 'volume', 'aspect_ratio', 'position_z'
    operator: str  # e.g., '>', '<', '==', 'between', 'contains'
    value: Any
    secondary_value: Any = None  # For 'between' operator

    def evaluate(self, features: Dict[str, Any]) -> bool:
        """
        Evaluate this condition against feature dictionary.

        Args:
            features: Dictionary of feature name -> value

        Returns:
            True if condition is satisfied
        """
        if self.feature not in features:
            return False

        feature_value = features[self.feature]

        if self.operator == '==':
            return feature_value == self.value
        elif self.operator == '!=':
            return feature_value != self.value
        elif self.operator == '>':
            return feature_value > self.value
        elif self.operator == '>=':
            return feature_value >= self.value
        elif self.operator == '<':
            return feature_value < self.value
        elif self.operator == '<=':
            return feature_value <= self.value
        elif self.operator == 'between':
            return self.value <= feature_value <= self.secondary_value
        elif self.operator == 'contains':
            return self.value in str(feature_value)
        elif self.operator == 'startswith':
            return str(feature_value).startswith(self.value)
        elif self.operator == 'endswith':
            return str(feature_value).endswith(self.value)
        elif self.operator == 'regex':
            return bool(re.match(self.value, str(feature_value)))
        elif self.operator == 'in':
            return feature_value in self.value
        elif self.operator == 'exists':
            return True  # Feature exists
        else:
            warnings.warn(f"Unknown operator: {self.operator}")
            return False


@dataclass
class RuleConditionGroup:
    """Group of conditions with logical operator"""
    conditions: List[RuleCondition]
    logical_op: str = 'AND'  # 'AND' or 'OR'

    def evaluate(self, features: Dict[str, Any]) -> bool:
        """Evaluate all conditions in group"""
        if self.logical_op == 'AND':
            return all(c.evaluate(features) for c in self.conditions)
        elif self.logical_op == 'OR':
            return any(c.evaluate(features) for c in self.conditions)
        else:
            return False


@dataclass
class RecognitionRule:
    """
    A recognition rule for CAD components.

    Rules consist of:
    - Conditions that must be satisfied
    - A target component type
    - Priority (for conflict resolution)
    - Confidence modifier
    """
    name: str
    component_type: str  # ComponentType value as string
    conditions: List[RuleConditionGroup]
    priority: RulePriority
    confidence_boost: float = 0.0  # Add to ML confidence if rule matches
    description: str = ""
    enabled: bool = True
    tags: Set[str] = field(default_factory=set)

    def matches(self, features: Dict[str, Any]) -> bool:
        """
        Check if this rule matches the given features.

        Args:
            features: Dictionary of features

        Returns:
            True if all condition groups are satisfied
        """
        if not self.enabled:
            return False

        # All condition groups must match (implicit AND between groups)
        return all(group.evaluate(features) for group in self.conditions)


@dataclass
class RuleConflict:
    """Represents a conflict between rules"""
    rule_a: RecognitionRule
    rule_b: RecognitionRule
    resolution: str  # How it was resolved
    winner: RecognitionRule


class RulesEngine:
    """
    YAML-based rules engine with hot reload.

    Features:
    - Load rules from YAML files
    - Hot reload when files change
    - Priority-based conflict resolution
    - Integration with ML classifier
    """

    DEFAULT_CONFIG_PATH = "config/recognition_rules.yaml"

    def __init__(
        self,
        config_path: Optional[str] = None,
        auto_reload: bool = True,
        reload_interval: float = 5.0
    ):
        """
        Initialize rules engine.

        Args:
            config_path: Path to YAML configuration file
            auto_reload: Whether to watch for file changes
            reload_interval: Check for changes every N seconds
        """
        self.config_path = config_path or self.DEFAULT_CONFIG_PATH
        self.auto_reload = auto_reload
        self.reload_interval = reload_interval

        self.rules: List[RecognitionRule] = []
        self.conflicts: List[RuleConflict] = []

        # File monitoring
        self._last_modified: float = 0
        self._watch_thread: Optional[threading.Thread] = None
        self._stop_watch: bool = False

        # Load initial rules
        if os.path.exists(self.config_path):
            self.load_rules(self.config_path)
            if auto_reload:
                self._start_watching()
        else:
            # Load default rules
            self._load_default_rules()

    def _load_default_rules(self):
        """Load default recognition rules"""
        self.rules = [
            # Wing skin rules
            RecognitionRule(
                name="wing_skin_large_curved",
                component_type="wing_skin",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('surface_area', '>', 50),
                        RuleCondition('compactness', '<', 0.1),
                        RuleCondition('sphericity', '<', 0.3),
                    ])
                ],
                priority=RulePriority.HIGH,
                confidence_boost=0.15,
                description="Large curved surface with low sphericity = wing skin",
                tags={"wing", "skin", "aerodynamic"}
            ),
            RecognitionRule(
                name="wing_skin_thin",
                component_type="wing_skin",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('aspect_ratio_LW', '>', 3.0),
                        RuleCondition('volume', '<', 100),
                    ])
                ],
                priority=RulePriority.NORMAL,
                confidence_boost=0.1,
                tags={"wing", "skin"}
            ),

            # Wing rib rules
            RecognitionRule(
                name="wing_rib_ribbon_shape",
                component_type="wing_rib",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('aspect_ratio_LW', 'between', (1.5, 5.0)),
                        RuleCondition('aspect_ratio_WH', '<', 2.0),
                        RuleCondition('mean_curvature', '>', 0.03),
                    ])
                ],
                priority=RulePriority.HIGH,
                confidence_boost=0.2,
                description="Ribbon-like shape with moderate curvature",
                tags={"wing", "rib", "structure"}
            ),
            RecognitionRule(
                name="wing_rib_perforated",
                component_type="wing_rib",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('euler_characteristic', '>', 2),
                        RuleCondition('genus', '>', 0),
                        RuleCondition('surface_area', 'between', (10, 100)),
                    ])
                ],
                priority=RulePriority.NORMAL,
                confidence_boost=0.1,
                tags={"wing", "rib", "perforated"}
            ),

            # Wing spar rules
            RecognitionRule(
                name="wing_spar_long_thin",
                component_type="wing_spar",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('aspect_ratio_LW', '>', 5.0),
                        RuleCondition('aspect_ratio_WH', '<', 1.0),
                        RuleCondition('compactness', '<', 0.05),
                    ])
                ],
                priority=RulePriority.HIGH,
                confidence_boost=0.15,
                description="Long thin structural member",
                tags={"wing", "spar", "structure"}
            ),

            # Stringer rules
            RecognitionRule(
                name="stringer_very_long",
                component_type="stringer",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('aspect_ratio_LW', '>', 10.0),
                        RuleCondition('volume', '<', 5),
                        RuleCondition('sphericity', '>', 0.3),
                    ])
                ],
                priority=RulePriority.HIGH,
                confidence_boost=0.2,
                description="Very long thin member = stringer",
                tags={"stringer", "structure", "longitudinal"}
            ),

            # Bulkhead rules
            RecognitionRule(
                name="bulkhead_circular",
                component_type="fuselage_bulkhead",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('aspect_ratio_LW', 'between', (0.8, 1.2)),
                        RuleCondition('aspect_ratio_WH', 'between', (0.8, 1.2)),
                        RuleCondition('genus', '>', 0),
                    ])
                ],
                priority=RulePriority.NORMAL,
                confidence_boost=0.15,
                description="Circular or near-circular frame",
                tags={"fuselage", "bulkhead", "frame", "circular"}
            ),
            RecognitionRule(
                name="bulkhead_structural",
                component_type="fuselage_bulkhead",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('euler_characteristic', '>', 4),
                        RuleCondition('num_boundaries', '==', 0),
                        RuleCondition('surface_area', '>', 30),
                    ])
                ],
                priority=RulePriority.NORMAL,
                confidence_boost=0.1,
                tags={"fuselage", "bulkhead", "structural"}
            ),

            # Door rules
            RecognitionRule(
                name="door_panel",
                component_type="door",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('aspect_ratio_LW', 'between', (0.5, 2.0)),
                        RuleCondition('aspect_ratio_WH', '>', 1.5),
                        RuleCondition('compactness', '>', 0.02),
                        RuleCondition('compactness', '<', 0.15),
                    ])
                ],
                priority=RulePriority.NORMAL,
                confidence_boost=0.15,
                description="Panel-like structure with specific proportions",
                tags={"door", "panel", "access"}
            ),

            # Leading edge rules
            RecognitionRule(
                name="leading_edge_high_curvature",
                component_type="wing_le",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('mean_curvature', '>', 0.15),
                        RuleCondition('max_curvature', '>', 0.5),
                        RuleCondition('sphericity', '<', 0.25),
                    ])
                ],
                priority=RulePriority.HIGH,
                confidence_boost=0.2,
                description="High curvature region = leading edge",
                tags={"wing", "leading_edge", "aerodynamic", "high_curvature"}
            ),

            # Trailing edge rules
            RecognitionRule(
                name="trailing_edge_wedge",
                component_type="wing_te",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('aspect_ratio_WH', '<', 0.5),
                        RuleCondition('mean_curvature', '<', 0.1),
                        RuleCondition('compactness', '<', 0.03),
                    ])
                ],
                priority=RulePriority.NORMAL,
                confidence_boost=0.15,
                description="Wedge-shaped thin section",
                tags={"wing", "trailing_edge", "aerodynamic"}
            ),

            # Fairing rules
            RecognitionRule(
                name="fairing_streamlined",
                component_type="fairing",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('sphericity', 'between', (0.15, 0.35)),
                        RuleCondition('compactness', '<', 0.1),
                        RuleCondition('aspect_ratio_LW', '>', 2.0),
                    ])
                ],
                priority=RulePriority.NORMAL,
                confidence_boost=0.1,
                description="Streamlined fairing shape",
                tags={"fairing", "aerodynamic", "streamlined"}
            ),

            # Landing gear rules
            RecognitionRule(
                name="landing_gear_cylinder",
                component_type="landing_gear",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('aspect_ratio_LW', '>', 3.0),
                        RuleCondition('aspect_ratio_WH', '<', 1.5),
                        RuleCondition('mean_curvature', '<', 0.2),
                        RuleCondition('sphericity', '<', 0.3),
                    ])
                ],
                priority=RulePriority.HIGH,
                confidence_boost=0.15,
                description="Cylindrical or near-cylindrical structure",
                tags={"landing_gear", "cylinder", "strut"}
            ),

            # Pylon rules
            RecognitionRule(
                name="engine_pylon_structural",
                component_type="engine_pylon",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('aspect_ratio_LW', 'between', (2.0, 8.0)),
                        RuleCondition('compactness', '<', 0.08),
                        RuleCondition('volume', 'between', (5, 50)),
                    ])
                ],
                priority=RulePriority.HIGH,
                confidence_boost=0.15,
                description="Structural pylon connecting engine to wing",
                tags={"pylon", "engine", "structure"}
            ),

            # Stabilizer rules
            RecognitionRule(
                name="horizontal_stabilizer",
                component_type="horizontal_stabilizer",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('aspect_ratio_LW', '>', 4.0),
                        RuleCondition('surface_area', 'between', (20, 200)),
                        RuleCondition('sphericity', '<', 0.3),
                    ])
                ],
                priority=RulePriority.HIGH,
                confidence_boost=0.1,
                tags={"stabilizer", "horizontal", "tail"}
            ),
            RecognitionRule(
                name="vertical_stabilizer",
                component_type="vertical_stabilizer",
                conditions=[
                    RuleConditionGroup([
                        RuleCondition('aspect_ratio_WH', '>', 2.0),
                        RuleCondition('aspect_ratio_LW', '<', 2.0),
                        RuleCondition('position_in_assembly_z', '>', 0.5),
                    ])
                ],
                priority=RulePriority.HIGH,
                confidence_boost=0.1,
                tags={"stabilizer", "vertical", "tail"}
            ),
        ]

    def load_rules(self, path: str) -> bool:
        """
        Load rules from YAML file.

        Args:
            path: Path to YAML configuration

        Returns:
            True if loaded successfully
        """
        try:
            with open(path, 'r') as f:
                config = yaml.safe_load(f)

            self.rules = []
            rules_config = config.get('rules', [])

            for rule_dict in rules_config:
                conditions = []

                for group_dict in rule_dict.get('conditions', []):
                    cond_list = []
                    for cond_dict in group_dict.get('conditions', []):
                        cond = RuleCondition(
                            feature=cond_dict['feature'],
                            operator=cond_dict['operator'],
                            value=cond_dict['value'],
                            secondary_value=cond_dict.get('secondary_value')
                        )
                        cond_list.append(cond)

                    logical_op = group_dict.get('logical_op', 'AND')
                    conditions.append(RuleConditionGroup(cond_list, logical_op))

                priority_str = rule_dict.get('priority', 'NORMAL')
                try:
                    priority = RulePriority[priority_str.upper()]
                except KeyError:
                    priority = RulePriority.NORMAL

                rule = RecognitionRule(
                    name=rule_dict['name'],
                    component_type=rule_dict['component_type'],
                    conditions=conditions,
                    priority=priority,
                    confidence_boost=rule_dict.get('confidence_boost', 0.0),
                    description=rule_dict.get('description', ''),
                    enabled=rule_dict.get('enabled', True),
                    tags=set(rule_dict.get('tags', []))
                )
                self.rules.append(rule)

            # Detect conflicts
            self._detect_conflicts()

            self._last_modified = os.path.getmtime(path)
            return True

        except Exception as e:
            warnings.warn(f"Failed to load rules from {path}: {e}")
            self._load_default_rules()
            return False

    def _detect_conflicts(self):
        """Detect and resolve conflicts between rules"""
        self.conflicts = []

        # Group rules by component type
        by_type: Dict[str, List[RecognitionRule]] = {}
        for rule in self.rules:
            if rule.component_type not in by_type:
                by_type[rule.component_type] = []
            by_type[rule.component_type].append(rule)

        # Check for overlapping rules
        for comp_type, type_rules in by_type.items():
            for i, rule_a in enumerate(type_rules):
                for rule_b in type_rules[i+1:]:
                    # Check if they might conflict (both could match same features)
                    if self._rules_might_conflict(rule_a, rule_b):
                        conflict = RuleConflict(
                            rule_a=rule_a,
                            rule_b=rule_b,
                            resolution=self._resolve_conflict(rule_a, rule_b),
                            winner=rule_a if rule_a.priority.value >= rule_b.priority.value else rule_b
                        )
                        self.conflicts.append(conflict)

    def _rules_might_conflict(self, rule_a: RecognitionRule, rule_b: RecognitionRule) -> bool:
        """Check if two rules might conflict"""
        # Simple heuristic: different priorities but similar conditions
        if abs(rule_a.priority.value - rule_b.priority.value) < 10:
            return True

        # Check for overlapping condition ranges
        for group_a in rule_a.conditions:
            for cond_a in group_a.conditions:
                for group_b in rule_b.conditions:
                    for cond_b in group_b.conditions:
                        if cond_a.feature == cond_b.feature:
                            # Same feature - might conflict
                            return True

        return False

    def _resolve_conflict(self, rule_a: RecognitionRule, rule_b: RecognitionRule) -> str:
        """Resolve conflict between two rules"""
        if rule_a.priority.value == rule_b.priority.value:
            return "Equal priority, using first match"
        elif rule_a.priority.value > rule_b.priority.value:
            return f"Priority: {rule_a.name} ({rule_a.priority.value}) > {rule_b.name} ({rule_b.priority.value})"
        else:
            return f"Priority: {rule_b.name} ({rule_b.priority.value}) > {rule_a.name} ({rule_a.priority.value})"

    def _start_watching(self):
        """Start file watching thread for hot reload"""
        if self._watch_thread is not None:
            return

        def watch_loop():
            while not self._stop_watch:
                try:
                    if os.path.exists(self.config_path):
                        current_mtime = os.path.getmtime(self.config_path)
                        if current_mtime > self._last_modified:
                            print(f"[RulesEngine] Detected change in {self.config_path}, reloading...")
                            self.load_rules(self.config_path)
                            print(f"[RulesEngine] Reloaded {len(self.rules)} rules")
                except Exception as e:
                    warnings.warn(f"Error checking file: {e}")

                time.sleep(self.reload_interval)

        self._watch_thread = threading.Thread(target=watch_loop, daemon=True)
        self._watch_thread.start()

    def stop_watching(self):
        """Stop file watching"""
        self._stop_watch = True
        if self._watch_thread is not None:
            self._watch_thread.join(timeout=1.0)
            self._watch_thread = None

    def evaluate(
        self,
        features: Dict[str, Any],
        ml_confidence: float = 0.0,
        ml_prediction: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate all rules against features.

        Args:
            features: Feature dictionary
            ml_confidence: Confidence from ML classifier
            ml_prediction: Prediction from ML classifier

        Returns:
            Dictionary with rule evaluation results
        """
        matching_rules = []

        for rule in self.rules:
            if rule.matches(features):
                matching_rules.append(rule)

        # Sort by priority (highest first)
        matching_rules.sort(key=lambda r: r.priority.value, reverse=True)

        # Build result
        result = {
            'matched_rules': [r.name for r in matching_rules],
            'rule_count': len(matching_rules),
            'has_override': any(r.priority == RulePriority.OVERRIDE for r in matching_rules),
            'confidence_adjustment': 0.0,
            'final_component_type': None,
            'confidence': ml_confidence,
            'source': 'ml',  # Default source
            'warnings': []
        }

        if not matching_rules:
            result['final_component_type'] = ml_prediction
            return result

        # Check for override rule
        override_rules = [r for r in matching_rules if r.priority == RulePriority.OVERRIDE]
        if override_rules:
            result['final_component_type'] = override_rules[0].component_type
            result['confidence'] = 1.0  # Override sets high confidence
            result['confidence_adjustment'] = 1.0 - ml_confidence
            result['source'] = 'rule_override'
            result['matched_rules'] = [r.name for r in matching_rules]
            return result

        # Aggregate confidence from matching rules
        total_boost = sum(r.confidence_boost for r in matching_rules)
        result['confidence_adjustment'] = total_boost

        # If rules strongly agree, use that type
        # Otherwise combine with ML
        type_counts: Dict[str, float] = {}
        for rule in matching_rules:
            weight = rule.priority.value / 100.0 * rule.confidence_boost
            type_counts[rule.component_type] = type_counts.get(rule.component_type, 0) + weight

        # Get most agreed-upon type
        if type_counts:
            agreed_type = max(type_counts.items(), key=lambda x: x[1])
            rule_confidence = agreed_type[1] / sum(type_counts.values())

            # Combine with ML
            if rule_confidence > 0.5 and ml_confidence < 0.7:
                result['final_component_type'] = agreed_type[0]
                result['confidence'] = min(0.95, rule_confidence + 0.1)
                result['source'] = 'rule'
            elif ml_confidence >= 0.7:
                # ML is confident, use that but boost confidence
                result['final_component_type'] = ml_prediction
                result['confidence'] = min(0.99, ml_confidence + total_boost)
                result['source'] = 'ml_with_rules'
            else:
                result['final_component_type'] = agreed_type[0]
                result['confidence'] = rule_confidence
                result['source'] = 'rule'

        # Check for disagreement between ML and rules
        if ml_prediction and result['final_component_type'] != ml_prediction:
            if ml_confidence > 0.7:
                result['warnings'].append(
                    f"Rule ({result['final_component_type']}) disagrees with ML ({ml_prediction})"
                )

        return result

    def get_applicable_rules(
        self,
        features: Dict[str, Any],
        component_type: Optional[str] = None,
        tags: Optional[Set[str]] = None,
        limit: int = 10
    ) -> List[RecognitionRule]:
        """
        Get rules applicable to given features.

        Args:
            features: Feature dictionary
            component_type: Filter by component type
            tags: Filter by tags
            limit: Maximum rules to return

        Returns:
            List of applicable rules sorted by priority
        """
        applicable = []

        for rule in self.rules:
            if not rule.enabled:
                continue

            if component_type and rule.component_type != component_type:
                continue

            if tags and not rule.tags.intersection(tags):
                continue

            if rule.matches(features):
                applicable.append(rule)

        applicable.sort(key=lambda r: r.priority.value, reverse=True)
        return applicable[:limit]

    def add_rule(self, rule: RecognitionRule, replace: bool = True) -> bool:
        """
        Add a new rule dynamically.

        Args:
            rule: Rule to add
            replace: If True, replace existing rule with same name

        Returns:
            True if added successfully
        """
        existing = [i for i, r in enumerate(self.rules) if r.name == rule.name]

        if existing:
            if replace:
                self.rules[existing[0]] = rule
                return True
            else:
                warnings.warn(f"Rule '{rule.name}' already exists")
                return False

        self.rules.append(rule)
        self._detect_conflicts()
        return True

    def remove_rule(self, name: str) -> bool:
        """
        Remove a rule by name.

        Args:
            name: Rule name

        Returns:
            True if removed
        """
        original_count = len(self.rules)
        self.rules = [r for r in self.rules if r.name != name]

        if len(self.rules) < original_count:
            self._detect_conflicts()
            return True
        return False

    def enable_rule(self, name: str, enabled: bool = True) -> bool:
        """
        Enable or disable a rule.

        Args:
            name: Rule name
            enabled: New enabled state

        Returns:
            True if rule was found and updated
        """
        for rule in self.rules:
            if rule.name == name:
                rule.enabled = enabled
                return True
        return False

    def export_rules(self, path: str) -> bool:
        """
        Export current rules to YAML file.

        Args:
            path: Output path

        Returns:
            True if exported successfully
        """
        try:
            rules_data = []

            for rule in self.rules:
                conditions_data = []
                for group in rule.conditions:
                    cond_list = []
                    for cond in group.conditions:
                        cond_dict = {
                            'feature': cond.feature,
                            'operator': cond.operator,
                            'value': cond.value
                        }
                        if cond.secondary_value is not None:
                            cond_dict['secondary_value'] = cond.secondary_value
                        cond_list.append(cond_dict)

                    conditions_data.append({
                        'logical_op': group.logical_op,
                        'conditions': cond_list
                    })

                rules_data.append({
                    'name': rule.name,
                    'component_type': rule.component_type,
                    'priority': rule.priority.name,
                    'confidence_boost': rule.confidence_boost,
                    'description': rule.description,
                    'enabled': rule.enabled,
                    'tags': list(rule.tags),
                    'conditions': conditions_data
                })

            config = {'rules': rules_data}

            # Ensure directory exists
            os.makedirs(os.path.dirname(path) or '.', exist_ok=True)

            with open(path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False, sort_keys=False)

            return True

        except Exception as e:
            warnings.warn(f"Failed to export rules: {e}")
            return False

    def get_statistics(self) -> Dict[str, Any]:
        """Get engine statistics"""
        by_type: Dict[str, int] = {}
        by_priority: Dict[str, int] = {}

        for rule in self.rules:
            by_type[rule.component_type] = by_type.get(rule.component_type, 0) + 1
            by_priority[rule.priority.name] = by_priority.get(rule.priority.name, 0) + 1

        return {
            'total_rules': len(self.rules),
            'enabled_rules': sum(1 for r in self.rules if r.enabled),
            'by_component_type': by_type,
            'by_priority': by_priority,
            'conflict_count': len(self.conflicts),
            'watching_for_changes': self._watch_thread is not None
        }

    def __del__(self):
        """Cleanup"""
        self.stop_watching()


def create_default_rules_yaml(path: str = "config/recognition_rules.yaml"):
    """
    Create default rules YAML file.

    Args:
        path: Output path
    """
    engine = RulesEngine()
    engine.export_rules(path)
    print(f"Default rules exported to: {path}")


if __name__ == "__main__":
    print("Rules Engine for CAD Recognition")
    print("=" * 50)

    # Create engine with default rules
    engine = RulesEngine()

    # Show statistics
    stats = engine.get_statistics()
    print(f"\nLoaded {stats['total_rules']} rules:")
    print(f"  By component type: {stats['by_component_type']}")
    print(f"  By priority: {stats['by_priority']}")

    # Test with sample features
    print("\nTesting rule evaluation...")

    test_features = {
        'surface_area': 80.0,
        'compactness': 0.03,
        'sphericity': 0.2,
        'aspect_ratio_LW': 4.5,
        'aspect_ratio_WH': 1.2,
        'mean_curvature': 0.1,
        'max_curvature': 0.4,
        'volume': 40.0,
        'euler_characteristic': 4,
        'genus': 1,
        'num_boundaries': 0,
        'position_in_assembly_z': 0.3,
    }

    result = engine.evaluate(test_features, ml_confidence=0.6, ml_prediction="wing_rib")

    print(f"\nFeature summary:")
    print(f"  Surface area: {test_features['surface_area']}")
    print(f"  Aspect ratio: {test_features['aspect_ratio_LW']}")
    print(f"  Mean curvature: {test_features['mean_curvature']}")

    print(f"\nEvaluation result:")
    print(f"  Matched rules: {result['matched_rules']}")
    print(f"  Final type: {result['final_component_type']}")
    print(f"  Confidence: {result['confidence']:.2%}")
    print(f"  Source: {result['source']}")

    print("\n" + "=" * 50)
    print("Rules engine ready for CAD recognition")
