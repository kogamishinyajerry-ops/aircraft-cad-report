var RCA_DATA = {
  "failures": [
    {
      "id": 1,
      "name": "Multi-Scale Gap Detection",
      "desc": "0.001mm micro-gaps missed at pipe saddle curves",
      "primary": "数值精度 (Numerical Precision)",
      "secondary": "CAD几何理解 (CAD Geometry Understanding)",
      "chain": "Saddle curve regions produce extremely small gap widths near tangent points -> Gap detection tolerance is set globally at a single scale (e.g. 0.01mm) that is too coarse for micro-gap regions -> 0.001mm gaps fall below detection threshold and are silently accepted as closed geometry",
      "gap": "Lack of multi-scale tolerance strategy: saddle curves at pipe intersections produce gap widths that span several orders of magnitude along the same seam. A single global tolerance cannot capture both macro and micro gaps. Adaptive or hierarchical tolerance sampling keyed to local curvature was not implemented.",
      "severity": 8,
      "difficulty": "Hard",
      "crossDomain": [
        "Turbine blade fillet regions (similar curvature-dependent micro-gaps)",
        "Automotive body panel seam validation",
        "Medical implant lattice-to-shell transitions",
        "Any domain with high-curvature intersection curves"
      ]
    },
    {
      "id": 2,
      "name": "TPMS Lattice Self-Intersection",
      "desc": "Gyroid lattice boolean operations fail >60%",
      "primary": "CAD几何理解 (CAD Geometry Understanding)",
      "secondary": "算例/算法理解 (Algorithm Understanding)",
      "chain": "Gyroid TPMS surfaces are defined as implicit iso-surfaces (sin(x)cos(y)+sin(y)cos(z)+sin(z)cos(x)=0) -> Marching-cubes or similar tessellation at insufficient resolution produces self-intersecting mesh facets near saddle points -> Boolean engine receives non-manifold/self-intersecting input and fails or produces garbage output in >60% of cases",
      "gap": "TPMS implicit surfaces have inherent self-intersection risk at period boundaries and near zero-thickness walls. The tessellation resolution must be coupled to the local implicit function gradient magnitude. Standard uniform tessellation is fundamentally inadequate for gyroid geometry. Additionally, boolean engines require strictly manifold, intersection-free input — a pre-validation step was missing.",
      "severity": 9,
      "difficulty": "Very Hard",
      "crossDomain": [
        "Medical implant lattice structures (direct hit)",
        "Aerospace lightweight lattice cores",
        "Heat exchanger TPMS channels",
        "Any domain using implicit-surface-to-B-Rep conversion"
      ]
    },
    {
      "id": 3,
      "name": "Topology Bomb Defense",
      "desc": "100k micro-faces cause pipe junction healer timeout >30s",
      "primary": "鲁棒性设计 (Robustness Design)",
      "secondary": "拓扑理解 (Topology Understanding)",
      "chain": "Adversarial or pathological input contains 100k+ degenerate micro-faces concentrated at pipe junctions -> Healing algorithm has O(n^2) or worse complexity for face-merge/edge-collapse operations -> No input complexity budget or early-abort mechanism exists -> Healer exceeds 30s timeout and either hangs or crashes",
      "gap": "Missing adversarial input defense: no face-count budget, no complexity pre-screening, no progressive decimation before healing. The healer assumed well-behaved input with reasonable face counts. A topology bomb is a known attack pattern in mesh processing that requires explicit guards (face budget, time budget, progressive LOD reduction).",
      "severity": 7,
      "difficulty": "Medium",
      "crossDomain": [
        "Any mesh healing pipeline (universal vulnerability)",
        "Lattice structure processing",
        "Imported STL/STEP file validation",
        "Batch processing pipelines (one bomb stalls entire queue)"
      ]
    },
    {
      "id": 4,
      "name": "Infinite Refinement Loop",
      "desc": "Spiral decreasing features cause memory overflow in all domains",
      "primary": "鲁棒性设计 (Robustness Design)",
      "secondary": "算例/算法理解 (Algorithm Understanding)",
      "chain": "Geometry contains features with monotonically decreasing scale (e.g. logarithmic spiral) -> Adaptive refinement algorithm keeps subdividing to capture ever-smaller features -> No minimum element size floor or maximum refinement depth is enforced -> Memory allocation grows unbounded until OOM crash",
      "gap": "Adaptive refinement algorithms require hard termination conditions: minimum element size, maximum recursion depth, and total element budget. Self-similar or fractal-like geometry (spirals, recursive patterns) will always defeat unbounded refinement. The algorithm lacked a scale-aware stopping criterion tied to manufacturing or analysis relevance.",
      "severity": 10,
      "difficulty": "Medium",
      "crossDomain": [
        "All domains (universal — any adaptive algorithm without bounds)",
        "Turbine blade trailing edge refinement",
        "Gear tooth root fillet refinement",
        "Lattice structure wall thickness refinement"
      ]
    },
    {
      "id": 5,
      "name": "Combined Vector Attack",
      "desc": "Triple attack (self-intersect + topology bomb + normal flip) crashes medical lattice healer",
      "primary": "鲁棒性设计 (Robustness Design)",
      "secondary": "拓扑理解 (Topology Understanding)",
      "chain": "Three independent defects are present simultaneously in medical lattice input -> Healer addresses defects sequentially (e.g. fix self-intersections first) -> Fixing one defect class exacerbates another (normal flip repair creates new self-intersections; topology bomb overwhelms the re-check) -> Cascading failure leads to crash with no recovery",
      "gap": "The healer was designed for single-defect-class inputs and processes repairs in isolated passes. It lacks a unified defect graph that models inter-defect dependencies. Combined/compound defects require either (a) a priority-ordered repair DAG with rollback, or (b) a holistic remeshing approach that addresses all defect classes simultaneously. No compound-attack test cases existed in the validation suite.",
      "severity": 10,
      "difficulty": "Very Hard",
      "crossDomain": [
        "All domains with mesh healing (universal compound-attack vulnerability)",
        "Safety-critical medical device pipelines",
        "Aerospace certification workflows",
        "Any pipeline that chains multiple repair passes"
      ]
    },
    {
      "id": 6,
      "name": "Near-Zero Face at Fillet",
      "desc": "Degenerate triangles <1e-10 area at turbine blade root fillet",
      "primary": "数值精度 (Numerical Precision)",
      "secondary": "CAD几何理解 (CAD Geometry Understanding)",
      "chain": "Turbine blade root fillet has very high curvature with small blend radius -> Surface tessellation produces triangles where two vertices nearly coincide (distance < 1e-10) -> Triangle area approaches machine epsilon -> Downstream normal computation (cross product) produces NaN/Inf -> Boolean and analysis operations fail on corrupted normals",
      "gap": "High-curvature fillet regions require curvature-adaptive tessellation with a minimum edge length floor. Degenerate triangle detection must use area-based and aspect-ratio-based filters before downstream consumption. The tessellator lacked a post-tessellation degenerate-face culling pass with appropriate epsilon (relative to model scale, not absolute).",
      "severity": 8,
      "difficulty": "Medium",
      "crossDomain": [
        "Any high-curvature blend/fillet region across all domains",
        "Automotive body panel sharp feature lines",
        "Medical implant smooth transitions",
        "Pipe saddle curve regions"
      ]
    },
    {
      "id": 7,
      "name": "Involute Discretization",
      "desc": "Gear involute curve insufficient sampling causes false interference",
      "primary": "算例/算法理解 (Algorithm Understanding)",
      "secondary": "CAD几何理解 (CAD Geometry Understanding)",
      "chain": "Gear involute profile is a transcendental curve with rapidly changing curvature near the base circle -> Uniform or insufficiently adaptive sampling produces chord segments that deviate significantly from the true curve -> Interference check uses linearized (chord) geometry -> False positive interference detected between meshing gear teeth due to chord error exceeding actual clearance",
      "gap": "Involute curves require curvature-proportional sampling: near the base circle, curvature approaches infinity and sampling density must increase dramatically. The discretization algorithm used a global chord tolerance that was adequate for the outer involute but catastrophically insufficient near the base circle. Gear-specific knowledge about involute geometry characteristics was missing.",
      "severity": 7,
      "difficulty": "Medium",
      "crossDomain": [
        "Cam profile discretization",
        "Spiral/helix feature sampling",
        "Any transcendental curve with curvature singularities",
        "Turbine blade airfoil leading edge sampling"
      ]
    },
    {
      "id": 8,
      "name": "Class-A Continuity Check",
      "desc": "Automotive body G3 continuity break at wheel arch transition",
      "primary": "CAD几何理解 (CAD Geometry Understanding)",
      "secondary": "数值精度 (Numerical Precision)",
      "chain": "Wheel arch transition involves multi-patch NURBS surface joining with required G3 (curvature-rate) continuity -> Continuity checker only validates up to G2 (curvature) or uses G3 tolerance that is too loose -> G3 break passes validation -> Downstream reflection line analysis reveals visible highlight discontinuity on physical prototype",
      "gap": "G3 continuity (third-derivative / curvature-rate continuity) requires evaluating the derivative of curvature across patch boundaries, which is numerically sensitive and requires higher-order surface parameterization awareness. The checker either lacked G3 evaluation entirely or used an absolute tolerance without accounting for parameterization speed differences between adjacent patches. Class-A surface quality standards (automotive OEM specifications) were not encoded in the validation rules.",
      "severity": 7,
      "difficulty": "Hard",
      "crossDomain": [
        "Consumer electronics enclosure surfaces",
        "Aerospace aerodynamic fairing surfaces",
        "Any Class-A surface quality requirement",
        "Optical component surface continuity"
      ]
    },
    {
      "id": 9,
      "name": "Cooling Hole Boolean",
      "desc": "3 of 30 turbine blade cooling hole booleans fail (tangent contact)",
      "primary": "CAD几何理解 (CAD Geometry Understanding)",
      "secondary": "数值精度 (Numerical Precision)",
      "chain": "Cooling holes are cylindrical cuts through a curved turbine blade wall -> Some hole axes are nearly tangent to the blade surface at entry/exit points -> Boolean engine encounters tangent (osculating) contact between cylinder and blade surface -> Intersection curve degenerates to a point or cusp at tangent location -> Boolean fails to split faces correctly and produces invalid topology",
      "gap": "Boolean operations are fundamentally fragile at tangent contacts where the intersection curve has a cusp or degenerate point. The 3 failing holes are precisely those where the hole cylinder is nearly tangent to the blade surface. Mitigation requires either (a) detecting near-tangent configurations and applying a micro-offset, (b) using a boolean engine with tangent-contact handling (e.g. exact arithmetic kernels), or (c) pre-perturbing hole positions to avoid tangency.",
      "severity": 8,
      "difficulty": "Hard",
      "crossDomain": [
        "Any boolean operation with near-tangent tool/workpiece contact",
        "Pipe intersection at shallow angles",
        "Fillet/chamfer operations at tangent edges",
        "Medical implant fenestration holes"
      ]
    },
    {
      "id": 10,
      "name": "Non-Manifold at Junction",
      "desc": "3+ faces sharing edge at pipe multi-branch intersection",
      "primary": "拓扑理解 (Topology Understanding)",
      "secondary": "CAD几何理解 (CAD Geometry Understanding)",
      "chain": "Pipe multi-branch junction (T-junction, Y-junction, or 4-way) produces intersection curves where 3+ pipe surfaces meet at a common edge -> Standard B-Rep data structure enforces manifold constraint (exactly 2 faces per edge) -> Junction geometry inherently violates manifold condition -> Topology builder either crashes or silently produces corrupt B-Rep with dangling references",
      "gap": "Multi-branch pipe junctions are inherently non-manifold topological configurations. They cannot be represented in a standard manifold B-Rep without explicit decomposition strategies: either (a) splitting the junction into manifold sub-bodies with shared boundary, (b) using a non-manifold B-Rep kernel, or (c) inserting virtual partition faces to maintain manifold property. The system assumed all input would be manifold-representable.",
      "severity": 8,
      "difficulty": "Hard",
      "crossDomain": [
        "Any multi-branch junction geometry (HVAC, plumbing, structural nodes)",
        "Lattice structure node points",
        "Weld joint modeling",
        "Electrical harness routing branch points"
      ]
    },
    {
      "id": 11,
      "name": "Wall Thickness Violation",
      "desc": "Medical implant lattice zone below 3D printing minimum",
      "primary": "制造约束 (Manufacturing Constraints)",
      "secondary": "物理理解 (Physics Understanding)",
      "chain": "Medical implant design uses TPMS lattice with variable density for bone ingrowth -> Lattice wall thickness is computed from implicit function iso-value without considering manufacturing process limits -> Some lattice struts in low-density zones have wall thickness below 3D printing minimum (e.g. <0.15mm for SLM/DMLS) -> Parts either fail to print or have critically weak struts that fracture under physiological loading",
      "gap": "Missing manufacturing-aware design rule enforcement: the lattice generation algorithm optimized for biological performance (porosity, pore size) without constraining against additive manufacturing minimum feature size. Process-specific constraints (minimum wall thickness, minimum overhang angle, minimum gap for powder removal) must be hard constraints in the lattice generation, not post-hoc checks. For medical implants, this is a regulatory compliance issue (FDA/ISO 13485).",
      "severity": 9,
      "difficulty": "Medium",
      "crossDomain": [
        "Aerospace lattice lightweighting",
        "Heat exchanger thin-wall channels",
        "Any additive manufacturing workflow",
        "Injection molding thin-wall regions"
      ]
    },
    {
      "id": 12,
      "name": "Sliver Triangle Collapse",
      "desc": "Aspect ratio >1000 triangles in turbine blade twist region",
      "primary": "算例/算法理解 (Algorithm Understanding)",
      "secondary": "数值精度 (Numerical Precision)",
      "chain": "Turbine blade has compound twist + taper producing surface regions with extreme aspect ratio (long and narrow) -> Tessellation algorithm respects chord tolerance in the narrow direction but produces excessively long edges in the spanwise direction -> Resulting triangles have aspect ratio >1000 -> FEA mesh quality is catastrophically poor; stiffness matrix becomes ill-conditioned -> Solver produces inaccurate or divergent results",
      "gap": "Tessellation must enforce maximum edge length constraints in addition to chord tolerance. High-twist blade regions produce surface patches that are geometrically narrow, and chord-tolerance-only tessellation creates sliver elements. A maximum aspect ratio constraint (typically <10 for FEA, <100 for visualization) must be enforced during tessellation, with forced edge splits in the long direction.",
      "severity": 7,
      "difficulty": "Medium",
      "crossDomain": [
        "Any twisted or tapered geometry (propeller blades, fan blades)",
        "Thin-wall sheet metal parts",
        "Automotive body panel long narrow regions",
        "Pipe elbow tessellation"
      ]
    },
    {
      "id": 13,
      "name": "Draw Direction Analysis",
      "desc": "Automotive panel draw direction analysis fails at fold regions",
      "primary": "物理理解 (Physics Understanding)",
      "secondary": "算例/算法理解 (Algorithm Understanding)",
      "chain": "Automotive panel has fold/hem regions where surface normal reverses direction relative to draw axis -> Draw direction analysis computes undercut by checking surface normal vs. draw vector -> At fold regions, the surface folds back on itself creating a geometric undercut that is actually formed by a secondary operation (hemming), not by the primary draw -> Algorithm incorrectly flags fold regions as unfeasible draw geometry -> Analysis produces false negatives for valid draw directions",
      "gap": "Sheet metal forming involves multi-stage operations: primary draw, trimming, flanging, hemming. Draw direction analysis must distinguish between geometry formed in the primary draw stage vs. secondary operations. Fold/hem regions are intentionally undercut relative to the draw direction and must be excluded from primary draw feasibility analysis. The algorithm lacked manufacturing process stage awareness.",
      "severity": 6,
      "difficulty": "Hard",
      "crossDomain": [
        "Die casting draft analysis",
        "Injection molding undercut detection",
        "Forging die design",
        "Any multi-stage forming process analysis"
      ]
    },
    {
      "id": 14,
      "name": "Saddle Curve Precision",
      "desc": "Pipe intersection curve computation precision insufficient",
      "primary": "数值精度 (Numerical Precision)",
      "secondary": "CAD几何理解 (CAD Geometry Understanding)",
      "chain": "Two pipe surfaces (cylinders or cones) intersect producing a saddle-shaped space curve -> Surface-surface intersection algorithm uses Newton iteration on the two surface equations -> Near the saddle point, both surfaces have nearly identical tangent planes -> Jacobian matrix becomes near-singular -> Newton iteration converges slowly or to wrong point -> Intersection curve has gaps or oscillations near saddle region",
      "gap": "Saddle points of surface-surface intersections are singular points where the intersection curve has a cusp or self-crossing. Standard Newton-based SSI algorithms lose convergence near these points because the Jacobian condition number explodes. Mitigation requires: (a) detecting near-singular Jacobian and switching to a marching method with arc-length parameterization, (b) using interval arithmetic or subdivision methods near singular points, (c) applying algebraic methods (resultants) for the singular region. This is a well-known problem in computational geometry that requires specialized handling.",
      "severity": 8,
      "difficulty": "Hard",
      "crossDomain": [
        "Any surface-surface intersection with near-tangent contact",
        "Fillet surface computation",
        "Blend surface trimming",
        "Boolean operations on curved solids"
      ]
    }
  ],
  "categoryStats": {
    "数值精度 (Numerical Precision)": 3,
    "CAD几何理解 (CAD Geometry Understanding)": 3,
    "鲁棒性设计 (Robustness Design)": 3,
    "算例/算法理解 (Algorithm Understanding)": 2,
    "拓扑理解 (Topology Understanding)": 1,
    "制造约束 (Manufacturing Constraints)": 1,
    "物理理解 (Physics Understanding)": 1
  },
  "avgSeverity": 8.0,
  "totalFailures": 14
};
