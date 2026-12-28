//! V2 geometry signatures. Each overload specifies its operand domains,
//! checked result type and the runtime section that supplies its implementation.
type Overload = (&'static str, &'static str, &'static str);
pub(crate) fn signature(name: &str) -> Option<(&'static str, &'static [Overload])> {
    Some(match name {
        "tangent_points" => (
            "tangent_points(circle, p)",
            &[("circle point", "vec<tuple<ld,ld>>", "touch")],
        ),
        "common_tangents" => (
            "common_tangents(a, b)",
            &[("circle circle", "vec<Line2>", "tangents")],
        ),
        "incircle" => (
            "incircle(a, b, c)",
            &[("point point point", "optional<Circle>", "triangle_disk")],
        ),
        "circumcircle" => (
            "circumcircle(a, b, c)",
            &[("point point point", "optional<Circle>", "triangle_disk")],
        ),
        "rectangle" => (
            "rectangle(a, b)",
            &[("point point", "vec<tuple<ld,ld>>", "box")],
        ),
        "square" => (
            "square(corner, side)",
            &[("point number", "vec<tuple<ld,ld>>", "box")],
        ),
        "bounding_rectangle" => (
            "bounding_rectangle(shape)",
            &[
                ("polygon", "vec<tuple<ld,ld>>", "box"),
                ("segment", "vec<tuple<ld,ld>>", "segment_box"),
                ("circle", "vec<tuple<ld,ld>>", "disk_box"),
            ],
        ),
        "identity_transform" => ("identity_transform()", &[("", "Affine2", "affine")]),
        "translation_transform" => (
            "translation_transform(dx, dy) / translation_transform(delta)",
            &[
                ("number number", "Affine2", "affine"),
                ("point", "Affine2", "affine"),
            ],
        ),
        "rotation_transform" => (
            "rotation_transform(angle[, center])",
            &[
                ("number", "Affine2", "rotate"),
                ("number point", "Affine2", "rotate"),
            ],
        ),
        "rotation_transform_deg" => (
            "rotation_transform_deg(degrees[, center])",
            &[
                ("number", "Affine2", "rotate_deg"),
                ("number point", "Affine2", "rotate_deg"),
            ],
        ),
        "scaling_transform" => (
            "scaling_transform(sx, sy[, center])",
            &[
                ("number number", "Affine2", "stretch"),
                ("number number point", "Affine2", "stretch"),
            ],
        ),
        "shear_transform" => (
            "shear_transform(sx, sy)",
            &[("number number", "Affine2", "stretch")],
        ),
        "compose_transform" => (
            "compose_transform(outer, inner)",
            &[("affine affine", "Affine2", "compose")],
        ),
        "inverse_transform" => (
            "inverse_transform(transform)",
            &[("affine", "optional<Affine2>", "inverse")],
        ),
        "apply_transform" => (
            "apply_transform(transform, value)",
            &[
                ("affine point", "tuple<ld,ld>", "affine"),
                ("affine polygon", "vec<tuple<ld,ld>>", "affine_points"),
                ("affine line", "Line2", "affine_edge"),
                ("affine segment", "Segment2", "affine_edge"),
                ("affine circle", "Circle", "affine_disk"),
            ],
        ),
        "polar_point" => (
            "polar_point(r, angle)",
            &[("number number", "tuple<ld,ld>", "polar")],
        ),
        "polar_point_deg" => (
            "polar_point_deg(r, degrees)",
            &[("number number", "tuple<ld,ld>", "polar_deg")],
        ),
        "to_polar" => ("to_polar(p)", &[("point", "tuple<ld,ld>", "polar")]),
        "to_polar_deg" => ("to_polar_deg(p)", &[("point", "tuple<ld,ld>", "polar_deg")]),
        "sphere" => (
            "sphere(center, radius)",
            &[("point3 number", "Sphere", "sphere")],
        ),
        "cuboid" => ("cuboid(a, b)", &[("point3 point3", "Cuboid", "cuboid")]),
        "volume" => (
            "volume(solid)",
            &[
                ("sphere", "ld", "sphere_measure"),
                ("cuboid", "ld", "cuboid_measure"),
            ],
        ),
        "surface_area" => (
            "surface_area(solid)",
            &[
                ("sphere", "ld", "sphere_measure"),
                ("cuboid", "ld", "cuboid_measure"),
            ],
        ),
        "sqrt" => ("sqrt(x)", &[("number", "ld", "root")]),
        "law_of_cosines_side" => (
            "law_of_cosines_side(a, b, C)",
            &[("number number number", "ld", "cosine_rule")],
        ),
        "law_of_cosines_angle" => (
            "law_of_cosines_angle(a, b, c)",
            &[("number number number", "ld", "cosine_rule")],
        ),
        "law_of_sines_side" => (
            "law_of_sines_side(a, A, B)",
            &[("number number number", "ld", "sine_rule")],
        ),
        "law_of_sines_angle" => (
            "law_of_sines_angle(a, b, A)",
            &[("number number number", "ld", "sine_rule")],
        ),
        "law_of_cosines_side_deg" => (
            "law_of_cosines_side_deg(a, b, C)",
            &[("number number number", "ld", "cosine_rule_deg")],
        ),
        "law_of_cosines_angle_deg" => (
            "law_of_cosines_angle_deg(a, b, c)",
            &[("number number number", "ld", "cosine_rule_deg")],
        ),
        "law_of_sines_side_deg" => (
            "law_of_sines_side_deg(a, A, B)",
            &[("number number number", "ld", "sine_rule_deg")],
        ),
        "law_of_sines_angle_deg" => (
            "law_of_sines_angle_deg(a, b, A)",
            &[("number number number", "ld", "sine_rule_deg")],
        ),
        "line" => (
            "line(a, b) / line(A, B, C)",
            &[
                ("point point", "Line2", "linear"),
                ("number number number", "Line2", "equation"),
            ],
        ),
        "segment" => ("segment(a, b)", &[("point point", "Segment2", "linear")]),
        "line_coefficients" => (
            "line_coefficients(line)",
            &[("line", "tuple<ld,ld,ld>", "equation")],
        ),
        "segment_length" => ("segment_length(segment)", &[("segment", "ld", "linear")]),
        "circle" => (
            "circle(center, radius)",
            &[("point number", "Circle", "disk")],
        ),
        "contains_point" => (
            "contains_point(shape, p)",
            &[
                ("edge point", "bool", "edge_distance"),
                ("circle point", "bool", "disk_distance"),
                ("polygon point", "bool", "inside"),
                ("sphere point3", "bool", "sphere_gap"),
                ("cuboid point3", "bool", "cuboid_gap"),
            ],
        ),
        "point_shape_distance" => (
            "point_shape_distance(p, shape)",
            &[
                ("point edge", "ld", "edge_distance"),
                ("point circle", "ld", "disk_distance"),
                ("point polygon", "ld", "inside"),
                ("point3 sphere", "ld", "sphere_gap"),
                ("point3 cuboid", "ld", "cuboid_gap"),
            ],
        ),
        "intersection_points" => (
            "intersection_points(a, b)",
            &[
                ("edge edge", "vec<tuple<ld,ld>>", "edge_hits"),
                ("edge circle", "vec<tuple<ld,ld>>", "disk_hits"),
                ("circle circle", "vec<tuple<ld,ld>>", "disk_cross"),
                ("polygon edge", "vec<tuple<ld,ld>>", "poly_edge_hits"),
                ("polygon circle", "vec<tuple<ld,ld>>", "poly_disk_hits"),
                ("polygon polygon", "vec<tuple<ld,ld>>", "poly_hits"),
            ],
        ),
        "intersects" => (
            "intersects(a, b)",
            &[
                ("edge edge", "bool", "edge_gap"),
                ("edge circle", "bool", "edge_disk_gap"),
                ("circle circle", "bool", "disk_gap"),
                ("polygon edge", "bool", "poly_edge_gap"),
                ("polygon circle", "bool", "poly_disk_gap"),
                ("polygon polygon", "bool", "poly_gap"),
                ("sphere sphere", "bool", "sphere_gap"),
                ("cuboid cuboid", "bool", "cuboid_gap"),
                ("sphere cuboid", "bool", "solid_gap"),
            ],
        ),
        "shape_distance" => (
            "shape_distance(a, b)",
            &[
                ("edge edge", "ld", "edge_gap"),
                ("edge circle", "ld", "edge_disk_gap"),
                ("circle circle", "ld", "disk_gap"),
                ("polygon edge", "ld", "poly_edge_gap"),
                ("polygon circle", "ld", "poly_disk_gap"),
                ("polygon polygon", "ld", "poly_gap"),
                ("sphere sphere", "ld", "sphere_gap"),
                ("cuboid cuboid", "ld", "cuboid_gap"),
                ("sphere cuboid", "ld", "solid_gap"),
            ],
        ),
        "area" => (
            "area(shape)",
            &[
                ("edge", "ld", "linear"),
                ("circle", "ld", "disk_measure"),
                ("polygon", "ld", "polygon_measure"),
            ],
        ),
        "perimeter" => (
            "perimeter(shape)",
            &[
                ("segment", "ld", "linear"),
                ("circle", "ld", "disk_measure"),
                ("polygon", "ld", "perimeter"),
            ],
        ),
        "centroid" => (
            "centroid(shape)",
            &[
                ("circle", "tuple<ld,ld>", "disk_measure"),
                ("polygon", "tuple<ld,ld>", "polygon_measure"),
            ],
        ),
        _ => return None,
    })
}
