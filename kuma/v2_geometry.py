"""Typed geometry calls shared by the v2 checker, packager and completion server.

The public 2-D point representation is the ordinary two-element Kuma tuple.
Shapes carry a distinct type so that a line cannot silently become a segment.
The runtime is selected by operation and operand types, never by user headers.
"""

from functools import cache
from pathlib import Path

from .compiler import BOOL, F64, INTEGER_TYPES, LD, Type


POINT = Type("tuple", (LD, LD))
POINTS = Type("vec", (POINT,))
TRIPLE = Type("tuple", (LD, LD, LD))
LINE = Type("geo:Line2")
SEGMENT = Type("geo:Segment2")
CIRCLE = Type("geo:Circle")
AFFINE = Type("geo:Affine2")
SPHERE = Type("geo:Sphere")
CUBOID = Type("geo:Cuboid")
TYPE_SECTIONS = {
    LINE: "linear", SEGMENT: "linear", CIRCLE: "disk", AFFINE: "affine",
    SPHERE: "sphere", CUBOID: "cuboid",
}
TYPES = {str(t): t for t in TYPE_SECTIONS}
ROLES = {LINE: "line", SEGMENT: "segment", CIRCLE: "circle", AFFINE: "affine", SPHERE: "sphere", CUBOID: "cuboid"}
FIELDS = {
    LINE: {"a": POINT, "b": POINT},
    SEGMENT: {"a": POINT, "b": POINT},
    CIRCLE: {"center": POINT, "radius": LD},
    AFFINE: dict.fromkeys(("a", "b", "c", "d", "tx", "ty"), LD),
    SPHERE: {"center": TRIPLE, "radius": LD},
    CUBOID: {"low": TRIPLE, "high": TRIPLE},
}

# Each entry lists the spelling, a small executable snippet, and overloads.
# A selected overload supplies the result type and a runtime section.
P0, P1, P2 = "(0, 0)", "(1, 0)", "(0, 1)"
EDGE = "segment((0, 0), (1, 0))"
DISK = "circle((0, 0), 1)"
POLYGON = "[(0, 0), (1, 0), (0, 1)]"
CALLS = {
    "tangent_points": ("(circle, p) → vec<tuple<ld,ld>> — 点から引いた接線の接点。円の内部では空",
                       (DISK, "(2, 0)"), {"circle point": (POINTS, "touch")}),
    "common_tangents": ("(a, b) → vec<Line2> — 2円の共通接線。同心なら空",
                        (DISK, "circle((3, 0), 1)"), {"circle circle": (Type("vec", (LINE,)), "tangents")}),
    "incircle": ("(a, b, c) → optional<Circle> — 3点の内接円。一直線なら空",
                 (P0, P1, P2), {"point point point": (Type("optional", (CIRCLE,)), "triangle_disk")}),
    "circumcircle": ("(a, b, c) → optional<Circle> — 3点の外接円。一直線なら空",
                     (P0, P1, P2), {"point point point": (Type("optional", (CIRCLE,)), "triangle_disk")}),
    "rectangle": ("(a, b) → vec<tuple<ld,ld>> — 対角の2点から軸に平行な長方形の頂点列を返す",
                  (P0, "(2, 1)"), {"point point": (POINTS, "box")}),
    "square": ("(corner, side) → vec<tuple<ld,ld>> — 左下から辺長を指定。辺長は0以上",
               (P0, "1"), {"point number": (POINTS, "box")}),
    "bounding_rectangle": ("(shape) → vec<tuple<ld,ld>> — 点列・線分・円を覆う最小の軸平行長方形",
                           (POLYGON,), {"polygon": (POINTS, "box"), "segment": (POINTS, "segment_box"),
                                        "circle": (POINTS, "disk_box")}),
    "identity_transform": ("() → Affine2 — 位置を変えない変換", (), {"": (AFFINE, "affine")}),
    "translation_transform": ("(dx, dy) / translation_transform(delta) → Affine2 — 平行移動",
                              ("1", "0"), {"number number": (AFFINE, "affine"), "point": (AFFINE, "affine")}),
    "rotation_transform": ("(angle[, center]) → Affine2 — 反時計回りに回転。ラジアン指定",
                           ("PI / 2",), {"number": (AFFINE, "rotate"), "number point": (AFFINE, "rotate")}),
    "rotation_transform_deg": ("(degrees[, center]) → Affine2 — 反時計回りに回転。度数指定",
                               ("90",), {"number": (AFFINE, "rotate_deg"), "number point": (AFFINE, "rotate_deg")}),
    "scaling_transform": ("(sx, sy[, center]) → Affine2 — xとyの倍率を指定して伸縮",
                          ("2", "2"), {"number number": (AFFINE, "stretch"),
                                       "number number point": (AFFINE, "stretch")}),
    "shear_transform": ("(sx, sy) → Affine2 — (x + sx*y, y + sy*x) に写す",
                        ("1", "0"), {"number number": (AFFINE, "stretch")}),
    "compose_transform": ("(outer, inner) → Affine2 — inner の後に outer を適用",
                          ("translation_transform(1, 0)", "rotation_transform_deg(90)"),
                          {"affine affine": (AFFINE, "compose")}),
    "inverse_transform": ("(transform) → optional<Affine2> — 逆変換。特異なときは空",
                          ("identity_transform()",), {"affine": (Type("optional", (AFFINE,)), "inverse")}),
    "apply_transform": ("(transform, value) → T — 点・点列・直線・線分を変換。円は相似変換に対応",
                        ("rotation_transform_deg(90)", P1),
                        {"affine point": (POINT, "affine"), "affine polygon": (POINTS, "affine_points"),
                         "affine line": (LINE, "affine_edge"), "affine segment": (SEGMENT, "affine_edge"),
                         "affine circle": (CIRCLE, "affine_disk")}),
    "polar_point": ("(r, angle) → tuple<ld,ld> — 極座標から点を作る。ラジアン指定",
                    ("1", "PI / 2"), {"number number": (POINT, "polar")}),
    "polar_point_deg": ("(r, degrees) → tuple<ld,ld> — 極座標から点を作る。度数指定",
                        ("1", "90"), {"number number": (POINT, "polar_deg")}),
    "to_polar": ("(p) → tuple<ld,ld> — 原点からの距離と偏角。ラジアンで返す",
                 (P1,), {"point": (POINT, "polar")}),
    "to_polar_deg": ("(p) → tuple<ld,ld> — 原点からの距離と偏角。度数で返す",
                     (P1,), {"point": (POINT, "polar_deg")}),
    "sphere": ("(center, radius) → Sphere — 3次元の中心と非負の半径から球を作る",
               ("(0, 0, 0)", "1"), {"point3 number": (SPHERE, "sphere")}),
    "cuboid": ("(a, b) → Cuboid — 対角の2点から軸に平行な直方体を作る",
               ("(0, 0, 0)", "(1, 2, 3)"), {"point3 point3": (CUBOID, "cuboid")}),
    "volume": ("(solid) → ld — 球・直方体の体積", ("sphere((0, 0, 0), 1)",),
               {"sphere": (LD, "sphere_measure"), "cuboid": (LD, "cuboid_measure")}),
    "surface_area": ("(solid) → ld — 球・直方体の表面積", ("cuboid((0, 0, 0), (1, 2, 3))",),
                     {"sphere": (LD, "sphere_measure"), "cuboid": (LD, "cuboid_measure")}),
    **{name: ("(angle) → ld — ラジアンから" + label + "を計算", ("0",), {})
       for name, label in (("sin", "正弦"), ("cos", "余弦"), ("tan", "正接"))},
    **{name: ("(x) → ld — " + label + "をラジアンで返す", ("0",), {})
       for name, label in (("asin", "逆正弦"), ("acos", "逆余弦"), ("atan", "逆正接"))},
    "atan2": ("(y, x) → ld — (x, y) の偏角をラジアンで返す", ("0", "1"), {}),
    "sqrt": ("(x) → ld — 0以上の数の平方根", ("2",), {"number": (LD, "root")}),
    "law_of_cosines_side": ("(a, b, C) → ld — 2辺と間の角から対辺 c を求める。角はラジアン",
                            ("3", "4", "PI / 2"), {"number number number": (LD, "cosine_rule")}),
    "law_of_cosines_angle": ("(a, b, c) → ld — 3辺から c の対角をラジアンで求める",
                             ("3", "4", "5"), {"number number number": (LD, "cosine_rule")}),
    "law_of_sines_side": ("(a, A, B) → ld — 辺 a と2つの角から辺 b を求める。角はラジアン",
                          ("1", "PI / 6", "PI / 2"), {"number number number": (LD, "sine_rule")}),
    "law_of_sines_angle": ("(a, b, A) → ld — 辺 b の対角の主値をラジアンで返す。0以上 π/2 以下",
                           ("2", "1", "PI / 2"), {"number number number": (LD, "sine_rule")}),
    "law_of_cosines_side_deg": ("(a, b, C) → ld — 2辺と間の角から対辺 c を求める。角は度数",
                                ("3", "4", "90"), {"number number number": (LD, "cosine_rule_deg")}),
    "law_of_cosines_angle_deg": ("(a, b, c) → ld — 3辺から c の対角を度数で求める",
                                 ("3", "4", "5"), {"number number number": (LD, "cosine_rule_deg")}),
    "law_of_sines_side_deg": ("(a, A, B) → ld — 辺 a と2つの角から辺 b を求める。角は度数",
                              ("3", "30", "90"), {"number number number": (LD, "sine_rule_deg")}),
    "law_of_sines_angle_deg": ("(a, b, A) → ld — 辺 b の対角の主値を度数で返す。0度以上90度以下",
                               ("2", "1", "90"), {"number number number": (LD, "sine_rule_deg")}),
    "line": ("(a, b) / line(A, B, C) → Line2 — 異なる2点を通る直線、または Ax + By + C = 0",
             (P0, P1), {"point point": (LINE, "linear"), "number number number": (LINE, "equation")}),
    "segment": ("(a, b) → Segment2 — 両端を含む線分。同じ点を2回渡してもよい",
                (P0, P1), {"point point": (SEGMENT, "linear")}),
    "line_coefficients": ("(line) → tuple<ld,ld,ld> — 法線の長さを1にした直線の係数 A, B, C",
                          ("line((0, 0), (1, 0))",), {"line": (TRIPLE, "equation")}),
    "segment_length": ("(segment) → ld — 線分の長さ", (EDGE,), {"segment": (LD, "linear")}),
    "circle": ("(center, radius) → Circle — 中心と非負の半径から円を作る",
               (P0, "1"), {"point number": (CIRCLE, "disk")}),
    "contains_point": ("(shape, p) → bool — 境界を含めて調べる", (DISK, P1),
                       {"edge point": (BOOL, "edge_distance"), "circle point": (BOOL, "disk_distance"),
                        "polygon point": (BOOL, "inside"), "sphere point3": (BOOL, "sphere_gap"),
                        "cuboid point3": (BOOL, "cuboid_gap")}),
    "point_shape_distance": ("(p, shape) → ld — 点から図形への最短距離。内部は0", (P2, EDGE),
                             {"point edge": (LD, "edge_distance"), "point circle": (LD, "disk_distance"),
                              "point polygon": (LD, "inside"), "point3 sphere": (LD, "sphere_gap"),
                              "point3 cuboid": (LD, "cuboid_gap")}),
    "intersection_points": ("(a, b) → vec<tuple<ld,ld>> — 境界の交点を辞書順で返す。重なる線分は両端",
                            (EDGE, DISK), {}),
    "intersects": ("(a, b) → bool — 内部と境界を含めて共通部分を調べる", (EDGE, DISK), {}),
    "shape_distance": ("(a, b) → ld — 図形間の最短距離。内部を含めて重なるときは0", (EDGE, DISK), {}),
    "area": ("(shape) → ld — 面積", (DISK,), {"edge": (LD, "linear"), "circle": (LD, "disk_measure"),
                                   "polygon": (LD, "polygon_measure")}),
    "perimeter": ("(shape) → ld — 周長", (DISK,), {"segment": (LD, "linear"), "circle": (LD, "disk_measure"),
                                            "polygon": (LD, "perimeter")}),
    "centroid": ("(shape) → tuple<ld,ld> — 重心", (DISK,), {"circle": (POINT, "disk_measure"), "polygon": (POINT, "polygon_measure")}),
}
# Both operand orders are accepted. Swap only the materialized arguments.
BINARY = {
    "edge edge": ("edge_hits", "edge_gap"),
    "edge circle": ("disk_hits", "edge_disk_gap"),
    "circle circle": ("disk_cross", "disk_gap"),
    "polygon edge": ("poly_edge_hits", "poly_edge_gap"),
    "polygon circle": ("poly_disk_hits", "poly_disk_gap"),
    "polygon polygon": ("poly_hits", "poly_gap"),
    "sphere sphere": (None, "sphere_gap"),
    "cuboid cuboid": (None, "cuboid_gap"),
    "sphere cuboid": (None, "solid_gap"),
}
for domains, (hits, distances) in BINARY.items():
    if hits:
        CALLS["intersection_points"][2][domains] = (POINTS, hits)
    CALLS["shape_distance"][2][domains] = (LD, distances)
    CALLS["intersects"][2][domains] = (BOOL, distances)

HELP = {name: name + text for name, (text, _, _) in CALLS.items()}


def domain(compiler, typ):
    if typ in (*INTEGER_TYPES, F64, LD):
        return "number"
    if typ in ROLES:
        return ROLES[typ]
    if typ.name == "vec" and compiler.point_coordinates(typ.args[0]):
        child = domain(compiler, typ.args[0])
        if child == "point":
            return "polygon"
    for dimensions, role in ((2, "point"), (3, "point3")):
        coordinates = compiler.point_coordinates(typ, dimensions)
        if coordinates and all(t in (*INTEGER_TYPES, F64, LD) for t in coordinates):
            return role
    return "invalid"


def output(compiler, value):
    """Show a shape like a tuple of its read-only fields, including in trace."""
    sequence = value.type.name == "vec"
    shape = value.type.args[0] if sequence else value.type
    fields = FIELDS[shape]
    row = Type("tuple", tuple(fields.values()))

    def unpack(code):
        return row.cpp() + "{" + ", ".join(f"{code}.{field}" for field in fields) + "}"

    if not sequence:
        return compiler.ordered([value], row, lambda names: unpack(names[0]), borrow=True)
    result = Type("vec", (row,))
    return compiler.ordered([value], result, lambda names:
        f"([&]() {{ {result.cpp()} out; out.reserve({names[0]}.size()); "
        f"for (const auto& shape : {names[0]}) out.push_back({unpack('shape')}); return out; }}())", borrow=True)


def _argument(name, typ, role):
    """Normalize checked coordinates. The enclosing ordered call owns the inputs."""
    ns = "kuma_gen_geometry::"
    if role == "number":
        return f"{ns}number({name})"
    if role == "polygon":
        if typ == POINTS:
            # The snapshot already has the runtime type. Check even a
            # one-element vector, but do not allocate another point array.
            return (f"([&]() -> const auto& {{ for (auto [u,v] : {name}) {{ "
                    f"{ns}number(u); {ns}number(v); }} return {name}; }}())")
        point = _argument("p", typ.args[0], "point")
        return (f"([&]() {{ {ns}Points out; out.reserve({name}.size()); "
                f"for (const auto& p : {name}) out.push_back({point}); return out; }}())")
    if role in ("point", "point3"):
        dim = 2 if role == "point" else 3
        access = (lambda i: f"std::get<{i}>({name})") if typ.name in ("tuple", "pair") else (
            lambda i: f"{name}[{i}]")
        make = "point" if dim == 2 else "point3"
        result = ns + make + "(" + ", ".join(access(i) for i in range(dim)) + ")"
        if typ.name == "vec":
            result = (f'([&]() {{ if ({name}.size() != {dim}) throw std::invalid_argument('
                      f'"geometry: expected {dim} coordinates"); return {result}; }}())')
        return result
    return name


def lower(compiler, node):
    name = node.value
    if name in ("sin", "cos", "tan"):
        return compiler.angle_scalar(node)
    if name in ("asin", "acos", "atan", "atan2"):
        return compiler.inverse_angle(node)
    signature, _, overloads = CALLS[name]
    usage = name + signature.split(" → ", 1)[0]
    if node.extra.get("kwargs") or node.extra.get("pointer"):
        compiler.fail(f"{usage} の順に位置引数で指定してください", node)
    values = [compiler.expr(child) for child in node.children]
    roles = [domain(compiler, v.type) for v in values]
    if name in ("sphere", "cuboid") or any(v.type in (SPHERE, CUBOID) for v in values):
        roles = ["point3" if role == "point" and v.type.name == "vec" else role
                 for v, role in zip(values, roles)]
    order = list(range(len(values)))
    match = overloads.get(" ".join(roles))
    if not match:
        shapes = ["edge" if role in ("line", "segment") else role for role in roles]
        match = overloads.get(" ".join(shapes))
        if not match and name in ("intersection_points", "shape_distance", "intersects"):
            match = overloads.get(" ".join(reversed(shapes)))
            order.reverse()
    if not match:
        actual = ", ".join(str(v.type) for v in values)
        compiler.fail(f"{usage} の引数を確認してください。受け取った型は ({actual}) です", node)
    result, section = match
    compiler.geometry_sections.add(section)

    def call(names):
        args = [_argument(names[i], values[i].type, roles[i]) for i in order]
        return f"kuma_gen_geometry::{name}(" + ", ".join(args) + ")"

    return compiler.ordered(values, result, call, borrow=len(values) == 1 and values[0].lvalue, snapshot=True)


@cache
def _sections():
    text = Path(__file__).with_suffix(".hpp").read_text(encoding="utf-8")
    sections = {}
    for block in text.split("\n//% ")[1:]:
        header, body = block.split("\n", 1)
        name, *requires = header.split()
        if name in sections or not set(requires) <= sections.keys():
            raise ValueError(f"invalid geometry section: {header}")
        sections[name] = (requires, body.strip())
    return sections


def render(selected):
    sections = _sections()
    needed = set(selected)
    for name in reversed(sections):
        if name in needed:
            needed.update(sections[name][0])
    if not needed <= sections.keys():
        raise ValueError(f"missing geometry section: {needed - sections.keys()}")
    body = "\n".join(text for name, (_, text) in sections.items() if name in needed)
    return "namespace kuma_gen_geometry {\n" + body + "\n}"
