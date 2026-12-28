//! Checked geometry runtime sections in dependency order.
//! Source v2_geometry.hpp, SHA256 fd42dbd1bfb4d0d60badad959d7a94f21fbb542dd0b226fe262b508a270b9bb6.
#[rustfmt::skip]
pub(super) const SECTIONS: &[(&str, &[&str], &str)] = &[
    ("scalar", &[], r##"using R = long double;
inline R number(R value) {
    if (!std::isfinite(value)) throw std::domain_error("geometry: values must be finite");
    return value;
}
inline R checked(R value) {
    if (!std::isfinite(value)) throw std::overflow_error("geometry: result out of range");
    return value;
}
inline R tolerance(R scale) {
    return ::EPS * std::min(1.0L, scale) + (8 * std::numeric_limits<R>::epsilon()) * scale;
}
inline R radius_value(R value) {
    if (value < 0) throw std::domain_error("geometry: radius must be nonnegative");
    return number(value);
}"##),
    ("base", &["scalar"], r##"using P = std::tuple<R, R>;
using Points = std::vector<P>;
inline P point(R a, R b) { return {number(a), number(b)}; }
inline R x(P p) { return std::get<0>(p); }
inline R y(P p) { return std::get<1>(p); }"##),
    ("vector", &["base"], r##"inline P sub(P a, P b) { return {checked(x(a)-x(b)), checked(y(a)-y(b))}; }
inline P move_by(P p, P v, R k) {
    return {checked(std::fma(k, x(v), x(p))), checked(std::fma(k, y(v), y(p)))};
}
inline R norm(P a) { return checked(std::hypot(x(a), y(a))); }
inline R dist(P a, P b) { return norm(sub(a, b)); }
inline P unit(P v, R length) { return {x(v)/length, y(v)/length}; }
inline P normal(P v) { return {-y(v), x(v)}; }
inline R dot(P a, P b) { return checked(std::fma(x(a), x(b), y(a)*y(b))); }
inline R det(P a, P b) {
    const R q = y(a)*x(b);
    return checked(std::fma(x(a), y(b), -q) - std::fma(y(a), x(b), -q));
}
inline Points ordered_pair(P a, P b) {
    if (a == b) return {a};
    return a < b ? Points{a,b} : Points{b,a};
}"##),
    ("linear", &["vector"], r##"struct Line2 { P a{0,0}, b{1,0}; bool operator==(const Line2&) const = default; };
struct Segment2 { P a, b; bool operator==(const Segment2&) const = default; };
inline Line2 line(P a, P b) {
    if (a == b) throw std::domain_error("line: expected two distinct points");
    return {a, b};
}
inline Segment2 segment(P a, P b) { return {a, b}; }
inline R segment_length(Segment2 s) { return dist(s.a, s.b); }
inline R perimeter(Segment2 s) { return segment_length(s); }
inline R area(Line2) { return 0; }
inline R area(Segment2) { return 0; }"##),
    ("equation", &["linear"], r##"inline Line2 line(R a, R b, R c) {
    const R m = std::max(std::abs(a), std::abs(b));
    if (m == 0) throw std::domain_error("line: zero normal");
    const R d = std::hypot(a/m, b/m);
    const P n{(a/m)/d, (b/m)/d};
    const R h = checked(-(c/d)/m);
    const P p = move_by(P{}, n, h);
    return line(p, move_by(p, normal(n), std::max(1.0L, std::abs(h))));
}
inline std::tuple<R,R,R> line_coefficients(Line2 l) {
    const P v = sub(l.b,l.a), n = unit(normal(v), -norm(v));
    return {x(n), y(n), -dot(n,l.a)};
}"##),
    ("disk", &["base"], r##"struct Circle { P center; R radius{}; bool operator==(const Circle&) const = default; };
inline Circle circle(P center, R radius) { return {center, radius_value(radius)}; }"##),
    ("disk_measure", &["disk"], r##"inline R area(Circle c) { return checked(::PI * c.radius * c.radius); }
inline R perimeter(Circle c) { return checked(2 * ::PI * c.radius); }
inline P centroid(Circle c) { return c.center; }"##),
    ("edge_distance", &["linear"], r##"struct Axis {
    P a, b, u;
    R len;
    bool bounded;
    template<class Edge> explicit Axis(const Edge& e) : a(e.a), b(e.b), len(dist(a,b)),
        bounded(std::is_same_v<Edge, Segment2>) {
        if (len != 0) u = unit(sub(b,a), len);
    }
    P snap(P p) const {
        if (!bounded) return p;
        const auto delta = [&](P q) {
            return std::max(std::abs(x(p)-x(q)),std::abs(y(p)-y(q)));
        };
        // Adjacent polygon edges should return the same stored vertex. Limit
        // the correction to roundoff, not the user's geometric tolerance.
        const R gap_a = delta(a), gap_b = delta(b);
        const R scale = std::min(len, std::max({1.0L,std::abs(x(p)),std::abs(y(p))}));
        if (std::min(gap_a,gap_b) <= 16*std::numeric_limits<R>::epsilon()*scale)
            return gap_a < gap_b ? a : b;
        return p;
    }
    R side(P offset) const {
        const R d = det(u,offset);
        // A long horizontal line gives no cancellation in its y component.
        // Scaling tolerance by the full line length would swallow nearby lines.
        const R scale = std::max(std::abs(x(u)*y(offset)), std::abs(y(u)*x(offset)));
        return std::abs(d) <= ::EPS * std::min(1.0L, len)
                              + 8 * std::numeric_limits<R>::epsilon() * scale ? 0 : d;
    }
    bool within(P p) const {
        if (!bounded) return true;
        const R eps = ::EPS * std::min(1.0L,len);
        return dot(sub(p,a),u) >= -eps && dot(sub(p,b),u) <= eps;
    }
    R distance(P p) const {
        if (len == 0) return dist(a,p);
        const P from_a = sub(p,a), from_b = sub(p,b);
        if (bounded && dot(from_a,u) <= 0) return norm(from_a);
        if (bounded && dot(from_b,u) >= 0) return norm(from_b);
        return std::abs(side(std::abs(dot(from_a,u)) < std::abs(dot(from_b,u)) ? from_a : from_b));
    }
};
template<class Edge> inline R point_shape_distance(P p, Edge e) { return Axis(e).distance(p); }
template<class Edge> inline bool contains_point(Edge e, P p) { return Axis(e).distance(p) == 0; }"##),
    ("edge_hits", &["edge_distance"], r##"inline Points crossings(const Axis& a, const Axis& b) {
    if (a.len == 0) return b.distance(a.a) == 0 ? Points{a.a} : Points{};
    if (b.len == 0) return a.distance(b.a) == 0 ? Points{b.a} : Points{};
    const P delta = sub(b.a, a.a);
    const R denominator = det(a.u, b.u);
    if (std::abs(denominator) <= 4 * std::numeric_limits<R>::epsilon()) {
        if (!a.bounded && !b.bounded) return {};
        if (a.side(delta) != 0) return {};
        if (!a.bounded) return ordered_pair(b.a,b.b);
        if (!b.bounded) return ordered_pair(a.a,a.b);
        P lo = std::max(std::min(a.a,a.b), std::min(b.a,b.b));
        P hi = std::min(std::max(a.a,a.b), std::max(b.a,b.b));
        if (hi < lo) return {};
        return ordered_pair(lo,hi);
    }
    // Test both endpoints, not a parameter measured from only one end.
    // A long segment can make len + 1 indistinguishable from len.
    const R h0 = b.side(sub(a.a,b.a)), h1 = b.side(sub(a.b,b.a));
    const R k0 = -a.side(delta), k1 = -a.side(sub(b.b,a.a));
    const auto same = [](R x, R y) { return (x < 0 && y < 0) || (x > 0 && y > 0); };
    if ((a.bounded && same(h0,h1)) || (b.bounded && same(k0,k1))) return {};
    // Start from the endpoint nearest the crossing to limit cancellation.
    P p = a.a, u = a.u;
    R h = h0;
    const auto consider = [&](P q, P v, R t) {
        if (std::abs(t) < std::abs(h)) { p = q; u = v; h = t; }
    };
    consider(a.b,a.u,h1);
    consider(b.a,b.u,k0);
    consider(b.b,b.u,k1);
    return {a.snap(b.snap(move_by(p,u,h/denominator)))};
}
template<class A, class B> inline Points intersection_points(A a, B b) {
    return crossings(Axis(a), Axis(b));
}"##),
    ("edge_gap", &["edge_hits"], r##"template<class A, class B> inline R shape_distance(A a, B b) {
    const Axis u(a), v(b);
    if (!crossings(u,v).empty()) return 0;
    if (!u.bounded) return std::min(u.distance(v.a),u.distance(v.b));
    if (!v.bounded) return std::min(v.distance(u.a),v.distance(u.b));
    return std::min({u.distance(v.a),u.distance(v.b),v.distance(u.a),v.distance(u.b)});
}
template<class A, class B> inline bool intersects(A a, B b) { return shape_distance(a,b) == 0; }"##),
    ("disk_distance", &["disk", "vector"], r##"inline R excess(R d, R r) { return d - r <= tolerance(std::max(d,r)) ? 0 : d-r; }
inline R point_shape_distance(P p, Circle c) { return excess(dist(p,c.center), c.radius); }
inline bool contains_point(Circle c, P p) { return point_shape_distance(p,c) == 0; }"##),
    ("disk_gap", &["disk_distance"], r##"inline R shape_distance(Circle a, Circle b) {
    const R d = dist(a.center,b.center);
    const R gap = d - a.radius - b.radius;
    return gap <= tolerance(d) ? 0 : gap;
}
inline bool intersects(Circle a, Circle b) { return shape_distance(a,b) == 0; }"##),
    ("edge_disk_gap", &["edge_distance", "disk_distance"], r##"template<class Edge> inline R shape_distance(Edge e, Circle c) {
    return excess(Axis(e).distance(c.center), c.radius);
}
template<class Edge> inline bool intersects(Edge e, Circle c) { return shape_distance(e,c) == 0; }"##),
    ("disk_hits", &["edge_distance", "disk"], r##"template<class Edge> inline Points intersection_points(Edge e, Circle c) {
    const Axis axis(e);
    const P off = sub(c.center,e.a);
    if (axis.len == 0) {
        const R d = norm(off);
        return std::abs(d-c.radius) <= tolerance(std::max(d,c.radius)) ? Points{e.a} : Points{};
    }
    const R offset = det(axis.u,off), h = std::abs(offset);
    const R eps = tolerance(std::max(h,c.radius));
    if (h-c.radius > eps) return {};
    // Work from the foot. Adding a small chord to a large line parameter
    // can round both intersections to the same point.
    const P foot = move_by(c.center,normal(axis.u),-offset);
    if (c.radius-h <= eps) return axis.within(foot) ? Points{axis.snap(foot)} : Points{};
    const R ratio = h/c.radius;
    const R delta = c.radius * std::sqrt((1-ratio)*(1+ratio));
    const P a = axis.snap(move_by(foot,axis.u,-delta)), b = axis.snap(move_by(foot,axis.u,delta));
    const bool first = axis.within(a), second = axis.within(b);
    if (first && second) return ordered_pair(a,b);
    if (first || second) return {first ? a : b};
    return {};
}"##),
    ("disk_cross", &["disk", "vector"], r##"inline Points intersection_points(Circle a, Circle b) {
    const P diff = sub(b.center,a.center);
    const R d = norm(diff), r = a.radius, s = b.radius;
    if (d == 0) return r == 0 && s == 0 ? Points{a.center} : Points{};
    const R scale = std::max({d,r,s}), eps = tolerance(scale);
    if (d-r-s > eps || std::abs(r-s)-d > eps) return {};
    const P u = unit(diff,d);
    if (r == 0 || s == 0) return {r == 0 ? a.center : b.center};
    // Rounding near the outer and inner tangencies should not produce NaN.
    if (std::abs(d-r-s) <= eps) return {move_by(a.center,u,r)};
    if (r != s && std::abs(d-std::abs(r-s)) <= eps)
        return {move_by(a.center,u,r > s ? r : -r)};
    const R along = d/2 + ((r-s)/d)*(r/2+s/2);
    const P foot = move_by(a.center,u,along);
    const R t = std::min(1.0L,std::abs(along)/r);
    const R height = r*std::sqrt((1-t)*(1+t));
    return ordered_pair(move_by(foot,normal(u),height),move_by(foot,normal(u),-height));
}"##),
    ("touch", &["disk", "vector"], r##"inline Points tangent_points(Circle c, P p) {
    if (c.radius == 0) return {c.center};
    const P v = sub(p,c.center);
    const R d = norm(v), eps = tolerance(std::max(d,c.radius));
    if (c.radius-d > eps) return {};
    if (d-c.radius <= eps) return {p};
    const P u = unit(v,d);
    const R t = c.radius/d;
    const P foot = move_by(c.center,u,c.radius*t);
    const R h = c.radius*std::sqrt((1-t)*(1+t));
    return ordered_pair(move_by(foot,normal(u),h), move_by(foot,normal(u),-h));
}"##),
    ("tangents", &["disk", "linear"], r##"inline std::vector<Line2> common_tangents(Circle a, Circle b) {
    const P v = sub(b.center,a.center);
    const R d = norm(v);
    if (d == 0) return {};
    if (a.radius == 0 && b.radius == 0) return {line(a.center,b.center)};
    const P u = unit(v,d);
    std::vector<Line2> result;
    for (int sign : {1,-1}) {
        if (sign < 0 && (a.radius == 0 || b.radius == 0)) break;
        const R cos = sign > 0 ? (a.radius-b.radius)/d : a.radius/d+b.radius/d;
        if (std::abs(cos) > 1 + ::EPS) continue;
        const R co = 1-std::abs(cos) <= ::EPS ? std::copysign(1.0L,cos) : cos;
        const R si = std::sqrt((1-co)*(1+co));
        for (int side : {1,-1}) {
            const P n = move_by(move_by(P{},u,co),normal(u),side*si);
            const P p = move_by(a.center,n,a.radius);
            const R span = std::max({1.0L,std::abs(x(p)),std::abs(y(p))});
            result.push_back(line(p,move_by(p,normal(n),span)));
            if (si == 0) break;
        }
    }
    return result;
}"##),
    ("triangle_disk", &["disk", "vector"], r##"inline std::optional<Circle> circumcircle(P a, P b, P c) {
    const P ab = sub(b,a), ac = sub(c,a);
    const R d = norm(ab), e = norm(ac);
    if (d == 0 || e == 0) return {};
    const P u = unit(ab,d), v = unit(ac,e);
    const R si = det(u,v);
    if (std::abs(si) <= ::EPS) return {};
    const R h = std::fma(-d/2,dot(u,v),e/2)/si;
    const P center = move_by(move_by(a,u,d/2),normal(u),h);
    return circle(center,checked(std::hypot(d/2,h)));
}
inline std::optional<Circle> incircle(P a, P b, P c) {
    const P ab = sub(b,a), ac = sub(c,a);
    const R d = norm(ab), e = norm(ac), f = dist(b,c);
    if (d == 0 || e == 0) return {};
    const R si = std::abs(det(unit(ab,d),unit(ac,e)));
    if (si <= ::EPS) return {};
    const R m = std::max({d,e,f});
    const R sum = d/m + e/m + f/m;
    const R wb = (e/m)/sum, wc = (d/m)/sum;
    return circle(move_by(move_by(a,ab,wb),ac,wc),d*wb*si);
}"##),
    ("box", &["base"], r##"inline Points rectangle(P a, P b) {
    const auto [l,r] = std::minmax({x(a),x(b)});
    const auto [bottom,top] = std::minmax({y(a),y(b)});
    return {{l,bottom},{r,bottom},{r,top},{l,top}};
}
inline Points square(P corner, R side) {
    if (side < 0) throw std::domain_error("square: side must be nonnegative");
    return rectangle(corner, point(checked(x(corner)+side), checked(y(corner)+side)));
}
inline Points bounding_rectangle(const Points& ps) {
    if (ps.empty()) return {};
    auto [l,b] = ps.front();
    R r = l, t = b;
    for (auto [u,v] : ps) {
        l = std::min(l,u); r = std::max(r,u);
        b = std::min(b,v); t = std::max(t,v);
    }
    return rectangle({l,b}, {r,t});
}"##),
    ("segment_box", &["box", "linear"], r##"inline Points bounding_rectangle(Segment2 s) { return rectangle(s.a,s.b); }"##),
    ("disk_box", &["box", "disk"], r##"inline Points bounding_rectangle(Circle c) {
    const auto [u,v] = c.center;
    return rectangle(point(u-c.radius,v-c.radius),point(u+c.radius,v+c.radius));
}"##),
    ("sum", &["scalar"], r##"struct Sum {
    R value{}, correction{};
    void add(R v) {
        const R next = checked(value + v);
        correction += std::abs(value) >= std::abs(v) ? (value-next)+v : (v-next)+value;
        value = next;
    }
    R total() const { return checked(value + correction); }
};"##),
    ("perimeter", &["vector", "sum"], r##"inline R perimeter(const Points& ps) {
    Sum sum;
    for (std::size_t i=0; i<ps.size(); ++i) sum.add(dist(ps[i],ps[(i+1)%ps.size()]));
    return sum.total();
}"##),
    ("polygon_measure", &["vector", "sum"], r##"struct Moments {
    P origin;
    R scale{}, twice{}, mx{}, my{};
    explicit Moments(const Points& ps, bool center) : origin(ps.front()) {
        // Shift before multiplying. Normalize to prevent spurious overflow in
        // the centroid of polygons with very large or very small coordinates.
        for (P p : ps) {
            const auto [dx,dy] = sub(p,origin);
            scale = std::max({scale,std::abs(dx),std::abs(dy)});
        }
        if (scale == 0) return;
        Sum area, sx, sy;
        R weight = 0;
        P a{};
        for (P p : ps) {
            const P b = unit(sub(p,origin),scale);
            const R z = det(a,b);
            area.add(z);
            if (center) {
                weight += std::abs(z);
                sx.add((x(a)+x(b))*z); sy.add((y(a)+y(b))*z);
            }
            a = b;
        }
        twice = area.total();
        if (!center) return;
        if (std::abs(twice) > 8*std::numeric_limits<R>::epsilon()*weight) {
            mx = sx.total()/(3*twice); my = sy.total()/(3*twice);
        } else {
            // A collinear polygon has zero area. Use its vertex mean.
            Sum ax, ay;
            const auto n = ps.size() - (ps.size() > 1 && ps.front() == ps.back());
            for (std::size_t i=0; i<n; ++i) {
                const P v = unit(sub(ps[i],origin),scale);
                ax.add(x(v)); ay.add(y(v));
            }
            mx = ax.total()/n; my = ay.total()/n;
        }
    }
};
inline R area(const Points& ps) {
    if (ps.size() < 3) return 0;
    const Moments m(ps,false);
    return checked(std::abs(m.twice)/2*m.scale*m.scale);
}
inline P centroid(const Points& ps) {
    if (ps.empty()) throw std::invalid_argument("centroid: empty polygon");
    const Moments m(ps,true);
    return move_by(m.origin,P{m.mx,m.my},m.scale);
}"##),
    ("boundary", &["linear"], r##"template<class Visit> inline void edges(const Points& ps, Visit visit) {
    const std::size_t count = ps.size() == 2 ? 1 : ps.size();
    for (std::size_t i=0; i<count; ++i)
        if (!visit(segment(ps[i], ps[(i+1)%ps.size()]))) break;
}"##),
    ("inside", &["boundary", "edge_distance"], r##"inline R point_shape_distance(P p, const Points& ps) {
    if (ps.empty()) throw std::invalid_argument("point_shape_distance: empty polygon");
    bool inside = false;
    R nearest = std::numeric_limits<R>::infinity();
    edges(ps,[&](Segment2 e) {
        const Axis axis(e);
        nearest = std::min(nearest,axis.distance(p));
        if (nearest == 0) return false;
        // Count a vertex only once when the ray crosses it.
        if ((y(e.a) > y(p)) != (y(e.b) > y(p)) &&
            (axis.side(sub(p,e.a)) > 0) == (y(e.b) > y(e.a))) inside = !inside;
        return true;
    });
    return inside ? 0 : nearest;
}
inline bool contains_point(const Points& ps, P p) {
    return !ps.empty() && point_shape_distance(p,ps) == 0;
}"##),
    ("unique_hits", &["boundary"], r##"inline Points distinct(Points out) {
    std::sort(out.begin(),out.end());
    out.erase(std::unique(out.begin(),out.end()),out.end());
    return out;
}
template<class F> inline Points collect(const Points& ps, F hit) {
    Points out;
    edges(ps,[&](Segment2 e) {
        for (P p : hit(e)) out.push_back(p);
        return true;
    });
    return distinct(std::move(out));
}"##),
    ("poly_edge_hits", &["unique_hits", "edge_hits"], r##"template<class Edge> inline Points intersection_points(const Points& ps, Edge other) {
    return collect(ps,[&](Segment2 e) { return crossings(Axis(e),Axis(other)); });
}"##),
    ("poly_disk_hits", &["unique_hits", "disk_hits"], r##"inline Points intersection_points(const Points& ps, Circle c) {
    return collect(ps,[&](Segment2 e) { return intersection_points(e,c); });
}"##),
    ("poly_hits", &["poly_edge_hits"], r##"inline Points intersection_points(const Points& ps, const Points& qs) {
    return collect(ps,[&](Segment2 e) { return intersection_points(qs,e); });
}"##),
    ("poly_edge_gap", &["inside", "edge_gap"], r##"template<class Edge> inline R shape_distance(const Points& ps, Edge e) {
    if (ps.empty()) throw std::invalid_argument("shape_distance: empty polygon");
    if (contains_point(ps,e.a)) return 0;
    R best = std::numeric_limits<R>::infinity();
    edges(ps,[&](Segment2 side) {
        best = std::min(best,shape_distance(side,e));
        return best != 0;
    });
    return best;
}
template<class Edge> inline bool intersects(const Points& ps, Edge e) {
    return !ps.empty() && shape_distance(ps,e) == 0;
}"##),
    ("poly_disk_gap", &["inside", "disk_distance"], r##"inline R shape_distance(const Points& ps, Circle c) {
    return excess(point_shape_distance(c.center,ps),c.radius);
}
inline bool intersects(const Points& ps, Circle c) {
    return !ps.empty() && shape_distance(ps,c) == 0;
}"##),
    ("poly_gap", &["poly_edge_gap"], r##"inline R shape_distance(const Points& ps, const Points& qs) {
    if (ps.empty() || qs.empty()) throw std::invalid_argument("shape_distance: empty polygon");
    if (contains_point(ps,qs.front()) || contains_point(qs,ps.front())) return 0;
    R best = std::numeric_limits<R>::infinity();
    edges(ps,[&](Segment2 a) {
        edges(qs,[&](Segment2 b) {
            best = std::min(best,shape_distance(a,b));
            return best != 0;
        });
        return best != 0;
    });
    return best;
}
inline bool intersects(const Points& ps, const Points& qs) {
    return !ps.empty() && !qs.empty() && shape_distance(ps,qs) == 0;
}"##),
    ("angles", &["base"], r##"inline P direction_deg(R angle) {
    const R deg = std::remainder(angle,360.0L);
    if (deg == 0) return {1,0};
    if (deg == 90) return {0,1};
    if (deg == -90) return {0,-1};
    if (std::abs(deg) == 180) return {-1,0};
    const R t = deg*(::PI/180);
    return {std::cos(t),std::sin(t)};
}"##),
    ("polar", &["vector"], r##"inline P polar_point(R r, R angle) {
    radius_value(r);
    return point(r*std::cos(angle), r*std::sin(angle));
}
inline P to_polar(P p) {
    const R r = norm(p);
    return {r, r == 0 ? 0 : std::atan2(y(p),x(p))};
}"##),
    ("polar_deg", &["polar", "angles"], r##"inline P polar_point_deg(R r, R deg) {
    return move_by(P{},direction_deg(deg),radius_value(r));
}
inline P to_polar_deg(P p) {
    auto [r,t] = to_polar(p);
    return {r,t*(180/::PI)};
}"##),
    ("affine", &["base"], r##"struct Affine2 {
    R a{1}, b{}, c{}, d{1}, tx{}, ty{};
    bool operator==(const Affine2&) const = default;
};
inline Affine2 identity_transform() { return {}; }
inline Affine2 translation_transform(R dx, R dy) { return {1,0,0,1,dx,dy}; }
inline Affine2 translation_transform(P delta) { return translation_transform(x(delta),y(delta)); }
inline P apply_transform(Affine2 t, P p) {
    return {checked(std::fma(t.a,x(p),std::fma(t.b,y(p),t.tx))),
            checked(std::fma(t.c,x(p),std::fma(t.d,y(p),t.ty)))};
}"##),
    ("about", &["affine"], r##"inline Affine2 about(Affine2 t, P pivot) {
    const P q = apply_transform(t,pivot);
    t.tx = checked(x(pivot)-x(q)); t.ty = checked(y(pivot)-y(q));
    return t;
}"##),
    ("rotate", &["about"], r##"inline Affine2 rotation_transform(R rad, P pivot = {}) {
    const R a = std::cos(rad), c = std::sin(rad);
    return about({a,-c,c,a},pivot);
}"##),
    ("rotate_deg", &["about", "angles"], r##"inline Affine2 rotation_transform_deg(R deg, P pivot = {}) {
    const auto [a,c] = direction_deg(deg);
    return about({a,-c,c,a},pivot);
}"##),
    ("stretch", &["about"], r##"inline Affine2 scaling_transform(R sx, R sy, P pivot = {}) {
    return about({sx,0,0,sy},pivot);
}
inline Affine2 shear_transform(R sx, R sy) { return {1,sx,sy,1}; }"##),
    ("compose", &["affine"], r##"inline Affine2 compose_transform(Affine2 f, Affine2 g) {
    const auto [dx,dy] = apply_transform(f,P{g.tx,g.ty});
    return {checked(std::fma(f.a,g.a,f.b*g.c)),checked(std::fma(f.a,g.b,f.b*g.d)),
            checked(std::fma(f.c,g.a,f.d*g.c)),checked(std::fma(f.c,g.b,f.d*g.d)),dx,dy};
}"##),
    ("inverse", &["affine", "vector"], r##"inline std::optional<Affine2> inverse_transform(Affine2 f) {
    const R sx = std::max(std::abs(f.a),std::abs(f.b));
    const R sy = std::max(std::abs(f.c),std::abs(f.d));
    if (sx == 0 || sy == 0) return {};
    const P u{f.a/sx,f.b/sx}, v{f.c/sy,f.d/sy};
    const R k = det(u,v);
    if (std::abs(k) <= 8*std::numeric_limits<R>::epsilon()) return {};
    Affine2 t{checked(y(v)/k/sx),checked(-y(u)/k/sy),
              checked(-x(v)/k/sx),checked(x(u)/k/sy)};
    const auto [tx,ty] = apply_transform(t,P{-f.tx,-f.ty});
    t.tx = tx; t.ty = ty;
    return t;
}"##),
    ("affine_points", &["affine"], r##"inline Points apply_transform(Affine2 t, const Points& ps) {
    Points result;
    result.reserve(ps.size());
    for (auto p : ps) result.push_back(apply_transform(t,p));
    return result;
}"##),
    ("affine_edge", &["affine", "linear"], r##"inline Line2 apply_transform(Affine2 t, Line2 l) {
    return line(apply_transform(t,l.a),apply_transform(t,l.b));
}
inline Segment2 apply_transform(Affine2 t, Segment2 s) {
    return segment(apply_transform(t,s.a),apply_transform(t,s.b));
}"##),
    ("affine_disk", &["affine", "disk", "vector"], r##"inline Circle apply_transform(Affine2 t, Circle c) {
    const P center = apply_transform(t,c.center);
    if (c.radius == 0) return circle(center,0);
    const P u{t.a,t.c}, v{t.b,t.d};
    const R a = norm(u), b = norm(v);
    if (std::abs(a-b) > tolerance(std::max(a,b)) ||
        (a && b && std::abs(dot(unit(u,a),unit(v,b))) > ::EPS))
        throw std::domain_error("apply_transform: circle requires a similarity");
    return circle(center,checked(c.radius*a));
}"##),
    ("space", &["scalar"], r##"using P3 = std::tuple<R,R,R>;
inline P3 point3(R a, R b, R c) { return {number(a),number(b),number(c)}; }
inline R norm3(R a, R b, R c) { return checked(std::hypot(std::hypot(a,b),c)); }
inline R dist3(P3 p, P3 q) {
    const auto [a,b,c] = p;
    const auto [u,v,w] = q;
    return norm3(a-u,b-v,c-w);
}"##),
    ("sphere", &["space"], r##"struct Sphere { P3 center; R radius{}; bool operator==(const Sphere&) const = default; };
inline Sphere sphere(P3 center, R radius) { return {center,radius_value(radius)}; }"##),
    ("sphere_measure", &["sphere"], r##"inline R surface_area(Sphere s) { return checked(4*::PI*s.radius*s.radius); }
inline R volume(Sphere s) { return checked((4*::PI/3)*s.radius*s.radius*s.radius); }"##),
    ("cuboid", &["space"], r##"struct Cuboid { P3 low, high; bool operator==(const Cuboid&) const = default; };
inline Cuboid cuboid(P3 a, P3 b) {
    const auto [x,y,z] = a;
    const auto [u,v,w] = b;
    return {{std::min(x,u),std::min(y,v),std::min(z,w)},
            {std::max(x,u),std::max(y,v),std::max(z,w)}};
}"##),
    ("cuboid_measure", &["cuboid"], r##"inline P3 sides(Cuboid box) {
    const auto [x,y,z] = box.low;
    const auto [u,v,w] = box.high;
    return {checked(u-x),checked(v-y),checked(w-z)};
}
inline R surface_area(Cuboid box) {
    const auto [dx,dy,dz] = sides(box);
    return checked(2*(dx*dy+dy*dz+dz*dx));
}
inline R volume(Cuboid box) {
    const auto [dx,dy,dz] = sides(box);
    // Multiply the extreme side lengths first to avoid an intermediate
    // overflow for thin boxes, including a flat box with two large sides.
    const auto [small,large] = std::minmax({dx,dy,dz});
    const R middle = std::max(std::min(dx,dy),std::min(std::max(dx,dy),dz));
    return checked(small*large*middle);
}"##),
    ("sphere_gap", &["sphere"], r##"inline R shape_distance(Sphere a, Sphere b) {
    const R d = dist3(a.center,b.center);
    const R gap = d-a.radius-b.radius;
    return gap <= tolerance(d) ? 0 : gap;
}
inline bool intersects(Sphere a, Sphere b) { return shape_distance(a,b) == 0; }
inline R point_shape_distance(P3 p, Sphere s) { return shape_distance(Sphere{p,0},s); }
inline bool contains_point(Sphere s, P3 p) { return point_shape_distance(p,s) == 0; }"##),
    ("cuboid_gap", &["cuboid"], r##"inline R shape_distance(Cuboid a, Cuboid b) {
    const auto gap = [](R l, R r, R lo, R hi) { return std::max({0.0L,lo-r,l-hi}); };
    const auto [x1,y1,z1] = a.low;
    const auto [x2,y2,z2] = a.high;
    const auto [u1,v1,w1] = b.low;
    const auto [u2,v2,w2] = b.high;
    return norm3(gap(x1,x2,u1,u2),gap(y1,y2,v1,v2),gap(z1,z2,w1,w2));
}
inline bool intersects(Cuboid a, Cuboid b) { return shape_distance(a,b) == 0; }
inline R point_shape_distance(P3 p, Cuboid box) { return shape_distance(Cuboid{p,p},box); }
inline bool contains_point(Cuboid box, P3 p) { return point_shape_distance(p,box) == 0; }"##),
    ("solid_gap", &["sphere", "cuboid_gap"], r##"inline R shape_distance(Sphere s, Cuboid box) {
    const R d = point_shape_distance(s.center,box);
    return d-s.radius <= tolerance(d) ? 0 : d-s.radius;
}
inline bool intersects(Sphere s, Cuboid box) { return shape_distance(s,box) == 0; }"##),
    ("root", &["scalar"], r##"inline R sqrt(R x) {
    if (x < 0) throw std::domain_error("sqrt: expected a nonnegative number");
    return std::sqrt(x);
}"##),
    ("cosine_rule", &["scalar"], r##"inline R law_of_cosines_side(R a, R b, R angle) {
    if (a < 0 || b < 0 || angle < 0 || angle > ::PI)
        throw std::domain_error("law_of_cosines_side: invalid side or angle");
    const R m = std::max(a,b);
    if (m == 0) return 0;
    // The half-angle form retains small differences at narrow openings.
    const R h = 2*std::sqrt(a/m)*std::sqrt(b/m)*std::sin(angle/2);
    return checked(m*std::hypot((a-b)/m,h));
}
inline R law_of_cosines_angle(R a, R b, R c) {
    const R m = std::max({a,b,c});
    if (a <= 0 || b <= 0 || c < 0)
        throw std::domain_error("law_of_cosines_angle: invalid side");
    const R u = std::max(a,b)/m, v = std::min(a,b)/m, w = c/m;
    const R gap = w-u, eps = 8*std::numeric_limits<R>::epsilon();
    if (std::abs(gap)-v > eps)
        throw std::domain_error("law_of_cosines_angle: triangle inequality");
    const R y = std::sqrt(std::max(0.0L,v+gap))*std::sqrt(w+(u-v));
    const R x = std::sqrt(std::max(0.0L,v-gap))*std::sqrt(w+u+v);
    return 2*std::atan2(y,x);
}"##),
    ("sine_rule", &["scalar"], r##"inline R law_of_sines_side(R a, R A, R B) {
    if (a <= 0 || A <= 0 || A >= ::PI || B < 0 || B > ::PI-A+::EPS)
        throw std::domain_error("law_of_sines_side: invalid side or angle");
    return checked(a*std::sin(B)/std::sin(A));
}
inline R law_of_sines_angle(R a, R b, R A) {
    if (a <= 0 || b < 0 || A <= 0 || A >= ::PI)
        throw std::domain_error("law_of_sines_angle: invalid side or angle");
    const R t = b*std::sin(A)/a;
    if (t > 1+::EPS) throw std::domain_error("law_of_sines_angle: no such triangle");
    const R B = std::asin(std::min(1.0L,t));
    if (A+B > ::PI+::EPS) throw std::domain_error("law_of_sines_angle: no such triangle");
    return B;
}"##),
    ("cosine_rule_deg", &["cosine_rule"], r##"inline R law_of_cosines_side_deg(R a, R b, R C) {
    return law_of_cosines_side(a,b,C*(::PI/180));
}
inline R law_of_cosines_angle_deg(R a, R b, R c) {
    return law_of_cosines_angle(a,b,c)*(180/::PI);
}"##),
    ("sine_rule_deg", &["sine_rule"], r##"inline R law_of_sines_side_deg(R a, R A, R B) {
    return law_of_sines_side(a,A*(::PI/180),B*(::PI/180));
}
inline R law_of_sines_angle_deg(R a, R b, R A) {
    return law_of_sines_angle(a,b,A*(::PI/180))*(180/::PI);
}"##),
];
