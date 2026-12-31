//! C++ fragments from tools/kuma/{power,compiler,runtime}.py (cbcc10def).
//! Keep the surrounding newlines. Power follows the runtime, the cleanup
//! guard precedes declarations, and the catch-all follows the std::exception arm.

pub(super) const CPP_FLOOR_SUM: &str = r#"
#ifndef AC_HAS_ACL
#error "Kuma floor_sum requires AtCoder Library (ACL)"
#else
namespace kuma_rt {
inline long long checked_floor_sum(long long n, long long m, long long a, long long b) {
    constexpr long long limit = 1LL << 32;
    if (n < 0 || n >= limit)
        throw std::out_of_range("floor_sum: n must be in [0, 2^32)");
    if (m < 1 || m >= limit)
        throw std::out_of_range("floor_sum: m must be in [1, 2^32)");
    const auto normalize = [m](long long x) {
        long long q = x / m, r = x % m;
        if (r < 0) { --q; r += m; }
        return std::pair{q, r};
    };
    const auto [qa, ra] = normalize(a);
    const auto [qb, rb] = normalize(b);
    // With both residues in [0,m), each normalized term is at most i.
    // The normalized sum fits in i64; the quotient terms may not.
    // n < 2^32 and |q| <= 2^63 keep both products and their sum in i128.
    const __int128 triangle = static_cast<__int128>(n) * (n - 1) / 2;
    const __int128 total = triangle * qa + static_cast<__int128>(n) * qb
                          + atcoder::floor_sum(n, m, ra, rb);
    if (total < std::numeric_limits<long long>::min() || total > std::numeric_limits<long long>::max())
        throw std::overflow_error("floor_sum: result does not fit in i64");
    return static_cast<long long>(total);
}
}
#endif
"#;

pub(super) const CPP_POWER: &str = r#"
namespace kuma_rt {
template<class Base, class Exponent>
auto power_m8(Base base, Exponent exponent) {
    static_assert(std::is_arithmetic_v<Base> && std::is_arithmetic_v<Exponent>
                  && !std::is_same_v<Base, bool> && !std::is_same_v<Exponent, bool>,
                  "Kuma ** requires numeric operands other than bool");
    if constexpr (std::is_integral_v<Base> && std::is_integral_v<Exponent>) {
        if constexpr (std::is_signed_v<Exponent>) {
            if (exponent < 0) throw std::domain_error("Kuma **: negative integer exponent");
        }
        using Result = std::conditional_t<std::is_signed_v<Base>, long long,
                                          unsigned long long>;
        Result result = 1;
        Result factor = static_cast<Result>(base);
        auto remaining = static_cast<std::make_unsigned_t<Exponent>>(exponent);
        while (remaining != 0) {
            if ((remaining & 1) != 0) {
                Result next;
                if (__builtin_mul_overflow(result, factor, &next))
                    throw std::overflow_error("Kuma **: integer overflow");
                result = next;
            }
            remaining >>= 1;
            if (remaining != 0) {
                Result next;
                if (__builtin_mul_overflow(factor, factor, &next))
                    throw std::overflow_error("Kuma **: integer overflow");
                factor = next;
            }
        }
        return result;
    } else {
        return std::pow(base, exponent);
    }
}
} // namespace kuma_rt
"#;

// Avoid array-to-pointer decay in C++ arguments to Kuma output. Stock and
// full I/O both need the same bounded representation, including for char[].
pub(super) const CPP_PRINT_ARG: &str = r#"
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
template<class T>
decltype(auto) kuma_gen_print_arg(T&& value) {
    using U = std::remove_reference_t<T>;
    if constexpr (std::is_array_v<U> && std::is_same_v<std::remove_cv_t<std::remove_extent_t<U>>, char>) {
        std::size_t n = 0;
        while (n < std::extent_v<U> && value[n]) ++n;
        return std::string(value, n);
    } else if constexpr (std::is_array_v<U>) {
        using E = std::remove_cvref_t<decltype(kuma_gen_print_arg(value[0]))>;
        std::vector<E> result;
        result.reserve(std::extent_v<U>);
        for (auto& element : value) result.emplace_back(kuma_gen_print_arg(element));
        return result;
    } else return std::forward<T>(value);
}
"#;

pub(super) const CPP_FINALLY: &str = r#"
#include <cstdio>
template<class F> struct kuma_gen_finally {
    F& run;
    bool armed = true;
    ~kuma_gen_finally() noexcept(false) { if (armed) run(); }
    void unwind(const char* where) noexcept {
        armed = false;
        try { run(); }
        catch (const std::exception& error) {
            std::fprintf(stderr, "%s: finally threw while handling an exception: %s\n", where, error.what());
        } catch (...) {
            std::fprintf(stderr, "%s: finally threw while handling an exception\n", where);
        }
    }
};
"#;

pub(super) const UNCAUGHT_EXCEPTION: &str = r#"catch (...) { std::cerr << "Kuma runtime error: uncaught exception\n"; return 1; }
"#;
