//! Recursive arrows are ordinary owned local bindings, but cannot escape.
//! Their self parameter is a typed trampoline, not a lexical closure.
use super::{
    CheckedDefinition, Checker, Result, dictionary::ordered_keys, dispatch_graph::receiver_kind,
    graph::cpp, records::Records, spread,
};
use crate::{
    Diagnostic, Type,
    annotation::parse_type_with_records,
    functions::{Mode, Parameter},
    infer::Context,
    program::{Expr, ExprKind as E},
    scope::Scope,
    value::{Value, ordered_with_borrow, unsupported},
};
use std::{collections::BTreeSet, fmt::Write};

fn callable(ty: &Type) -> bool {
    matches!(
        ty.name.as_str(),
        "memoize" | "recur" | "memoized_self" | "recursive_self"
    )
}

pub(super) fn handles(scope: &Scope, n: &Expr<'_>, records: &Records<'_>) -> bool {
    match n.kind {
        E::Invoke { .. } => true,
        E::Call {
            name,
            method: false,
            ..
        }
        | E::KeywordCall {
            name,
            method: false,
            ..
        }
        | E::TypedOptions {
            name,
            method: false,
            ..
        } => {
            if let Some(symbol) = scope.find(name) {
                callable(&symbol.ty)
            } else {
                matches!(name, "recur" | "memoize") && !records.contains(name)
            }
        }
        E::Call {
            name: "reserve" | "cache_size" | "clear",
            method: true,
            ..
        }
        | E::KeywordCall {
            name: "reserve" | "cache_size" | "clear",
            method: true,
            ..
        } => n
            .args
            .first()
            .is_some_and(|owner| receiver_kind(scope, owner) == Some("memoize")),
        _ => false,
    }
}

impl Type {
    pub(crate) fn memo_product_key(&self) -> bool {
        match self.name.as_str() {
            "optional" => self.args.first().is_some_and(Type::memo_product_key),
            "array" | "vec" | "deque" | "list" | "set" | "multiset" | "queue" | "stack"
            | "pair" | "tuple" | "dict" | "multimap" | "unordered_set" | "unordered_multiset"
            | "unordered_map" | "unordered_multimap" => true,
            _ => self.name.starts_with("record:") || self.is_modint(),
        }
    }
}

fn memo_key(records: &Records<'_>, ty: &Type) -> bool {
    let valid = |t: &Type| memo_key(records, t);
    match ty.name.as_str() {
        "array" | "vec" | "deque" | "list" | "set" | "multiset" | "queue" | "stack"
        | "optional" | "unordered_set" | "unordered_multiset" => ty.args.first().is_some_and(valid),
        "pair" | "tuple" | "dict" | "multimap" | "unordered_map" | "unordered_multimap" => {
            ty.args.iter().all(valid)
        }
        "string" | "char" | "bool" => true,
        name if name.starts_with("record:") => records
            .get(&name[7..])
            .is_ok_and(|record| record.fields.iter().all(|f| valid(&f.ty))),
        _ => ty.is_numeric() || ty.is_modint(),
    }
}

// Retain the first encounter order, including fields in user-defined records.
fn moduli(records: &Records<'_>, ty: &Type, guards: &mut Vec<Type>) -> bool {
    if ty.name == "dynamic_modint" {
        if !guards.contains(ty) {
            guards.push(ty.clone());
        }
        return true;
    }
    let mut touched = false;
    if let Some(record) = ty.name.strip_prefix("record:") {
        if let Ok(value) = records.get(record) {
            for f in &value.fields {
                touched |= moduli(records, &f.ty, guards);
            }
        }
    } else {
        for child in &ty.args {
            touched |= moduli(records, child, guards);
        }
    }
    touched
}

// Optional, pair and tuple fields are visited in declaration order. An iteration
// name is allocated even for integral elements that require no dynamic check.
fn real_key(scope: &mut Scope, records: &Records<'_>, ty: &Type, key: &str) -> String {
    let validate = |scope: &mut Scope, t: &Type, name: &str| real_key(scope, records, t, name);
    match ty.name.as_str() {
        "f64" | "ld" => format!("::kuma_rt::validate_memo_key_real({key}); "),
        "optional" => {
            let code = validate(scope, &ty.args[0], &format!("(*({key}))"));
            if code.is_empty() {
                code
            } else {
                format!("if (({key}).has_value()) {{ {code} }} ")
            }
        }
        "pair" | "tuple" => ty
            .args
            .iter()
            .enumerate()
            .map(|(i, t)| validate(scope, t, &format!("std::get<{i}>({key})")))
            .collect(),
        name if name.starts_with("record:") => records
            .get(&name[7..])
            .map(|r| {
                r.fields
                    .iter()
                    .map(|f| validate(scope, &f.ty, &format!("({key}).{}", f.cpp)))
                    .collect()
            })
            .unwrap_or_default(),
        name if ty.memo_product_key() && !ty.is_modint() => {
            let entry = scope.fresh("key_element");
            let item = if matches!(
                name,
                "dict" | "multimap" | "unordered_map" | "unordered_multimap"
            ) {
                Type::new("pair", ty.args.clone())
            } else {
                ty.args[0].clone()
            };
            let body = validate(scope, &item, &entry);
            if body.is_empty() {
                return body;
            }
            let source = if matches!(name, "queue" | "stack") {
                format!("::kuma_rt::adaptor_contents({key})")
            } else {
                key.to_owned()
            };
            format!("for (const auto& {entry} : {source}) {{ {body} }} ")
        }
        _ => String::new(),
    }
}

fn memo_checks(scope: &mut Scope, records: &Records<'_>, ty: &Type, names: &[String]) -> String {
    let mut checks = String::new();
    for mint in &ty.modulus_guards {
        let lock = scope.fresh("memo_lock");
        write!(
            checks,
            "{}::ModulusLock {lock}(\"memoize\"); ",
            mint.cpp().unwrap()
        )
        .unwrap();
    }
    let params = &ty.args[1..];
    for (param, key) in params.iter().zip(names) {
        if moduli(records, param, &mut vec![]) {
            write!(checks, "::kuma_rt::validate_current_modints({key}); ").unwrap();
        }
    }
    if params.iter().any(Type::memo_product_key) {
        for (param, key) in params.iter().zip(names) {
            checks.push_str(&real_key(scope, records, param, key));
        }
        return checks;
    }
    let mut tests = vec![];
    for (mut param, key) in params.iter().zip(names) {
        let mut key = key.clone();
        let mut conditions = vec![];
        while param.name == "optional" {
            conditions.push(format!("({key}).has_value()"));
            key = format!("(*({key}))");
            param = &param.args[0];
        }
        if matches!(param.name.as_str(), "f64" | "ld") {
            conditions.push(format!("std::isnan({key})"));
            tests.push(format!("({})", conditions.join(" && ")));
        }
    }
    if !tests.is_empty() {
        write!(
            checks,
            "if ({}) throw std::domain_error(\"memoize: NaN key\"); ",
            tests.join(" || ")
        )
        .unwrap();
    }
    checks
}

impl Checker<'_> {
    pub(super) fn recursive_call(
        &mut self,
        scope: &mut Scope,
        n: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (callee, args, invalid) = match &n.kind {
            E::Invoke { named } => {
                if *named {
                    return Err(Diagnostic::new("アロー関数は位置引数だけに対応しています"));
                }
                let Some((function, args)) = n.args.split_first() else {
                    return Err(unsupported("invoke"));
                };
                // Immediate arrows have no bound name. Capture before checking
                // arguments and record the callee at its own source location.
                if function.is_arrow() {
                    let closure = self.validate_arrow(scope, function)?;
                    self.record(function, &Value::new("", Type::named("function")));
                    return self.invoke_closure(scope, n.site, args, closure, protected);
                }
                let value = self.expr(scope, function, None, protected)?;
                if value.ty.name == "function" {
                    let closure = self
                        .closures
                        .get(&value.code)
                        .ok_or_else(|| unsupported("invoke"))?;
                    return self.invoke_closure(scope, n.site, args, closure, protected);
                }
                // Python dispatches a computed matrix as .at(i, j). The
                // expression above is the only evaluation of the receiver.
                if value.ty.name == "matrix" {
                    if args.len() != 2 {
                        return Err(Diagnostic::new("matrix の at の引数を確認してください"));
                    }
                    let element = value.ty.args[0].clone();
                    return self.matrix_cell_call(scope, value, args, &element, protected);
                }
                if !callable(&value.ty) {
                    return Err(Diagnostic::new("呼び出し先は関数にしてください"));
                }
                (value, args, false)
            }
            E::Call { name, method, .. }
            | E::KeywordCall { name, method, .. }
            | E::TypedOptions { name, method, .. } => {
                let invalid = !matches!(&n.kind,E::Call{types,..} if types.is_empty());
                if *method {
                    let receiver = &n.args[0];
                    // v2 tests the memoized overload just before the regular
                    // collection endpoint. A preview also records the source use.
                    let probes = match *name {
                        "clear" => 4,
                        "reserve" => 1,
                        _ => 0,
                    };
                    let owner = self.receiver_with_probes(scope, n, receiver, protected, probes)?;
                    return self.memo_method(scope, owner, name, &n.args[1..], invalid, protected);
                }
                if let Some(symbol) = scope.find(name) {
                    let value = Value::new(&symbol.code, symbol.ty.clone());
                    scope.record_use(name, n.site);
                    (value, n.args.as_slice(), invalid)
                } else {
                    return self.recursive_factory(scope, n, name, protected);
                }
            }
            _ => return Err(unsupported("recursive call")),
        };
        let ty = callee.ty.clone();
        let Some((result, params)) = ty.args.split_first() else {
            return Err(unsupported("recursive signature"));
        };
        if invalid || params.len() != args.len() {
            return Err(Diagnostic::new(format!(
                "再帰関数には位置引数を {} 個渡してください",
                params.len()
            )));
        }
        let mut values = vec![callee];
        for (arg, param) in args.iter().zip(params) {
            let value = self
                .expr(scope, arg, Some(param), protected)?
                .convert(param, Context::Implicit)
                .map_err(|e| e.at(arg.site))?;
            values.push(Value::new(
                format!("static_cast<{}>({})", cpp(param)?, value.code),
                param.clone(),
            ));
        }
        ordered_keys(scope, &values, result.clone(), true, |scope, ns| {
            let access = ".current()".repeat(ty.modulus_guards.len());
            let arguments = ns[1..]
                .iter()
                .map(|n| format!("std::move({n})"))
                .collect::<Vec<_>>()
                .join(", ");
            let call = format!("{}{access}({arguments})", ns[0]);
            if matches!(ty.name.as_str(), "memoize" | "memoized_self") {
                let checks = memo_checks(scope, &self.records, &ty, &ns[1..]);
                if !checks.is_empty() {
                    return format!("([&]() {{ {checks}return {call}; }}())");
                }
            }
            call
        })
    }

    fn memo_method(
        &mut self,
        scope: &mut Scope,
        owner: Value,
        name: &str,
        args: &[Expr<'_>],
        invalid: bool,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        if invalid || args.len() != usize::from(name == "reserve") {
            return Err(Diagnostic::new(format!(
                "memoize の {name} の引数が正しくありません"
            )));
        }
        let access = ".current()".repeat(owner.ty.modulus_guards.len());
        let target = format!("({}){access}", owner.code);
        match name {
            "cache_size" => Ok(Value::new(
                format!("static_cast<long long>({target}.cache_size())"),
                Type::named("i64"),
            )),
            "clear" => Ok(Value::new(format!("{target}.clear()"), Type::named("void"))),
            "reserve" => {
                let count = self.expr(scope, &args[0], None, protected)?;
                if !count.ty.is_integer() {
                    return Err(
                        Diagnostic::new("reserve の容量には非負整数を使ってください")
                            .at(args[0].site),
                    );
                }
                ordered_with_borrow(scope, &[owner, count], Type::named("void"), true, |ns| {
                    format!(
                        "([&]() {{ if (static_cast<::u128>({1}) > std::numeric_limits<std::size_t>::max()) throw std::invalid_argument(\"memoize.reserve: invalid count\"); {0}{access}.reserve(static_cast<std::size_t>({1})); }}())",
                        ns[0], ns[1]
                    )
                })
            }
            _ => Err(unsupported(name)),
        }
    }

    fn recursive_factory(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        name: &str,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let (types, callback) = match (&node.kind, node.args.as_slice()) {
            (E::Call { types, .. }, [callback]) if !types.is_empty() => (types, callback),
            _ => {
                return Err(Diagnostic::new(format!(
                    "{name}<戻り値型, 引数型...>((self, ...) => ...) と書いてください"
                )));
            }
        };
        let signature = types
            .iter()
            .map(|text| parse_type_with_records(text, self.records.names()))
            .collect::<Result<Vec<_>>>()?;
        let (result, params) = signature.split_first().unwrap();
        for t in &signature {
            scope.effects.annotation(t);
        }
        let memo = name == "memoize";
        if memo && !params.iter().all(|t| memo_key(&self.records, t)) {
            return Err(Diagnostic::new(
                "memoize のキーには基本型・modint、または対応する要素型の所有値を使ってください",
            ));
        }
        if memo
            && params.iter().any(Type::memo_product_key)
            && !self.definitions.iter().any(|d| d == PRODUCT_TEMPLATE)
        {
            // This template has a fixed name, so it consumes no fresh local.
            self.definitions.push(PRODUCT_TEMPLATE.to_owned());
            self.definition_info.push(CheckedDefinition {
                generated_helper: true,
                name: "ProductMemoKeyHash".into(),
                site: node.site,
                source: None,
                source_extent: None,
                statements: vec![],
                effects: Default::default(),
            });
        }
        result.owned(!memo)?;
        for p in params {
            p.owned(false)?;
        }
        let reject = |s: &str| Diagnostic::new(s).at(callback.site);
        let Some(annotations) = callback
            .arrow()
            .filter(|_| !matches!(callback.kind, E::PatternLambda { .. }))
        else {
            return Err(reject(
                "自己引数を先頭に置いたアロー関数を直接渡してください",
            ));
        };
        if annotations.len() != signature.len() || annotations[0].1.is_some() {
            return Err(reject(
                "自己引数の型注釈を省き、続けて指定数の引数を書いてください",
            ));
        }
        for ((param, annotation), expected) in annotations[1..].iter().zip(params) {
            if let Some(annotation) = annotation {
                let parsed = Parameter::parse_with_records(param, annotation, self.records.names())
                    .map_err(|e| e.at(callback.site))?;
                if parsed.mode == Mode::Ref {
                    return Err(reject(
                        "再帰アローには値または const 参照の引数を使ってください",
                    ));
                }
                if &parsed.ty != expected {
                    return Err(reject(
                        "アロー関数の引数の型を明示した型引数と揃えてください",
                    ));
                }
            }
        }

        let closure = self.validate_arrow(scope, callback)?.with_result(result);
        self.record(callback, &Value::new("", Type::named("function")));
        let mut guards = vec![];
        let dynamic_result = memo && moduli(&self.records, result, &mut guards);
        if memo {
            for param in params {
                moduli(&self.records, param, &mut guards);
            }
        }
        let mut checks = String::new();
        let mut captured = protected.clone();
        for capture in &closure.capture_order {
            let symbol = &closure.captures[capture];
            if self
                .functions
                .values()
                .any(|f| f.signature.code == symbol.code)
            {
                continue;
            }
            if !spread::equality(&self.records, &symbol.ty, false)
                || captures_optional(&self.records, &symbol.ty)
            {
                return Err(reject(
                    "再帰アローの捕捉にはコピー可能なスカラー・コレクション・構造体を使ってください",
                ));
            }
            captured.extend(symbol.origins.iter().cloned());
            if memo && moduli(&self.records, &symbol.ty, &mut guards) {
                write!(
                    checks,
                    "::kuma_rt::validate_current_modints({}); ",
                    symbol.code
                )
                .unwrap();
            }
        }
        let this = Type::new(
            if memo {
                "memoized_self"
            } else {
                "recursive_self"
            },
            signature.clone(),
        );
        let mut actuals = vec![this];
        actuals.extend_from_slice(params);
        let (mut body, _) = self.apply_callback(scope, &closure, &actuals, &captured, None)?;
        if dynamic_result {
            body = format!(
                "[body = {body}](auto self, auto... args) mutable {{ auto result = body(std::move(self), std::move(args)...); ::kuma_rt::validate_current_modints(result); return result; }}"
            );
        }
        let concrete = signature
            .iter()
            .map(cpp)
            .collect::<Result<Vec<_>>>()?
            .join(", ");
        let mut ty = Type::new(name, signature);
        ty.modulus_guards = guards;
        let mut code = format!(
            "{}(::kuma_rt::RecursiveBody<{concrete}>{{{body}}})",
            cpp(&ty)?
        );
        if !checks.is_empty() {
            code = format!("([&]() {{ {checks}return {code}; }}())");
        }
        Ok(Value::new(code, ty))
    }
}

fn captures_optional(records: &Records<'_>, ty: &Type) -> bool {
    if let Some(record) = ty.name.strip_prefix("record:") {
        return records
            .get(record)
            .is_ok_and(|r| r.fields.iter().any(|f| captures_optional(records, &f.ty)));
    }
    ty.name == "optional" || ty.args.iter().any(|arg| captures_optional(records, arg))
}

// Literal checked helper in compiler.py (cbcc10def), without any Python dependency.
const PRODUCT_TEMPLATE: &str = r#"namespace kuma_rt {
struct ProductMemoKeyHash : MemoKeyHash {
    using MemoKeyHash::operator();

    template<class T>
    std::size_t operator()(const std::optional<T>& value) const {
        return value ? (*this)(*value) + 0x9e3779b97f4a7c15ULL : 0;
    }
    template<class A, class B>
    std::size_t operator()(const std::pair<A, B>& value) const {
        return (*this)(std::tie(value.first, value.second));
    }
    template<class... Ts>
    std::size_t operator()(const std::tuple<Ts...>& value) const {
        return ::ac_detail::memo_tuple_hash<ProductMemoKeyHash>{}(value);
    }
    template<class T, std::size_t N>
    std::size_t operator()(const std::array<T, N>& value) const {
        return sequence_hash(value);
    }
    template<class T>
    std::size_t operator()(const std::vector<T>& value) const { return sequence_hash(value); }
    template<class T>
    std::size_t operator()(const std::deque<T>& value) const { return sequence_hash(value); }
    template<class T>
    std::size_t operator()(const std::list<T>& value) const { return sequence_hash(value); }
    template<class T, class Container>
    std::size_t operator()(const std::queue<T, Container>& value) const {
        return sequence_hash(adaptor_contents(value));
    }
    template<class T, class Container>
    std::size_t operator()(const std::stack<T, Container>& value) const {
        return sequence_hash(adaptor_contents(value));
    }
    template<class T>
    std::size_t operator()(const std::set<T>& value) const { return sequence_hash(value); }
    template<class T>
    std::size_t operator()(const std::multiset<T>& value) const { return sequence_hash(value); }
    template<class K, class V>
    std::size_t operator()(const std::map<K, V>& value) const { return sequence_hash(value); }
    template<class K, class V>
    std::size_t operator()(const std::multimap<K, V>& value) const { return sequence_hash(value); }
    template<class T, class... Policies>
    std::size_t operator()(const std::unordered_set<T, Policies...>& value) const { return unordered_hash(value); }
    template<class T, class... Policies>
    std::size_t operator()(const std::unordered_multiset<T, Policies...>& value) const { return unordered_hash(value); }
    template<class K, class V, class... Policies>
    std::size_t operator()(const std::unordered_map<K, V, Policies...>& value) const { return unordered_hash(value); }
    template<class K, class V, class... Policies>
    std::size_t operator()(const std::unordered_multimap<K, V, Policies...>& value) const { return unordered_hash(value); }
#ifdef AC_HAS_ACL
    template<int Mod>
    std::size_t operator()(const atcoder::static_modint<Mod>& value) const {
        return std::hash<unsigned int>{}(value.val());
    }
    template<int Id>
    std::size_t operator()(const DynamicModint<Id>& value) const {
        return std::hash<int>{}(value.val());
    }
#endif
    template<class T> requires requires(const T& value) { value.kuma_gen_value_fields(); }
    std::size_t operator()(const T& value) const { return (*this)(value.kuma_gen_value_fields()); }

private:
    template<class Container>
    std::size_t unordered_hash(const Container& value) const {
        std::uint64_t sum = value.size();
        for (const auto& item : value) {
            std::uint64_t hash = (*this)(item);
            hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ULL;
            hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebULL;
            sum += hash ^ (hash >> 31);
        }
        return static_cast<std::size_t>(sum);
    }

    template<class Sequence>
    std::size_t sequence_hash(const Sequence& value) const {
        std::size_t seed = value.size();
        for (const auto& item : value) {
            const auto hash = [&] {
                if constexpr (std::same_as<typename Sequence::value_type, bool>)
                    return (*this)(static_cast<bool>(item));
                else
                    return (*this)(item);
            }();
            seed ^= hash + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
        }
        return seed;
    }
};
template<class R, class... Args>
using ProductMemoized = ::ac_detail::memoized<RecursiveBody<R, Args...>, R(Args...), ProductMemoKeyHash>;
inline void validate_memo_key_real(auto value) {
    if (std::isnan(value)) throw std::domain_error("memoize: NaN key");
}
}
"#;
