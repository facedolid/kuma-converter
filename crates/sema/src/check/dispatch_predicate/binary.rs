//! The second argument selects a unary callback or a second input. An
//! integral third argument after a sequence instead denotes a write offset.
use super::*;
use crate::infer;

fn input_element(value: &Value, arg: &Expr<'_>) -> Result<Type> {
    item(&value.ty)
        .ok_or_else(|| Diagnostic::new("transform には対応する列を渡してください").at(arg.site))
}

impl Checker<'_> {
    fn transform_operand(
        &mut self,
        scope: &mut Scope,
        arg: &Expr<'_>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let default = empty_array(arg).then(|| vector(Type::named("i64")));
        self.expr(scope, arg, default.as_ref(), protected)
    }

    pub(super) fn sequence_transform(
        &mut self,
        scope: &mut Scope,
        node: &Expr<'_>,
        first: Option<Value>,
        protected: &BTreeSet<String>,
    ) -> Result<Value> {
        let args = &node.args;
        let arity = || Diagnostic::new("transform の列、関数、射影の個数を確認してください");
        let left = match first {
            Some(receiver) => receiver,
            None => self.transform_operand(scope, &args[0], protected)?,
        };
        let mut elements = vec![input_element(&left, &args[0])?];
        let mut guarded = protected.clone();
        guarded.extend(left.origins.iter().cloned());
        let second = self.transform_operand(scope, &args[1], &guarded)?;
        guarded.extend(second.origins.iter().cloned());
        let mut operands = vec![left];

        // Resolve the ambiguous arguments once, before lowering projections.
        // A destination and its offset follow the last input sequence.
        let mut destination = None;
        let mut right = None;
        let operation = if second.ty.name == "function" {
            Some(second)
        } else {
            let third = self.expr(scope, args.get(2).ok_or_else(arity)?, None, &guarded)?;
            if args.len() >= 4 && third.ty.is_integer() {
                destination = Some((second, Some(third)));
                None
            } else {
                right = Some(second);
                if args.len() >= 5 && third.ty.name != "function" {
                    destination = Some((third, None));
                    None
                } else {
                    Some(third)
                }
            }
        };
        let count = if right.is_some() { 2 } else { 1 };
        let operation_index = count + if destination.is_some() { 2 } else { 0 };
        if !(operation_index + 1..=operation_index + 1 + count).contains(&args.len()) {
            return Err(arity());
        }
        if let Some(right) = right {
            elements.push(input_element(&right, &args[1])?);
            operands.push(right);
        }
        let mut output = None;
        if let Some((target, offset)) = destination {
            let arg = &args[count];
            let ty = destination_element("transform", &target, arg)?;
            target
                .writable_in(scope, protected)
                .map_err(|e| e.at(arg.site))?;
            guarded.extend(target.origins.iter().cloned());
            let start = &args[count + 1];
            let offset = match offset {
                Some(v) => v,
                None => self.expr(scope, start, None, &guarded)?,
            };
            if !offset.ty.is_integer() {
                return Err(
                    Diagnostic::new("transform の書き込み位置は整数にしてください").at(start.site),
                );
            }
            operands.extend([target, snapshot(offset)?]);
            output = Some(ty);
        }
        let arg = &args[operation_index];
        let operation = match operation {
            Some(v) => v,
            None => self.expr(scope, arg, None, &guarded)?,
        };
        if operation.ty.name != "function" {
            return Err(Diagnostic::new(
                "transform には入力の要素を受け取る関数を指定してください",
            ));
        }
        let mut keys = elements.clone();
        let mut projections = Vec::new();
        for (key, arg) in keys.iter_mut().zip(&args[operation_index + 1..]) {
            let (code, projected) = self.sequence_projection(scope, arg, key, &guarded)?;
            *key = projected;
            projections.push(code);
        }
        let (op, returned) = self.sequence_callback(scope, arg, &operation, &keys, &guarded)?;
        returned.owned(false)?;
        let result = if let Some(ty) = output {
            infer::coerce(&returned, &ty, None, Context::Implicit)
                .map_err(|e| e.at(args[count].site))?;
            Type::named("i64")
        } else {
            vector(returned.clone())
        };
        let suffix = if count == 2 { "_binary" } else { "" };
        let returned = cpp(&returned)?;
        let inputs = elements.iter().map(cpp).collect::<Result<Vec<_>>>()?;
        ordered_keys(scope, &operands, result, true, |_, ns| {
            let mut params: Vec<_> = inputs
                .iter()
                .enumerate()
                .map(|(i, item)| actual_source(&operands[i].ty.name, &ns[i], item, false, false))
                .collect();
            params.push(op);
            params.extend(projections);
            let call = format!(
                "::kuma_rt::sequence_transform{suffix}<{returned}>({})",
                params.join(", ")
            );
            if ns.len() == count {
                call
            } else {
                format!(
                    "::kuma_rt::sequence_copy_to<false>({call}, {}, {})",
                    ns[count],
                    ns[count + 1]
                )
            }
        })
    }
}
