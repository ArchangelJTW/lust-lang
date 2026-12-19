use crate::ast::{Expr, ExprKind, Item, ItemKind, Stmt, StmtKind, Type, TypeKind};
use std::collections::HashSet;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildTargetKind {
    Executable,
    SharedLibrary,
    StaticLibrary,
}

#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub target_kind: BuildTargetKind,
    pub release_mode: String,
    pub emit_header: Option<PathBuf>,
    pub max_memory: Option<String>,
    pub max_memory_bytes: Option<usize>,
    pub tree_shake: bool,
    pub strip: bool,
    pub target_triple: Option<String>,
    pub cache_dir: Option<PathBuf>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            target_kind: BuildTargetKind::Executable,
            release_mode: "ReleaseFast".to_string(),
            emit_header: None,
            max_memory: None,
            max_memory_bytes: None,
            tree_shake: true,
            strip: false,
            target_triple: None,
            cache_dir: None,
        }
    }
}

pub fn parse_memory_size(s: &str) -> Option<usize> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let s_upper = s.to_uppercase();
    if let Some(num_str) = s_upper.strip_suffix("GB").or_else(|| s_upper.strip_suffix('G')) {
        let num: f64 = num_str.trim().parse().ok()?;
        Some((num * 1024.0 * 1024.0 * 1024.0) as usize)
    } else if let Some(num_str) = s_upper.strip_suffix("MB").or_else(|| s_upper.strip_suffix('M')) {
        let num: f64 = num_str.trim().parse().ok()?;
        Some((num * 1024.0 * 1024.0) as usize)
    } else if let Some(num_str) = s_upper.strip_suffix("KB").or_else(|| s_upper.strip_suffix('K')) {
        let num: f64 = num_str.trim().parse().ok()?;
        Some((num * 1024.0) as usize)
    } else if let Some(num_str) = s_upper.strip_suffix('B') {
        let num: usize = num_str.trim().parse().ok()?;
        Some(num)
    } else {
        s.parse::<usize>().ok()
    }
}

pub fn tree_shake_items(items: &[Item], is_library: bool) -> Vec<Item> {
    let mut reachable = HashSet::new();

    // 1. Mark roots
    for item in items {
        match &item.kind {
            ItemKind::Script(_) => {
                reachable.insert("__script__".to_string());
            }
            ItemKind::Function(f) => {
                let clean = f.name.rsplit('.').next().unwrap_or(&f.name);
                if is_library || clean == "main" || f.name.starts_with("__init@") {
                    reachable.insert(f.name.clone());
                    reachable.insert(clean.to_string());
                }
            }
            ItemKind::Struct(s) => {
                if is_library {
                    reachable.insert(s.name.clone());
                }
            }
            ItemKind::Enum(e) => {
                if is_library {
                    reachable.insert(e.name.clone());
                }
            }
            _ => {}
        }
    }

    // 2. Discover reachability
    let mut changed = true;
    while changed {
        let before_count = reachable.len();
        for item in items {
            match &item.kind {
                ItemKind::Function(f) => {
                    let clean = f.name.rsplit('.').next().unwrap_or(&f.name);
                    if reachable.contains(&f.name) || reachable.contains(clean) {
                        for p in &f.params {
                            collect_type_names(&p.ty, &mut reachable);
                        }
                        if let Some(ret) = &f.return_type {
                            collect_type_names(ret, &mut reachable);
                        }
                        for stmt in &f.body {
                            collect_stmt_reachability(stmt, &mut reachable);
                        }
                    }
                }
                ItemKind::Struct(s) => {
                    if reachable.contains(&s.name) {
                        for field in &s.fields {
                            collect_type_names(&field.ty, &mut reachable);
                        }
                    }
                }
                ItemKind::Enum(e) => {
                    if reachable.contains(&e.name) {
                        for v in &e.variants {
                            if let Some(fields) = &v.fields {
                                for f in fields {
                                    collect_type_names(f, &mut reachable);
                                }
                            }
                        }
                    }
                }
                ItemKind::Impl(imp) => {
                    if let TypeKind::Named(t_name) = &imp.target_type.kind {
                        if reachable.contains(t_name) {
                            for m in &imp.methods {
                                for p in &m.params {
                                    collect_type_names(&p.ty, &mut reachable);
                                }
                                if let Some(ret) = &m.return_type {
                                    collect_type_names(ret, &mut reachable);
                                }
                                for stmt in &m.body {
                                    collect_stmt_reachability(stmt, &mut reachable);
                                }
                            }
                        }
                    }
                }
                ItemKind::Script(stmts) => {
                    for stmt in stmts {
                        collect_stmt_reachability(stmt, &mut reachable);
                    }
                }
                _ => {}
            }
        }
        changed = reachable.len() > before_count;
    }

    // 3. Filter retained items
    items
        .iter()
        .filter(|item| match &item.kind {
            ItemKind::Script(_) => true,
            ItemKind::Function(f) => {
                let clean = f.name.rsplit('.').next().unwrap_or(&f.name);
                reachable.contains(&f.name) || reachable.contains(clean)
            }
            ItemKind::Struct(s) => reachable.contains(&s.name),
            ItemKind::Enum(e) => reachable.contains(&e.name),
            ItemKind::Impl(imp) => {
                if let TypeKind::Named(t_name) = &imp.target_type.kind {
                    reachable.contains(t_name)
                } else {
                    true
                }
            }
            _ => true,
        })
        .cloned()
        .collect()
}

fn collect_type_names(ty: &Type, reachable: &mut HashSet<String>) {
    match &ty.kind {
        TypeKind::Named(name) => {
            reachable.insert(name.clone());
        }
        TypeKind::Option(inner)
        | TypeKind::Array(inner)
        | TypeKind::Ref(inner)
        | TypeKind::MutRef(inner) => {
            collect_type_names(inner, reachable);
        }
        TypeKind::Map(k, v) | TypeKind::Result(k, v) => {
            collect_type_names(k, reachable);
            collect_type_names(v, reachable);
        }
        TypeKind::Tuple(types) => {
            for t in types {
                collect_type_names(t, reachable);
            }
        }
        _ => {}
    }
}

fn collect_stmt_reachability(stmt: &Stmt, reachable: &mut HashSet<String>) {
    match &stmt.kind {
        StmtKind::Local { initializer, .. } => {
            if let Some(inits) = initializer {
                for e in inits {
                    collect_expr_reachability(e, reachable);
                }
            }
        }
        StmtKind::Assign { targets, values } => {
            for t in targets {
                collect_expr_reachability(t, reachable);
            }
            for v in values {
                collect_expr_reachability(v, reachable);
            }
        }
        StmtKind::CompoundAssign { target, value, .. } => {
            collect_expr_reachability(target, reachable);
            collect_expr_reachability(value, reachable);
        }
        StmtKind::While { condition, body } => {
            collect_expr_reachability(condition, reachable);
            for s in body {
                collect_stmt_reachability(s, reachable);
            }
        }
        StmtKind::ForNumeric {
            start,
            end,
            step,
            body,
            ..
        } => {
            collect_expr_reachability(start, reachable);
            collect_expr_reachability(end, reachable);
            if let Some(st) = step {
                collect_expr_reachability(st, reachable);
            }
            for s in body {
                collect_stmt_reachability(s, reachable);
            }
        }
        StmtKind::ForIn { iterator, body, .. } => {
            collect_expr_reachability(iterator, reachable);
            for s in body {
                collect_stmt_reachability(s, reachable);
            }
        }
        StmtKind::If {
            condition,
            then_block,
            elseif_branches,
            else_block,
        } => {
            collect_expr_reachability(condition, reachable);
            for s in then_block {
                collect_stmt_reachability(s, reachable);
            }
            for (c, b) in elseif_branches {
                collect_expr_reachability(c, reachable);
                for s in b {
                    collect_stmt_reachability(s, reachable);
                }
            }
            if let Some(eb) = else_block {
                for s in eb {
                    collect_stmt_reachability(s, reachable);
                }
            }
        }
        StmtKind::Return(exprs) => {
            for e in exprs {
                collect_expr_reachability(e, reachable);
            }
        }
        StmtKind::Expr(e) => {
            collect_expr_reachability(e, reachable);
        }
        StmtKind::Block(stmts) => {
            for s in stmts {
                collect_stmt_reachability(s, reachable);
            }
        }
        _ => {}
    }
}

fn flatten_dotted_expr(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Identifier(name) => Some(name.clone()),
        ExprKind::FieldAccess { object, field } => {
            let prefix = flatten_dotted_expr(object)?;
            Some(format!("{prefix}.{field}"))
        }
        _ => None,
    }
}

fn collect_expr_reachability(expr: &Expr, reachable: &mut HashSet<String>) {
    match &expr.kind {
        ExprKind::Identifier(name) => {
            reachable.insert(name.clone());
        }
        ExprKind::Call { callee, args, .. } => {
            collect_expr_reachability(callee, reachable);
            for a in args {
                collect_expr_reachability(a, reachable);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_expr_reachability(receiver, reachable);
            for a in args {
                collect_expr_reachability(a, reachable);
            }
        }
        ExprKind::Binary { left, right, .. } => {
            collect_expr_reachability(left, reachable);
            collect_expr_reachability(right, reachable);
        }
        ExprKind::Unary { operand, .. } => {
            collect_expr_reachability(operand, reachable);
        }
        ExprKind::FieldAccess { object, field } => {
            collect_expr_reachability(object, reachable);
            reachable.insert(field.clone());
            if let Some(prefix) = flatten_dotted_expr(object) {
                reachable.insert(format!("{prefix}.{field}"));
            }
        }
        ExprKind::Index { object, index } => {
            collect_expr_reachability(object, reachable);
            collect_expr_reachability(index, reachable);
        }
        ExprKind::StructLiteral { name, fields } => {
            reachable.insert(name.clone());
            for f in fields {
                collect_expr_reachability(&f.value, reachable);
            }
        }
        ExprKind::EnumConstructor {
            enum_name, args, ..
        } => {
            reachable.insert(enum_name.clone());
            for a in args {
                collect_expr_reachability(a, reachable);
            }
        }
        ExprKind::Array(elements) | ExprKind::Tuple(elements) => {
            for e in elements {
                collect_expr_reachability(e, reachable);
            }
        }
        ExprKind::Map(entries) => {
            for (k, v) in entries {
                collect_expr_reachability(k, reachable);
                collect_expr_reachability(v, reachable);
            }
        }
        ExprKind::If {
            condition,
            then_branch,
            else_branch,
        } => {
            collect_expr_reachability(condition, reachable);
            collect_expr_reachability(then_branch, reachable);
            if let Some(eb) = else_branch {
                collect_expr_reachability(eb, reachable);
            }
        }
        ExprKind::Cast { expr, target_type } => {
            collect_expr_reachability(expr, reachable);
            collect_type_names(target_type, reachable);
        }
        ExprKind::Paren(inner) => {
            collect_expr_reachability(inner, reachable);
        }
        _ => {}
    }
}

pub fn generate_c_header(items: &[Item]) -> String {
    let mut h = String::new();
    h.push_str("/* Generated by Lust AOT Compiler */\n");
    h.push_str("#ifndef LUST_GENERATED_H\n#define LUST_GENERATED_H\n\n");
    h.push_str("#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n");
    h.push_str("#include <stdint.h>\n#include <stdbool.h>\n#include <stddef.h>\n\n");

    for item in items {
        if let ItemKind::Struct(s) = &item.kind {
            h.push_str(&format!("typedef struct {0} {0};\n", s.name));
        }
    }
    h.push('\n');

    for item in items {
        if let ItemKind::Struct(s) = &item.kind {
            h.push_str(&format!("struct {} {{\n", s.name));
            for f in &s.fields {
                let c_ty = c_type_from_lust(&f.ty);
                h.push_str(&format!("    {} {};\n", c_ty, f.name));
            }
            h.push_str("};\n\n");
        }
    }

    for item in items {
        if let ItemKind::Function(f) = &item.kind {
            let clean_name = f.name.rsplit('.').next().unwrap_or(&f.name);
            let ret_c = if let Some(ret) = &f.return_type {
                c_type_from_lust(ret)
            } else {
                "void".to_string()
            };
            let mut params_c = Vec::new();
            for p in &f.params {
                let p_c = c_type_from_lust(&p.ty);
                params_c.push(format!("{} {}", p_c, p.name));
            }
            let params_str = if params_c.is_empty() {
                "void".to_string()
            } else {
                params_c.join(", ")
            };
            h.push_str(&format!("{} {}({});\n", ret_c, clean_name, params_str));
        }
    }

    h.push_str("\n#ifdef __cplusplus\n}\n#endif\n\n#endif /* LUST_GENERATED_H */\n");
    h
}

fn c_type_from_lust(ty: &Type) -> String {
    match &ty.kind {
        TypeKind::Int => "int64_t".to_string(),
        TypeKind::Float => "double".to_string(),
        TypeKind::Bool => "bool".to_string(),
        TypeKind::String => "const char*".to_string(),
        TypeKind::Unit => "void".to_string(),
        TypeKind::Named(name) => format!("const {}*", name),
        TypeKind::Pointer { mutable, pointee } => {
            if *mutable {
                format!("{}*", c_type_from_lust(pointee))
            } else {
                format!("const {}*", c_type_from_lust(pointee))
            }
        }
        _ => "void*".to_string(),
    }
}

/// Returns the nominal C ABI descriptor for a struct definition.
pub fn struct_c_abi_descriptor(s: &crate::ast::StructDef) -> crate::data::LogicalLayoutV1 {
    crate::data::materialize::struct_def_to_layout(s)
}

/// Verifies that a struct definition's nominal layout matches the C ABI descriptor field-for-field.
pub fn verify_struct_c_abi_layout(
    s: &crate::ast::StructDef,
    layout: &crate::data::LogicalLayoutV1,
) -> bool {
    if s.name != layout.type_name {
        return false;
    }
    if s.fields.len() != layout.fields.len() {
        return false;
    }
    for (i, (f, desc)) in s.fields.iter().zip(&layout.fields).enumerate() {
        if f.name != desc.name || desc.ordinal as usize != i {
            return false;
        }
    }
    true
}
