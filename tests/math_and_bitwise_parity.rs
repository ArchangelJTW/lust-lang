#![cfg(feature = "std")]
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use lust::{EmbeddedProgram, Value};

fn run_vm(source: &str, func: &str) -> lust::Result<Value> {
    let mut prog = EmbeddedProgram::builder()
        .module("main", source)
        .entry_module("main")
        .compile()?;
    prog.vm_mut().call(&format!("main.{}", func), vec![])
}

#[test]
fn test_precedence_and_associativity_vm() {
    let source = r#"
        function precedence_unary_pow(): int
            return -2 ^ 2
        end

        function right_assoc_pow(): int
            return 2 ^ 3 ^ 2
        end

        function left_assoc_sub(): int
            return 10 - 3 - 2
        end

        function shift_and_add(): int
            return 1 << 2 + 1
        end

        function bitwise_and_or(): int
            return 240 & 15 | 2
        end
    "#;

    assert_eq!(run_vm(source, "precedence_unary_pow").unwrap(), Value::Int(-4));
    assert_eq!(run_vm(source, "right_assoc_pow").unwrap(), Value::Int(512));
    assert_eq!(run_vm(source, "left_assoc_sub").unwrap(), Value::Int(5));
    assert_eq!(run_vm(source, "shift_and_add").unwrap(), Value::Int(8));
    assert_eq!(run_vm(source, "bitwise_and_or").unwrap(), Value::Int(2));
}

#[test]
fn test_floor_division_and_modulo_vm() {
    let source = r#"
        function floor_div_pos(): int
            return 7 // 2
        end

        function floor_div_neg_num(): int
            return -7 // 2
        end

        function floor_div_neg_den(): int
            return 7 // -2
        end

        function floor_div_both_neg(): int
            return -7 // -2
        end

        function modulo_neg(): int
            return -7 % 2
        end

        function modulo_den_neg(): int
            return 7 % -2
        end

        function floor_div_float(): float
            return 7.5 // 2.0
        end

        function floor_div_float_neg(): float
            return -7.5 // 2.0
        end
    "#;

    assert_eq!(run_vm(source, "floor_div_pos").unwrap(), Value::Int(3));
    assert_eq!(run_vm(source, "floor_div_neg_num").unwrap(), Value::Int(-4));
    assert_eq!(run_vm(source, "floor_div_neg_den").unwrap(), Value::Int(-4));
    assert_eq!(run_vm(source, "floor_div_both_neg").unwrap(), Value::Int(3));
    assert_eq!(run_vm(source, "modulo_neg").unwrap(), Value::Int(-1));
    assert_eq!(run_vm(source, "modulo_den_neg").unwrap(), Value::Int(1));
    assert_eq!(run_vm(source, "floor_div_float").unwrap(), Value::Float(3.0));
    assert_eq!(run_vm(source, "floor_div_float_neg").unwrap(), Value::Float(-4.0));
}

#[test]
fn test_bitwise_operators_vm() {
    let source = r#"
        function bit_and(): int
            return 240 & 60
        end

        function bit_or(): int
            return 240 | 15
        end

        function bit_xor_caret(): int
            return 255 ^^ 15
        end

        function bit_xor_tilde(): int
            return 255 ~ 15
        end

        function bit_not(): int
            return ~0
        end

        function shl(): int
            return 1 << 10
        end

        function shr_arithmetic(): int
            return -16 >> 2
        end
    "#;

    assert_eq!(run_vm(source, "bit_and").unwrap(), Value::Int(0x30));
    assert_eq!(run_vm(source, "bit_or").unwrap(), Value::Int(0xFF));
    assert_eq!(run_vm(source, "bit_xor_caret").unwrap(), Value::Int(0xF0));
    assert_eq!(run_vm(source, "bit_xor_tilde").unwrap(), Value::Int(0xF0));
    assert_eq!(run_vm(source, "bit_not").unwrap(), Value::Int(-1));
    assert_eq!(run_vm(source, "shl").unwrap(), Value::Int(1024));
    assert_eq!(run_vm(source, "shr_arithmetic").unwrap(), Value::Int(-4));
}

#[test]
fn test_compound_assignments_vm() {
    let source = r#"
        struct Counter
            count: int
        end

        function test_local_compound(): int
            local x: int = 10
            x += 5
            x -= 3
            x *= 2
            x //= 5
            x ^= 2
            x &= 7
            x |= 16
            x ^^= 3
            x <<= 2
            x >>= 1
            x %= 5
            return x
        end

        function test_field_compound(): int
            local c = Counter { count = 10 }
            c.count += 5
            c.count //= 2
            c.count ^= 2
            return c.count
        end

        function test_index_compound(): int
            local arr: Map<int, int> = { [1] = 20 }
            arr[1] += 10
            arr[1] //= 2
            return arr[1]
        end
    "#;

    assert_eq!(run_vm(source, "test_local_compound").unwrap(), Value::Int(3));
    assert_eq!(run_vm(source, "test_field_compound").unwrap(), Value::Int(49));
    assert_eq!(run_vm(source, "test_index_compound").unwrap(), Value::Int(15));
}

#[test]
fn test_error_cases_vm() {
    let div_zero = r#"
        function div_by_zero(): int
            return 10 // 0
        end
    "#;
    assert!(run_vm(div_zero, "div_by_zero").is_err());

    let mod_zero = r#"
        function mod_by_zero(): int
            return 10 % 0
        end
    "#;
    assert!(run_vm(mod_zero, "mod_by_zero").is_err());

    let neg_pow = r#"
        function neg_pow(): int
            return 2 ^ -1
        end
    "#;
    let err = run_vm(neg_pow, "neg_pow").unwrap_err();
    assert!(err.to_string().contains("Negative exponent"));
}
