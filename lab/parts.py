"""The parts of P-256 with the kernels and without, as tests in release mode, and the rate of ADC."""
import pathlib, subprocess

subprocess.run("lscpu | grep -E 'Model name'", shell=True)
path = pathlib.Path("src/nist/p256/mul/x86_64.rs")
path.write_text(path.read_text() + '''
#[cfg(test)]
mod parts {
    use super::*;
    use std::{hint::black_box, println, time::Instant};

    fn time(name: &str, each: u32, mut f: impl FnMut()) {
        let mut best = f64::MAX;
        for _ in 0..200 {
            let start = Instant::now();
            for _ in 0..200 {
                f();
            }
            best = best.min(start.elapsed().as_nanos() as f64 / 200.0 / f64::from(each));
        }
        println!("PART {name:28} {best:8.3} ns");
    }

    #[test]
    #[ignore]
    fn parts() {
        let kernels = Bmi2::get().unwrap();
        let g = Affine::from_table(&ODD_TABLE[0]);
        let b = Affine::from_table(&ODD_TABLE[5]);
        let start = Jacobian::from_affine(&g).double();
        let addend = Addend::new(Jacobian::from_affine(&b).double());
        let mut acc = Accumulator::new(kernels);
        acc.set_sum(&start);
        time("kernel double", 100, || (0..100).for_each(|_| acc.double()));
        acc.set_sum(&start);
        acc.set_addend_affine(&b);
        time("kernel add_affine", 100, || (0..100).for_each(|_| acc.add_affine()));
        acc.set_sum(&start);
        acc.addend().copy_from_slice(&words(addend.point));
        time("kernel add", 100, || (0..100).for_each(|_| acc.add()));
        let mut v = start;
        time("rust double", 100, || (0..100).for_each(|_| v = black_box(v.double())));
        let mut v = start;
        time("rust add_affine", 100, || (0..100).for_each(|_| v = black_box(v.add_affine(&b))));
        let mut v = start;
        time("rust add", 100, || (0..100).for_each(|_| v = black_box(v.add(&addend))));
        // One dependent instruction a cycle; independent chains of ADD and of ADC, each after a write of
        // the carry by the same chain.
        time("add, one chain (a cycle)", 1000, || unsafe {
            core::arch::asm!(".rept 1000", "add {a}, 1", ".endr", a = inout(reg) 0u64 => _);
        });
        time("add 0 and adc, 4 chains", 2000, || unsafe {
            core::arch::asm!(
                ".rept 250",
                "add {a}, 1", "adc {a}, 1", "add {b}, 1", "adc {b}, 1",
                "add {c}, 1", "adc {c}, 1", "add {d}, 1", "adc {d}, 1",
                ".endr",
                a = inout(reg) 0u64 => _, b = inout(reg) 0u64 => _,
                c = inout(reg) 0u64 => _, d = inout(reg) 0u64 => _);
        });
        time("the same with add only", 2000, || unsafe {
            core::arch::asm!(
                ".rept 250",
                "add {a}, 1", "add {a}, 1", "add {b}, 1", "add {b}, 1",
                "add {c}, 1", "add {c}, 1", "add {d}, 1", "add {d}, 1",
                ".endr",
                a = inout(reg) 0u64 => _, b = inout(reg) 0u64 => _,
                c = inout(reg) 0u64 => _, d = inout(reg) 0u64 => _);
        });
    }
}
''')
subprocess.run(["cargo", "test", "--quiet", "--locked", "--release", "--lib", "x86_64::parts", "--", "--ignored", "--nocapture", "--test-threads", "1"], check=True)
