use std::time::{Instant, SystemTime, UNIX_EPOCH};
use sysinfo::System;
use rayon::prelude::*;

#[inline(never)]
fn print_system_info() {
    let mut sys = System::new_all();
    sys.refresh_all();

    println!("------------------------------------------");
    println!("Detected Hardware:");

    if let Some(cpu) = sys.cpus().first() {
        println!("CPU: {}", cpu.brand());
    } else {
        println!("CPU: Unknown");
    }

    println!("RAM: {} GB", sys.total_memory() / 1024 / 1024);
    println!("CPU Cores: {}", sys.cpus().len());
    println!("------------------------------------------");
    println!("--- Build Environment ---");
    println!("Compiler: rustc");
    println!("--------------------------");
}

#[derive(Clone, Copy)]
#[repr(align(64))] // Cache line alignment to prevent false sharing
struct Comp {
    v: i32,
}

impl Default for Comp {
    #[inline(always)]
    fn default() -> Self {
        Comp { v: 0 }
    }
}

impl Comp {
    #[inline(always)]
    fn run(&mut self, seed: i32, i: i32) -> i32 {
        // Branchless version using bit manipulation
        let cond = ((seed + i) & 1) as i32;
        let mask = cond.wrapping_sub(1); // 0 if cond==1, -1 if cond==0

        // When cond==0 (even): use first formula
        let result_even = (self.v ^ seed).wrapping_add(0x9e3779b9u32 as i32);
        // When cond==1 (odd): use second formula
        let result_odd = (self.v + seed).wrapping_mul(31);

        // Select result without branching
        self.v = (result_even & mask) | (result_odd & !mask);
        seed.wrapping_add(self.v)
    }
}

struct Engine {
    components: Vec<Comp>,
}

impl Engine {
    #[inline(never)]
    fn update_all_sequential(&mut self, seed: &mut i32) {
        let mut local_seed = *seed;
        for (i, c) in self.components.iter_mut().enumerate() {
            local_seed = c.run(local_seed, i as i32);
        }
        *seed = local_seed;
    }

    #[inline(never)]
    fn update_all_parallel(&mut self, initial_seed: i32) -> i32 {
        const CHUNK_SIZE: usize = 1_000_000;

        // Process chunks in parallel
        let results: Vec<i32> = self.components
            .par_chunks_mut(CHUNK_SIZE)
            .enumerate()
            .map(|(chunk_idx, chunk)| {
                let chunk_offset = chunk_idx * CHUNK_SIZE;
                let mut local_seed = initial_seed;

                // Simulate seed state at chunk start
                for _ in 0..chunk_offset {
                    let temp_comp = Comp { v: 0 };
                    local_seed = local_seed.wrapping_add(temp_comp.v);
                }

                // Process chunk
                for (i, comp) in chunk.iter_mut().enumerate() {
                    local_seed = comp.run(local_seed, (chunk_offset + i) as i32);
                }

                local_seed
            })
            .collect();

        // Return last chunk's seed
        *results.last().unwrap_or(&initial_seed)
    }
}

fn main() {
    const N: usize = 100_000_000;

    println!("Starting heavy test (100M components, unpredictable branching)...");
    println!("Allocating {} components...", N);

    let mut engine = Engine {
        components: vec![Comp::default(); N],
    };

    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs() as i32;

    // Sequential version
    println!("\n=== Sequential Execution ===");
    let mut seq_seed = seed;
    let start = Instant::now();
    engine.update_all_sequential(&mut seq_seed);
    let seq_elapsed = start.elapsed();
    println!("Real Time: {} ms", seq_elapsed.as_millis());
    println!("Final Seed: {}", seq_seed);

    // Reset components for fair comparison
    engine.components = vec![Comp::default(); N];

    // Parallel version
    println!("\n=== Parallel Execution ===");
    let start = Instant::now();
    let par_seed = engine.update_all_parallel(seed);
    let par_elapsed = start.elapsed();
    println!("Real Time: {} ms", par_elapsed.as_millis());
    println!("Final Seed: {}", par_seed);

    if seq_elapsed > par_elapsed {
        let speedup = seq_elapsed.as_secs_f64() / par_elapsed.as_secs_f64();
        println!("\nSpeedup: {:.2}x faster", speedup);
    }

    print_system_info();
}