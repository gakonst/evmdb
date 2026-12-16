use std::collections::BTreeMap;
use std::sync::Barrier;
use std::sync::atomic::{AtomicU32, Ordering};

use tempodb_primitives::fork::ForkPolicy;
use tempodb_primitives::prng::Prng;
use tempodb_primitives::types::{Address, U256};

use crate::key::StateKey;
use crate::memory::{
    MvCanaries, MvMemory, MvMemoryConfig, MvReadOrigin, MvWrite, ReadEntry, apply_mv_write,
    u256_wrapping_add_u128, u256_wrapping_sub_u128,
};
use crate::scheduler::{ConflictScheduler, SchedulerConfig, TxAccessHints, TxHint};

fn slot_key(addr_id: u64, slot_id: u64) -> StateKey {
    StateKey::Slot(Address::from_u64(addr_id), U256::from_u64(slot_id))
}

fn acct_key(addr_id: u64) -> StateKey {
    StateKey::Account(Address::from_u64(addr_id))
}

fn lookup_write(writes: &[(StateKey, U256)], key: &StateKey) -> Option<U256> {
    writes
        .binary_search_by_key(key, |(k, _)| *k)
        .ok()
        .map(|i| writes[i].1)
}

#[test]
fn u256_limb_arithmetic_and_sub_bounded() {
    // Carry across 64-bit and 128-bit boundaries.
    let max_u64 = U256::from_u64(u64::MAX);
    let plus_one = u256_wrapping_add_u128(max_u64, 1);
    assert_eq!(plus_one, U256::from_u128(1u128 << 64));

    let back = u256_wrapping_sub_u128(plus_one, 1);
    assert_eq!(back, max_u64);

    let max_u128 = U256::from_u128(u128::MAX);
    let carry_128 = u256_wrapping_add_u128(max_u128, 1);
    let back_128 = u256_wrapping_sub_u128(carry_128, 1);
    assert_eq!(back_128, max_u128);

    // Commutative signed DeltaAdd mod 2^256.
    let base = U256::from_u64(100);
    let a = apply_mv_write(
        apply_mv_write(base, MvWrite::DeltaAdd(-250)),
        MvWrite::DeltaAdd(400),
    );
    let b = apply_mv_write(
        apply_mv_write(base, MvWrite::DeltaAdd(400)),
        MvWrite::DeltaAdd(-250),
    );
    assert_eq!(a, U256::from_u64(250));
    assert_eq!(a, b);

    // SubBounded respects floor.
    let v = U256::from_u64(100);
    let v1 = apply_mv_write(
        v,
        MvWrite::SubBounded {
            amount: 60,
            floor: 40,
        },
    );
    assert_eq!(v1, U256::from_u64(40));
    let v2 = apply_mv_write(
        v1,
        MvWrite::SubBounded {
            amount: 1,
            floor: 40,
        },
    );
    assert_eq!(v2, U256::from_u64(40));
}

#[test]
fn block_stm_parallel_matches_sequential_high_contention() {
    let policy = ForkPolicy::mainnet_today();
    let num_txs = 320usize;
    let num_keys = 12u64;

    let mut total_aborts = 0u64;
    let mut total_reexecs = 0u64;
    for seed in [11u64, 42u64, 1337u64] {
        let mut rng = Prng::from_seed(seed);
        let mut ops = Vec::with_capacity(num_txs);
        let mut hints = Vec::with_capacity(num_txs);

        for tx_idx in 0..num_txs {
            let src = slot_key(1, rng.range_u64(num_keys));
            let dst = slot_key(1, rng.range_u64(num_keys));
            let amount = rng.range_u64(50) + 1;
            let fee_delta = (rng.range_u64(10) + 1) as i128;
            let mode = rng.range_u64(5);
            ops.push((src, dst, amount, fee_delta, mode));
            hints.push(TxAccessHints::from_hint(TxHint::new(
                tx_idx as u32,
                Address::from_u64(1),
                0xa905_9cbb,
                0,
                0,
                false,
            )));
        }

        let fee_key = acct_key(0xFEE0);
        let base_reader = |k: &StateKey| -> U256 {
            match k {
                StateKey::Account(_) => U256::from_u64(1_000_000),
                StateKey::Slot(_, s) => U256::from_u64(10_000 + s.as_u64_low() * 100),
            }
        };

        let mut seq_sched = ConflictScheduler::new(SchedulerConfig::default());
        let seq_report =
            seq_sched.execute_block_parallel(&hints, base_reader, &policy, 1, |h, ctx| {
                let (src, dst, amount, fee_delta, mode) = ops[h.hint.tx_idx as usize];
                match mode {
                    0..=2 => {
                        let s_val = ctx.read(src);
                        let d_val = ctx.read(dst);
                        if s_val >= U256::from_u64(amount) {
                            if src == dst {
                                ctx.write_value(src, s_val);
                            } else {
                                ctx.write_value(src, u256_wrapping_sub_u128(s_val, amount as u128));
                                ctx.write_value(dst, u256_wrapping_add_u128(d_val, amount as u128));
                            }
                        }
                        ctx.write_delta(fee_key, fee_delta);
                    }
                    3 => {
                        ctx.write_sub_bounded(src, amount as u128, 500);
                        ctx.write_delta(dst, amount as i128);
                        ctx.write_delta(fee_key, fee_delta);
                    }
                    _ => {
                        let cur = ctx.read(src);
                        let next = u256_wrapping_add_u128(cur, amount as u128);
                        ctx.write_value(src, next);
                        ctx.write_delta(fee_key, fee_delta);
                    }
                }
            });

        let mut par_sched = ConflictScheduler::new(SchedulerConfig::default());
        let par_report =
            par_sched.execute_block_parallel(&hints, base_reader, &policy, 16, |h, ctx| {
                let (src, dst, amount, fee_delta, mode) = ops[h.hint.tx_idx as usize];
                match mode {
                    0..=2 => {
                        let s_val = ctx.read(src);
                        let d_val = ctx.read(dst);
                        if s_val >= U256::from_u64(amount) {
                            if src == dst {
                                ctx.write_value(src, s_val);
                            } else {
                                ctx.write_value(src, u256_wrapping_sub_u128(s_val, amount as u128));
                                ctx.write_value(dst, u256_wrapping_add_u128(d_val, amount as u128));
                            }
                        }
                        ctx.write_delta(fee_key, fee_delta);
                    }
                    3 => {
                        ctx.write_sub_bounded(src, amount as u128, 500);
                        ctx.write_delta(dst, amount as i128);
                        ctx.write_delta(fee_key, fee_delta);
                    }
                    _ => {
                        let cur = ctx.read(src);
                        let next = u256_wrapping_add_u128(cur, amount as u128);
                        ctx.write_value(src, next);
                        ctx.write_delta(fee_key, fee_delta);
                    }
                }
            });

        assert_eq!(
            par_report.final_writes, seq_report.final_writes,
            "parallel Block-STM must match sequential bit-exact for seed {seed}"
        );
        assert_eq!(
            ConflictScheduler::hash_write_set(&par_report.final_writes),
            ConflictScheduler::hash_write_set(&seq_report.final_writes)
        );
        assert!(par_report.validation_checks >= num_txs as u64);
        total_aborts += par_report.aborts;
        total_reexecs += par_report.re_executions;
    }
    assert!(
        total_aborts > 0,
        "high-contention workload should trigger aborts"
    );
    assert_eq!(total_aborts, total_reexecs);
}

#[test]
fn delta_add_zero_aborts_and_rogue_sload_exact_prefix_sum() {
    let policy = ForkPolicy::mainnet_today(); // deferred_fees == false
    let fee_manager = acct_key(0xFEE1);
    let total_supply = slot_key(0x5099, 0);
    let base_fee = 10_000u64;
    let base_supply = 1_000_000u64;

    let base_reader = |k: &StateKey| -> U256 {
        if *k == fee_manager {
            U256::from_u64(base_fee)
        } else if *k == total_supply {
            U256::from_u64(base_supply)
        } else {
            U256::ZERO
        }
    };

    // Part A: Pure commutative DeltaAdd across 16 threads -> 0 aborts!
    let n_pure = 512usize;
    let pure_hints: Vec<TxAccessHints> = (0..n_pure)
        .map(|i| {
            TxAccessHints::from_hint(TxHint::new(
                i as u32,
                Address::from_u64(0x20),
                0x1111_2222,
                0,
                0,
                false,
            ))
        })
        .collect();

    let mut sched = ConflictScheduler::new(SchedulerConfig::default());
    let seq_pure = sched.execute_block_parallel(&pure_hints, base_reader, &policy, 1, |h, ctx| {
        let fee = (h.hint.tx_idx as i128) + 1;
        ctx.write_delta(fee_manager, fee);
        ctx.write_delta(total_supply, 100);
    });
    let par_pure = sched.execute_block_parallel(&pure_hints, base_reader, &policy, 16, |h, ctx| {
        let fee = (h.hint.tx_idx as i128) + 1;
        ctx.write_delta(fee_manager, fee);
        ctx.write_delta(total_supply, 100);
    });

    assert_eq!(par_pure.aborts, 0);
    assert_eq!(par_pure.re_executions, 0);
    assert_eq!(par_pure.delta_folds, (n_pure as u64) * 2);
    assert_eq!(par_pure.final_writes, seq_pure.final_writes);

    // Part B: Rogue txs SLOAD FeeManager mid-block (deferred_fees = false) -> exact prefix sum!
    let n_rogue = 256usize;
    let rogue_indices = [40u32, 128u32, 210u32];
    let rogue_hints: Vec<TxAccessHints> = (0..n_rogue)
        .map(|i| {
            TxAccessHints::from_hint(TxHint::new(
                i as u32,
                Address::from_u64(0x21),
                0x3333_4444,
                0,
                0,
                false,
            ))
        })
        .collect();

    let seq_rogue =
        sched.execute_block_parallel(&rogue_hints, base_reader, &policy, 1, |h, ctx| {
            let idx = h.hint.tx_idx;
            if rogue_indices.contains(&idx) {
                let observed = ctx.read(fee_manager);
                ctx.write_value(slot_key(0xA001, idx as u64), observed);
            }
            ctx.write_delta(fee_manager, (idx as i128) + 1);
        });

    let par_rogue =
        sched.execute_block_parallel(&rogue_hints, base_reader, &policy, 16, |h, ctx| {
            let idx = h.hint.tx_idx;
            if rogue_indices.contains(&idx) {
                let observed = ctx.read(fee_manager);
                ctx.write_value(slot_key(0xA001, idx as u64), observed);
            }
            ctx.write_delta(fee_manager, (idx as i128) + 1);
        });

    assert_eq!(par_rogue.final_writes, seq_rogue.final_writes);
    assert!(par_rogue.rogue_materializations >= rogue_indices.len() as u64);

    // Verify exact arithmetic prefix sum at every rogue tx index: base_fee + sum(1..=idx).
    for &r_idx in &rogue_indices {
        let expected_prefix = base_fee + (r_idx as u64) * ((r_idx as u64) + 1) / 2;
        let recorded = lookup_write(&par_rogue.final_writes, &slot_key(0xA001, r_idx as u64));
        assert_eq!(recorded, Some(U256::from_u64(expected_prefix)));
    }
}

#[test]
fn tip2_deferred_fees_zero_barrier_and_exact_final_balance() {
    let policy = ForkPolicy::rung2_deferred_fees_and_root();
    assert!(policy.deferred_fees);

    let fee_manager = acct_key(0xFEE2);
    let base_fee = 50_000u64;
    let base_reader = |k: &StateKey| -> U256 {
        if *k == fee_manager {
            U256::from_u64(base_fee)
        } else {
            U256::ZERO
        }
    };

    let n = 256usize;
    let reader_indices = [32u32, 128u32, 220u32];
    let hints: Vec<TxAccessHints> = (0..n)
        .map(|i| {
            TxAccessHints::from_hint(TxHint::new(
                i as u32,
                Address::from_u64(0x22),
                0x5555_6666,
                0,
                0,
                false,
            ))
        })
        .collect();

    let mut sched = ConflictScheduler::new(SchedulerConfig::default());
    let seq = sched.execute_block_parallel(&hints, base_reader, &policy, 1, |h, ctx| {
        let idx = h.hint.tx_idx;
        if reader_indices.contains(&idx) {
            let res = ctx.read_result(fee_manager);
            assert_eq!(res.value, U256::from_u64(base_fee));
            assert!(matches!(
                res.origin,
                MvReadOrigin::DeferredBase | MvReadOrigin::Base
            ));
            ctx.write_value(slot_key(0xB001, idx as u64), res.value);
        }
        ctx.write_delta(fee_manager, 7);
    });

    let par = sched.execute_block_parallel(&hints, base_reader, &policy, 16, |h, ctx| {
        let idx = h.hint.tx_idx;
        if reader_indices.contains(&idx) {
            let res = ctx.read_result(fee_manager);
            assert_eq!(res.value, U256::from_u64(base_fee));
            ctx.write_value(slot_key(0xB001, idx as u64), res.value);
        }
        ctx.write_delta(fee_manager, 7);
    });

    assert_eq!(par.aborts, 0);
    assert_eq!(par.re_executions, 0);
    assert_eq!(par.rogue_materializations, 0);
    assert_eq!(par.final_writes, seq.final_writes);

    let expected_final_fee = base_fee + (n as u64) * 7;
    assert_eq!(
        lookup_write(&par.final_writes, &fee_manager),
        Some(U256::from_u64(expected_final_fee))
    );
    for &r_idx in &reader_indices {
        assert_eq!(
            lookup_write(&par.final_writes, &slot_key(0xB001, r_idx as u64)),
            Some(U256::from_u64(base_fee))
        );
    }
}

#[test]
fn tip4_static_dag_zero_aborts_zero_validations_and_bit_exact() {
    let policy = ForkPolicy::rung3_enforced_access_lists();
    assert!(policy.enforced_access_lists);

    let mut rng = Prng::from_seed(9001);
    let n = 300usize;
    let num_keys = 20u64;
    let mut ops = Vec::with_capacity(n);
    let mut hints = Vec::with_capacity(n);

    for tx_idx in 0..n {
        let k_read = slot_key(7, rng.range_u64(num_keys));
        let k_write = slot_key(7, rng.range_u64(num_keys));
        let inc = rng.range_u64(25) + 1;
        ops.push((k_read, k_write, inc));
        hints.push(TxAccessHints::with_keys(
            tx_idx as u32,
            Address::from_u64(7),
            0x7777_8888,
            &[k_read, k_write],
            &[k_write],
            true,
        ));
    }

    let base_reader = |k: &StateKey| -> U256 {
        match k {
            StateKey::Slot(_, s) => U256::from_u64(1000 + s.as_u64_low()),
            StateKey::Account(_) => U256::ZERO,
        }
    };

    let mut sched = ConflictScheduler::new(SchedulerConfig::default());
    let seq = sched.execute_block_parallel(&hints, base_reader, &policy, 1, |h, ctx| {
        let (k_read, k_write, inc) = ops[h.hint.tx_idx as usize];
        let r = ctx.read(k_read);
        let w = ctx.read(k_write);
        let next = u256_wrapping_add_u128(w, (r.as_u64_low() & 0xff) as u128 + inc as u128);
        ctx.write_value(k_write, next);
    });

    let exec_counts: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
    let par = sched.execute_block_parallel(&hints, base_reader, &policy, 16, |h, ctx| {
        let idx = h.hint.tx_idx as usize;
        exec_counts[idx].fetch_add(1, Ordering::Relaxed);
        let (k_read, k_write, inc) = ops[idx];
        let r = ctx.read(k_read);
        let w = ctx.read(k_write);
        let next = u256_wrapping_add_u128(w, (r.as_u64_low() & 0xff) as u128 + inc as u128);
        ctx.write_value(k_write, next);
    });

    assert!(par.used_static_dag);
    assert_eq!(par.aborts, 0);
    assert_eq!(par.re_executions, 0);
    assert_eq!(par.validation_checks, 0);
    assert!(par.lane_stats.dag_waves > 1);
    assert_eq!(par.final_writes, seq.final_writes);

    // Every transaction executed EXACTLY once.
    for (idx, c) in exec_counts.iter().enumerate() {
        assert_eq!(
            c.load(Ordering::Relaxed),
            1,
            "tx {idx} did not execute exactly once"
        );
    }
}

#[test]
fn pinned_user_vault_lane_zero_aborts_with_15_parallel_cores() {
    let policy = ForkPolicy::mainnet_today();
    let user_vault = Address::from_u64(0x7A01_7000);
    let vault_selector = 0xd0e3_0db0u32;
    let tip20_token = Address::from_u64(0x2020_0001);
    let transfer_selector = 0xa905_9cbbu32;

    let vault_balance_key = slot_key(0x7A01_7000, 0);
    let vault_count = 128usize;
    let transfer_count = 512usize;
    let total = vault_count + transfer_count;

    let mut hints = Vec::with_capacity(total);
    let mut is_vault = Vec::with_capacity(total);
    let mut next_transfer_acct = 10_000u64;
    let mut transfer_targets = Vec::with_capacity(total);

    // Interleave UserVault txs and disjoint TIP-20 transfers.
    let mut v_rem = vault_count;
    let mut t_rem = transfer_count;
    for tx_idx in 0..total {
        if v_rem > 0 && (tx_idx % 5 == 0 || t_rem == 0) {
            hints.push(TxAccessHints::from_hint(TxHint::new(
                tx_idx as u32,
                user_vault,
                vault_selector,
                0,
                0,
                false,
            )));
            is_vault.push(true);
            transfer_targets.push(0);
            v_rem -= 1;
        } else {
            hints.push(TxAccessHints::from_hint(TxHint::new(
                tx_idx as u32,
                tip20_token,
                transfer_selector,
                0,
                0,
                false,
            )));
            is_vault.push(false);
            transfer_targets.push(next_transfer_acct);
            next_transfer_acct += 2;
            t_rem -= 1;
        }
    }

    let base_reader = |_: &StateKey| U256::from_u64(100_000);

    let mut sched = ConflictScheduler::new(SchedulerConfig::default());
    let lane_id = sched.register_hot_domain(user_vault, vault_selector);
    assert_eq!(lane_id, Some(0));

    let seq = sched.execute_block_parallel(&hints, base_reader, &policy, 1, |h, ctx| {
        let idx = h.hint.tx_idx as usize;
        if is_vault[idx] {
            let cur = ctx.read(vault_balance_key);
            ctx.write_value(vault_balance_key, u256_wrapping_add_u128(cur, 17));
        } else {
            let a = slot_key(0x2020_0001, transfer_targets[idx]);
            let b = slot_key(0x2020_0001, transfer_targets[idx] + 1);
            let va = ctx.read(a);
            let vb = ctx.read(b);
            ctx.write_value(a, u256_wrapping_sub_u128(va, 5));
            ctx.write_value(b, u256_wrapping_add_u128(vb, 5));
        }
    });

    let par = sched.execute_block_parallel(&hints, base_reader, &policy, 16, |h, ctx| {
        let idx = h.hint.tx_idx as usize;
        if is_vault[idx] {
            let cur = ctx.read(vault_balance_key);
            ctx.write_value(vault_balance_key, u256_wrapping_add_u128(cur, 17));
        } else {
            let a = slot_key(0x2020_0001, transfer_targets[idx]);
            let b = slot_key(0x2020_0001, transfer_targets[idx] + 1);
            let va = ctx.read(a);
            let vb = ctx.read(b);
            ctx.write_value(a, u256_wrapping_sub_u128(va, 5));
            ctx.write_value(b, u256_wrapping_add_u128(vb, 5));
        }
    });

    assert_eq!(par.lane_stats.pinned_lanes, 1);
    assert_eq!(par.lane_stats.pinned_txs, vault_count);
    assert_eq!(par.lane_stats.parallel_txs, transfer_count);
    assert_eq!(par.aborts, 0);
    assert_eq!(par.re_executions, 0);
    assert_eq!(par.final_writes, seq.final_writes);
    assert_eq!(
        lookup_write(&par.final_writes, &vault_balance_key),
        Some(U256::from_u64(100_000 + (vault_count as u64) * 17))
    );
}

#[test]
fn all_three_mv_canaries_trigger_failures_when_enabled() {
    let policy = ForkPolicy::mainnet_today();

    // 1. Canary: skip_read_validation
    {
        let hot_key = slot_key(0xCA01, 0);
        let base_reader = |_: &StateKey| U256::from_u64(10);

        // Unit check on MvMemory::validate_read_set directly.
        let mv_normal = MvMemory::new(MvMemoryConfig::default());
        mv_normal.reset(4);
        let r0 = mv_normal.read(1, hot_key, U256::from_u64(10), false);
        assert_eq!(r0.origin, MvReadOrigin::Base);
        mv_normal.write_value(0, 0, hot_key, U256::from_u64(99));
        let reads = [ReadEntry {
            key: hot_key,
            origin: r0.origin,
            deferred_fees: false,
        }];
        assert!(!mv_normal.validate_read_set(1, &reads));

        let mv_canary = MvMemory::new(MvMemoryConfig {
            canaries: MvCanaries {
                skip_read_validation: true,
                ..MvCanaries::NONE
            },
            ..MvMemoryConfig::default()
        });
        mv_canary.reset(4);
        let rc = mv_canary.read(1, hot_key, U256::from_u64(10), false);
        mv_canary.write_value(0, 0, hot_key, U256::from_u64(99));
        let reads_c = [ReadEntry {
            key: hot_key,
            origin: rc.origin,
            deferred_fees: false,
        }];
        assert!(mv_canary.validate_read_set(1, &reads_c));

        // End-to-end scheduler check with barrier forcing tx 1 to read before tx 0 writes.
        let hints = [
            TxAccessHints::from_hint(TxHint::new(0, Address::from_u64(1), 1, 0, 0, false)),
            TxAccessHints::from_hint(TxHint::new(1, Address::from_u64(1), 1, 0, 0, false)),
        ];

        let mut seq_sched = ConflictScheduler::new(SchedulerConfig::default());
        let seq = seq_sched.execute_block_parallel(&hints, base_reader, &policy, 1, |h, ctx| {
            let v = ctx.read(hot_key);
            let add = if h.hint.tx_idx == 0 { 50 } else { 5 };
            ctx.write_value(hot_key, u256_wrapping_add_u128(v, add));
        });

        let barrier = Barrier::new(2);
        let mut canary_sched = ConflictScheduler::new(SchedulerConfig {
            memory: MvMemoryConfig {
                canaries: MvCanaries {
                    skip_read_validation: true,
                    ..MvCanaries::NONE
                },
                ..MvMemoryConfig::default()
            },
            ..SchedulerConfig::default()
        });
        let bad = canary_sched.execute_block_parallel(&hints, base_reader, &policy, 2, |h, ctx| {
            if h.hint.tx_idx == 0 {
                // Wait until tx 1 has read the stale base value.
                let _ = barrier.wait();
                let v = ctx.read(hot_key);
                ctx.write_value(hot_key, u256_wrapping_add_u128(v, 50));
            } else {
                let v = ctx.read(hot_key);
                let _ = barrier.wait();
                ctx.write_value(hot_key, u256_wrapping_add_u128(v, 5));
            }
        });
        assert_ne!(
            bad.final_writes, seq.final_writes,
            "skip_read_validation canary must cause divergence from sequential"
        );
    }

    // 2. Canary: skip_rogue_sload_materialize
    {
        let fee_key = acct_key(0xCA02);
        let out_key = slot_key(0xCA02, 99);
        let base_reader = |k: &StateKey| {
            if *k == fee_key {
                U256::from_u64(100)
            } else {
                U256::ZERO
            }
        };
        let hints = [
            TxAccessHints::from_hint(TxHint::new(0, Address::from_u64(2), 1, 0, 0, false)),
            TxAccessHints::from_hint(TxHint::new(1, Address::from_u64(2), 1, 0, 0, false)),
        ];

        let mut normal_sched = ConflictScheduler::new(SchedulerConfig::default());
        let seq = normal_sched.execute_block_parallel(&hints, base_reader, &policy, 1, |h, ctx| {
            if h.hint.tx_idx == 0 {
                ctx.write_delta(fee_key, 25);
            } else {
                let observed = ctx.read(fee_key);
                ctx.write_value(out_key, observed);
            }
        });

        let mut canary_sched = ConflictScheduler::new(SchedulerConfig {
            memory: MvMemoryConfig {
                canaries: MvCanaries {
                    skip_rogue_sload_materialize: true,
                    ..MvCanaries::NONE
                },
                ..MvMemoryConfig::default()
            },
            ..SchedulerConfig::default()
        });
        let bad = canary_sched.execute_block_parallel(&hints, base_reader, &policy, 1, |h, ctx| {
            if h.hint.tx_idx == 0 {
                ctx.write_delta(fee_key, 25);
            } else {
                let observed = ctx.read(fee_key);
                ctx.write_value(out_key, observed);
            }
        });
        assert_eq!(
            lookup_write(&seq.final_writes, &out_key),
            Some(U256::from_u64(125))
        );
        assert_eq!(
            lookup_write(&bad.final_writes, &out_key),
            Some(U256::from_u64(100))
        );
        assert_ne!(bad.final_writes, seq.final_writes);
    }

    // 3. Canary: drop_delta_fold
    {
        let fee_key = acct_key(0xCA03);
        let base_reader = |_: &StateKey| U256::from_u64(500);
        let hints = [
            TxAccessHints::from_hint(TxHint::new(0, Address::from_u64(3), 1, 0, 0, false)),
            TxAccessHints::from_hint(TxHint::new(1, Address::from_u64(3), 1, 0, 0, false)),
        ];

        let mut normal_sched = ConflictScheduler::new(SchedulerConfig::default());
        let seq = normal_sched.execute_block_parallel(&hints, base_reader, &policy, 1, |_, ctx| {
            ctx.write_delta(fee_key, 40);
        });

        let mut canary_sched = ConflictScheduler::new(SchedulerConfig {
            memory: MvMemoryConfig {
                canaries: MvCanaries {
                    drop_delta_fold: true,
                    ..MvCanaries::NONE
                },
                ..MvMemoryConfig::default()
            },
            ..SchedulerConfig::default()
        });
        let bad = canary_sched.execute_block_parallel(&hints, base_reader, &policy, 4, |_, ctx| {
            ctx.write_delta(fee_key, 40);
        });
        assert_eq!(
            lookup_write(&seq.final_writes, &fee_key),
            Some(U256::from_u64(580))
        );
        assert_eq!(lookup_write(&bad.final_writes, &fee_key), None);
        assert_ne!(bad.final_writes, seq.final_writes);
    }
}

#[test]
fn scheduler_reuses_preallocated_memory_across_blocks_without_leaking_state() {
    let policy = ForkPolicy::mainnet_today();
    let mut sched = ConflictScheduler::new(SchedulerConfig::default());

    let mut persistent_state: BTreeMap<StateKey, U256> = BTreeMap::new();

    for block in 0u64..8 {
        let hints: Vec<TxAccessHints> = (0..64)
            .map(|i| {
                TxAccessHints::from_hint(TxHint::new(
                    i as u32,
                    Address::from_u64(block + 1),
                    0xabcd_0001,
                    0,
                    0,
                    false,
                ))
            })
            .collect();

        let snapshot = persistent_state.clone();
        let base_reader = |k: &StateKey| snapshot.get(k).copied().unwrap_or(U256::ZERO);

        let report = sched.execute_block_parallel(&hints, base_reader, &policy, 8, |h, ctx| {
            let k = slot_key(block + 1, (h.hint.tx_idx % 8) as u64);
            let cur = ctx.read(k);
            ctx.write_value(k, u256_wrapping_add_u128(cur, 1));
        });

        assert_eq!(report.final_writes.len(), 8);
        for (k, v) in report.final_writes {
            assert_eq!(v, U256::from_u64(8));
            persistent_state.insert(k, v);
        }
    }

    assert_eq!(persistent_state.len(), 64);
}

#[test]
fn multi_domain_lane_pinning_dex_sides_and_zone_portal_zero_aborts() {
    let policy = ForkPolicy::mainnet_today();
    let user_vault = Address::from_u64(0x8000_0001);
    let dex = Address::from_u64(0x8000_0002);
    let zone_portal = Address::from_u64(0x8000_0003);
    let tip20 = Address::from_u64(0x8000_0099);

    let mut sched = ConflictScheduler::new(SchedulerConfig::default());
    // 1 UserVault + 6 StablecoinDEX orderbook sides + 1 ZonePortal = 8 pinned lanes.
    assert!(sched.register_hot_domain(user_vault, 0x0001).is_some());
    for side in 0u32..6 {
        assert!(sched.register_hot_domain(dex, 0x1000 + side).is_some());
    }
    assert!(sched.register_hot_domain(zone_portal, 0x2001).is_some());

    let n = 400usize;
    let mut hints = Vec::with_capacity(n);
    for i in 0..n {
        let bucket = i % 10;
        let (target, sel) = match bucket {
            0 => (user_vault, 0x0001),
            1..=6 => (dex, 0x1000 + (bucket as u32 - 1)),
            7 => (zone_portal, 0x2001),
            _ => (tip20, 0xa905_9cbb),
        };
        hints.push(TxAccessHints::from_hint(TxHint::new(
            i as u32, target, sel, 0, 0, false,
        )));
    }

    let base_reader = |_: &StateKey| U256::from_u64(1_000);
    let exec = |h: &TxAccessHints, ctx: &mut crate::scheduler::TxContext<'_, _>| {
        let k = if h.hint.target == tip20 {
            slot_key(0x8000_0099, h.hint.tx_idx as u64)
        } else {
            StateKey::Slot(h.hint.target, U256::from_u64(h.hint.selector as u64))
        };
        let cur = ctx.read(k);
        ctx.write_value(k, u256_wrapping_add_u128(cur, 1));
    };

    let seq = sched.execute_block_parallel(&hints, base_reader, &policy, 1, exec);
    let par = sched.execute_block_parallel(&hints, base_reader, &policy, 16, exec);

    assert_eq!(par.lane_stats.pinned_lanes, 8);
    assert_eq!(par.lane_stats.pinned_txs, 320);
    assert_eq!(par.lane_stats.parallel_txs, 80);
    assert_eq!(par.aborts, 0);
    assert_eq!(par.re_executions, 0);
    assert_eq!(par.final_writes, seq.final_writes);
}

#[test]
fn register_hot_domain_lane_pins_multiple_selectors_to_same_lane_zero_aborts() {
    let policy = ForkPolicy::mainnet_today();
    let user_vault = Address::from_u64(0x9000_0001);
    let tip20 = Address::from_u64(0x9000_0002);
    const DEPOSIT_SEL: u32 = 0xd0e3_0db0;
    const WITHDRAW_SEL: u32 = 0x2e1a_7d4d;

    let mut sched = ConflictScheduler::new(SchedulerConfig::default());
    assert_eq!(
        sched.register_hot_domain_lane(user_vault, DEPOSIT_SEL, 0),
        Some(0)
    );
    assert_eq!(
        sched.register_hot_domain_lane(user_vault, WITHDRAW_SEL, 0),
        Some(0)
    );
    // Out-of-range lane_id must be rejected.
    assert_eq!(
        sched.register_hot_domain_lane(
            user_vault,
            0x1234,
            crate::scheduler::MAX_PINNED_LANES as u16
        ),
        None
    );
    // Next auto-assigned domain picks lane 1 (not colliding with lane 0).
    let auto_lane = sched.register_hot_domain(Address::from_u64(0x9000_0003), 0xaaaa);
    assert_eq!(auto_lane, Some(1));

    let vault_bal = slot_key(0x9000_0001, 0);
    let n = 300usize;
    let mut hints = Vec::with_capacity(n);
    for i in 0..n {
        let (target, sel) = match i % 3 {
            0 => (user_vault, DEPOSIT_SEL),
            1 => (user_vault, WITHDRAW_SEL),
            _ => (tip20, 0xa905_9cbb),
        };
        hints.push(TxAccessHints::from_hint(TxHint::new(
            i as u32, target, sel, 0, 0, false,
        )));
    }

    let base_reader = |_: &StateKey| U256::from_u64(50_000);
    let exec = |h: &TxAccessHints, ctx: &mut crate::scheduler::TxContext<'_, _>| {
        if h.hint.target == user_vault {
            let cur = ctx.read(vault_bal);
            if h.hint.selector == DEPOSIT_SEL {
                ctx.write_value(vault_bal, u256_wrapping_add_u128(cur, 17));
            } else {
                ctx.write_value(vault_bal, u256_wrapping_sub_u128(cur, 7));
            }
        } else {
            let k = slot_key(0x9000_0002, h.hint.tx_idx as u64);
            let cur = ctx.read(k);
            ctx.write_value(k, u256_wrapping_add_u128(cur, 1));
        }
    };

    let seq = sched.execute_block_parallel(&hints, base_reader, &policy, 1, exec);
    let par = sched.execute_block_parallel(&hints, base_reader, &policy, 8, exec);

    assert_eq!(par.lane_stats.pinned_lanes, 1);
    assert_eq!(par.lane_stats.pinned_txs, 200);
    assert_eq!(par.lane_stats.parallel_txs, 100);
    assert_eq!(par.aborts, 0);
    assert_eq!(par.re_executions, 0);
    assert_eq!(par.final_writes, seq.final_writes);
    assert_eq!(
        lookup_write(&par.final_writes, &vault_bal),
        Some(U256::from_u64(50_000 + 100 * 17 - 100 * 7))
    );
}

#[test]
fn execute_block_parallel_into_and_finalize_writes_sharded_match_sequential() {
    let mut policy = ForkPolicy::mainnet_today();
    policy.deferred_fees = true;
    policy.enforced_access_lists = true;

    let mut sched = ConflictScheduler::new(SchedulerConfig::default());
    let fee_key = acct_key(0xFEE1);
    let n = 512usize;
    let mut hints = Vec::with_capacity(n);
    for i in 0..n {
        // Wave 0 has 256 disjoint keys; wave 1 depends on wave 0 keys (large waves >= 32),
        // plus a few small trailing waves.
        let slot_id = if i < 256 {
            i as u64
        } else if i < 500 {
            (i - 256) as u64
        } else {
            0
        };
        let k = slot_key(0x7001, slot_id);
        hints.push(TxAccessHints::with_keys(
            i as u32,
            Address::from_u64(0x7001),
            0x01,
            &[k],
            &[k],
            true,
        ));
    }

    let base_reader = |_: &StateKey| U256::from_u64(100);
    let exec = |h: &TxAccessHints, ctx: &mut crate::scheduler::TxContext<'_, _>| {
        let k = h.declared_reads()[0];
        let cur = ctx.read(k);
        ctx.write_value(k, u256_wrapping_add_u128(cur, 3));
        ctx.write_delta(fee_key, 5);
    };

    let seq = sched.execute_block_parallel(&hints, base_reader, &policy, 1, exec);
    let mut out_writes = Vec::with_capacity(512);
    let par =
        sched.execute_block_parallel_into(&hints, base_reader, &policy, 8, exec, &mut out_writes);

    assert!(par.used_static_dag);
    assert!(par.final_writes.is_empty());
    assert_eq!(par.aborts, 0);
    assert_eq!(out_writes, seq.final_writes);
    assert_eq!(
        lookup_write(&out_writes, &fee_key),
        Some(U256::from_u64(100 + (n as u64) * 5))
    );

    // Verify finalize_writes_sharded matches finalize_writes bit-for-bit.
    let mut shard_outs: [Vec<(StateKey, U256)>; crate::key::NUM_SHARDS] =
        core::array::from_fn(|_| Vec::new());
    sched
        .memory()
        .finalize_writes_sharded(base_reader, &mut shard_outs);
    let mut merged: Vec<(StateKey, U256)> = shard_outs.into_iter().flatten().collect();
    merged.sort_unstable_by_key(|(k, _)| *k);
    assert_eq!(merged, seq.final_writes);
}

#[test]
fn delta_only_o1_fast_path_handles_i128_overflow_and_canary() {
    let mem = MvMemory::new(MvMemoryConfig::default());
    mem.reset(4);
    let k = acct_key(0xDEAD);
    assert!(mem.write_delta(0, 0, k, i128::MAX));
    assert!(mem.write_delta(1, 0, k, i128::MAX));
    assert!(mem.write_delta(2, 0, k, 2));

    let mut out = Vec::new();
    mem.finalize_writes(|_| U256::ZERO, &mut out);
    assert_eq!(out.len(), 1);
    let expected = apply_mv_write(
        apply_mv_write(
            apply_mv_write(U256::ZERO, MvWrite::DeltaAdd(i128::MAX)),
            MvWrite::DeltaAdd(i128::MAX),
        ),
        MvWrite::DeltaAdd(2),
    );
    assert_eq!(out[0].1, expected);

    // Verify drop_delta_fold canary still drops delta-only O(1) keys.
    let mut canary_mem = MvMemory::new(MvMemoryConfig {
        canaries: MvCanaries {
            drop_delta_fold: true,
            ..MvCanaries::NONE
        },
        ..MvMemoryConfig::default()
    });
    canary_mem.reset(4);
    assert!(canary_mem.write_delta_fast(0, 0, k, 42, true));
    canary_mem.finalize_writes(|_| U256::ZERO, &mut out);
    assert!(
        out.is_empty(),
        "drop_delta_fold canary must drop O(1) delta-only keys"
    );
    canary_mem.set_canaries(MvCanaries::NONE);
    canary_mem.finalize_writes(|_| U256::ZERO, &mut out);
    assert_eq!(out, vec![(k, U256::from_u64(42))]);
}
