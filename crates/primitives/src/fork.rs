//! Protocol fork policy and upgrade rungs for TempoDB.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NonceMode {
    /// T11 expiring-nonce ring buffer mode.
    T11Ring,
    /// Epoch-scoped drop-on-advance nonce mode.
    EpochDrop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CommitmentMode {
    /// Ethereum Merkle Patricia Trie with Keccak-256.
    EthMptKeccak,
    /// Flat binary Merkle commitment with BLAKE3-256.
    FlatBinaryBlake3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ForkPolicy {
    pub nonce_mode: NonceMode,
    pub deferred_fees: bool,
    pub delayed_root: bool,
    pub commitment: CommitmentMode,
    pub enforced_access_lists: bool,
    pub state_expiry: bool,
    pub expiring_nonce_capacity: u32,
    pub expiring_nonce_max_expiry_secs: u64,
}

impl Default for ForkPolicy {
    #[inline]
    fn default() -> Self {
        Self::mainnet_today()
    }
}

impl ForkPolicy {
    pub const DEFAULT_EXPIRING_NONCE_CAPACITY: u32 = 300_000;
    pub const DEFAULT_EXPIRING_NONCE_MAX_EXPIRY_SECS: u64 = 30;

    /// Current mainnet protocol rules.
    #[inline]
    pub const fn mainnet_today() -> Self {
        Self {
            nonce_mode: NonceMode::T11Ring,
            deferred_fees: false,
            delayed_root: false,
            commitment: CommitmentMode::EthMptKeccak,
            enforced_access_lists: false,
            state_expiry: false,
            expiring_nonce_capacity: Self::DEFAULT_EXPIRING_NONCE_CAPACITY,
            expiring_nonce_max_expiry_secs: Self::DEFAULT_EXPIRING_NONCE_MAX_EXPIRY_SECS,
        }
    }

    /// Rung 1: epoch-drop expiring nonces.
    #[inline]
    pub const fn rung1_epoch_nonces() -> Self {
        Self {
            nonce_mode: NonceMode::EpochDrop,
            ..Self::mainnet_today()
        }
    }

    /// Rung 2: epoch nonces plus deferred fee accounting and delayed state root.
    #[inline]
    pub const fn rung2_deferred_fees_and_root() -> Self {
        Self {
            deferred_fees: true,
            delayed_root: true,
            ..Self::rung1_epoch_nonces()
        }
    }

    /// Rung 3: rung 2 plus enforced transaction access lists.
    #[inline]
    pub const fn rung3_enforced_access_lists() -> Self {
        Self {
            enforced_access_lists: true,
            ..Self::rung2_deferred_fees_and_root()
        }
    }

    /// Rung 4: all protocol tips enabled (flat binary BLAKE3 commitment and state expiry).
    #[inline]
    pub const fn rung4_all_tips() -> Self {
        Self {
            commitment: CommitmentMode::FlatBinaryBlake3,
            state_expiry: true,
            ..Self::rung3_enforced_access_lists()
        }
    }

    /// Ordered ladder of all protocol upgrade rungs.
    pub const ALL_RUNGS: &'static [(&'static str, Self)] = &[
        ("mainnet_today", Self::mainnet_today()),
        ("rung1_epoch_nonces", Self::rung1_epoch_nonces()),
        (
            "rung2_deferred_fees_and_root",
            Self::rung2_deferred_fees_and_root(),
        ),
        (
            "rung3_enforced_access_lists",
            Self::rung3_enforced_access_lists(),
        ),
        ("rung4_all_tips", Self::rung4_all_tips()),
    ];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fork_policy_rungs_progress_monotonically() {
        let m = ForkPolicy::mainnet_today();
        let r1 = ForkPolicy::rung1_epoch_nonces();
        let r2 = ForkPolicy::rung2_deferred_fees_and_root();
        let r3 = ForkPolicy::rung3_enforced_access_lists();
        let r4 = ForkPolicy::rung4_all_tips();

        assert_eq!(m.nonce_mode, NonceMode::T11Ring);
        assert_eq!(m.commitment, CommitmentMode::EthMptKeccak);
        assert!(!m.deferred_fees && !m.delayed_root && !m.enforced_access_lists && !m.state_expiry);

        assert_eq!(r1.nonce_mode, NonceMode::EpochDrop);
        assert!(!r1.deferred_fees && !r1.delayed_root);

        assert!(r2.deferred_fees && r2.delayed_root);
        assert!(!r2.enforced_access_lists);

        assert!(r3.enforced_access_lists);
        assert_eq!(r3.commitment, CommitmentMode::EthMptKeccak);
        assert!(!r3.state_expiry);

        assert_eq!(r4.commitment, CommitmentMode::FlatBinaryBlake3);
        assert!(r4.state_expiry);

        assert_eq!(ForkPolicy::ALL_RUNGS.len(), 5);
        assert_eq!(ForkPolicy::ALL_RUNGS[0].1, m);
        assert_eq!(ForkPolicy::ALL_RUNGS[4].1, r4);
    }
}
