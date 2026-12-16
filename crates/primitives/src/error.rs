use core::fmt;

pub type Result<T> = core::result::Result<T, Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    Full {
        resource: &'static str,
        capacity: usize,
    },
    Busy {
        resource: &'static str,
    },
    EpochPinned {
        min_epoch: u64,
    },
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Full { resource, capacity } => {
                write!(f, "resource '{resource}' full (capacity={capacity})")
            }
            Self::Busy { resource } => write!(f, "resource '{resource}' busy"),
            Self::EpochPinned { min_epoch } => {
                write!(f, "cannot reclaim while reader pins epoch {min_epoch}")
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Refusal(Refusal),
    InvalidConfig(&'static str),
    InvalidInput(&'static str),
    Corrupt(&'static str),
    ChecksumMismatch {
        expected: u32,
        actual: u32,
    },
    Io {
        errno: i32,
        context: &'static str,
    },
    RootMismatch {
        expected: [u8; 32],
        actual: [u8; 32],
    },
    OutOfBounds {
        offset: u64,
        len: usize,
    },
    ExternalOwnerViolation,
    NotFound,
    Closed,
}

impl From<Refusal> for Error {
    #[inline]
    fn from(r: Refusal) -> Self {
        Self::Refusal(r)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Refusal(r) => write!(f, "refusal: {r}"),
            Self::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::Corrupt(msg) => write!(f, "corrupt data: {msg}"),
            Self::ChecksumMismatch { expected, actual } => {
                write!(
                    f,
                    "checksum mismatch: expected 0x{expected:08x}, actual 0x{actual:08x}"
                )
            }
            Self::Io { errno, context } => write!(f, "io error ({context}): errno={errno}"),
            Self::RootMismatch { expected, actual } => {
                write!(
                    f,
                    "state root mismatch: expected {:02x?}, actual {:02x?}",
                    &expected[..4],
                    &actual[..4]
                )
            }
            Self::OutOfBounds { offset, len } => {
                write!(f, "out of bounds: offset={offset}, len={len}")
            }
            Self::ExternalOwnerViolation => write!(f, "operation violates external owner boundary"),
            Self::NotFound => write!(f, "not found"),
            Self::Closed => write!(f, "closed"),
        }
    }
}

impl std::error::Error for Error {}
