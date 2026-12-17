//! Linux process I/O accounting, not SSD-controller/NAND byte counters.
use crate::Result;
use std::{
    fs::{self, File},
    io,
    os::{fd::AsRawFd, unix::fs::MetadataExt},
    path::Path,
};

fn field(text: &str, key: &str) -> Result<u64> {
    Ok(text
        .lines()
        .find_map(|line| line.strip_prefix(key))
        .and_then(|line| line.split_whitespace().next())
        .ok_or_else(|| format!("missing /proc field {key}"))?
        .parse()?)
}

#[derive(Clone, Copy)]
pub struct Io {
    pub write_bytes: u64,
    pub syscw: u64,
    pub read_bytes: u64,
}

impl Io {
    pub fn now() -> Result<Self> {
        let text = fs::read_to_string("/proc/self/io")?;
        Ok(Self {
            write_bytes: field(&text, "write_bytes:")?,
            syscw: field(&text, "syscw:")?,
            read_bytes: field(&text, "read_bytes:")?,
        })
    }
    pub fn delta(self) -> Result<Self> {
        let now = Self::now()?;
        Ok(Self {
            write_bytes: now.write_bytes - self.write_bytes,
            syscw: now.syscw - self.syscw,
            read_bytes: now.read_bytes - self.read_bytes,
        })
    }
}

pub fn rss() -> Result<(u64, u64)> {
    let text = fs::read_to_string("/proc/self/status")?;
    Ok((
        field(&text, "VmRSS:")? * 1024,
        field(&text, "VmHWM:")? * 1024,
    ))
}

#[derive(Default)]
pub struct Files {
    pub bytes: u64,
    pub allocated: u64,
    paths: Vec<std::path::PathBuf>,
}

impl Files {
    pub fn scan(dir: &Path) -> Result<Self> {
        let mut files = Self::default();
        files.visit(dir)?;
        Ok(files)
    }
    fn visit(&mut self, dir: &Path) -> Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let md = entry.metadata()?;
            if md.is_dir() {
                self.visit(&entry.path())?;
            }
            if md.is_file() {
                self.bytes += md.len();
                self.allocated += 512 * md.blocks();
                self.paths.push(entry.path());
            }
        }
        Ok(())
    }
    pub fn evict(&self) -> Result<()> {
        for path in &self.paths {
            let file = File::open(path)?;
            // SAFETY: open FD, entire file (len=0); posix_fadvise returns
            // an errno directly. This hint cannot flush an SSD's own cache.
            let rc =
                unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
            if rc != 0 {
                return Err(io::Error::from_raw_os_error(rc).into());
            }
        }
        Ok(())
    }
}
