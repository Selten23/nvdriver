//! Selected original GV100 initialized formats and full-board BAR2 window plan.
//! These are owned software descriptors, not a root-bind or TLB completion proof.
use crate::gpu::RuntimeVariant;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Unsupported,
    BigPage,
    Overflow,
    Window,
    Demand,
    ExistingLimit,
    InstanceAddress,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindMode {
    Virtual,
    Physical,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstanceLocation {
    pub address: u64,
    pub aperture: super::ramin::Aperture,
}
/// Exact039307 register value with explicit admission before native truncation.
/// This encodes an owned instance descriptor address, never a BAR2 virtual VA.
pub fn encode_bind(mode: BindMode, instance: Option<InstanceLocation>) -> Result<u32, Error> {
    if mode == BindMode::Physical {
        return Ok(0x40000000);
    }
    let instance = instance.ok_or(Error::InstanceAddress)?;
    if instance.address & 4095 != 0 || instance.address >> 40 != 0 {
        return Err(Error::InstanceAddress);
    }
    let target = match instance.aperture {
        super::ramin::Aperture::Video => 0,
        super::ramin::Aperture::SystemCoherent => 2,
        super::ramin::Aperture::SystemNoncoherent => 3,
    };
    Ok(0xc0000000 | (target << 28) | ((instance.address >> 12) as u32))
}

/// Encodes `NV_PBUS_BAR2_BLOCK` (`0x1714`) for Tegra194 unified-sysmem `GV11B`.
///
/// `GV11B` has no dedicated VRAM (`GV11B_POLICY.has_vram == false`), so the BAR2
/// instance block lives in coherent system memory (`Aperture::SystemCoherent`)
/// within the 40-bit Tegra194 DMA address space. Rejects zero, misaligned, and
/// `>= 1 << 40` DMA addresses.
pub fn encode_gv11b_sysmem_bind(inst_dma: u64) -> Result<u32, Error> {
    if inst_dma == 0 {
        return Err(Error::InstanceAddress);
    }
    encode_bind(
        BindMode::Virtual,
        Some(InstanceLocation {
            address: inst_dma,
            aperture: super::ramin::Aperture::SystemCoherent,
        }),
    )
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    pub low: u8,
    pub high: u8,
    pub entry_bytes: u8,
    pub page_table: bool,
    pub children: u8,
    pub tag: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    big_shift: u8,
}
impl Format {
    pub const fn version(self) -> u32 {
        2
    }
    pub const fn big_page_size(self) -> u64 {
        1u64 << self.big_shift
    }
    /// Actual040762 initializer: full49-bit root plus both dual-PDE sublevels.
    pub const fn levels(self) -> [Level; 6] {
        [
            Level {
                low: 47,
                high: 48,
                entry_bytes: 8,
                page_table: false,
                children: 1,
                tag: 0,
            },
            Level {
                low: 38,
                high: 46,
                entry_bytes: 8,
                page_table: false,
                children: 1,
                tag: 1,
            },
            Level {
                low: 29,
                high: 37,
                entry_bytes: 8,
                page_table: false,
                children: 1,
                tag: 2,
            },
            Level {
                low: 21,
                high: 28,
                entry_bytes: 16,
                page_table: true,
                children: 2,
                tag: 3,
            },
            Level {
                low: self.big_shift,
                high: 20,
                entry_bytes: 8,
                page_table: true,
                children: 0,
                tag: 6,
            },
            Level {
                low: 12,
                high: 20,
                entry_bytes: 8,
                page_table: true,
                children: 0,
                tag: 5,
            },
        ]
    }
    /// Original144-byte level metadata with relocatable child pointers. This is
    /// diagnostic wire data, never an owned dereferenceable native object.
    pub fn encode_levels(self, base: u64) -> Result<[u8; 144], Error> {
        base.checked_add(143).ok_or(Error::Overflow)?;
        let mut out = [0; 144];
        for (i, level) in self.levels().iter().enumerate() {
            let at = i * 24;
            out[at] = level.low;
            out[at + 1] = level.high;
            out[at + 2] = level.entry_bytes;
            out[at + 3] = u8::from(level.page_table);
            out[at + 4] = level.children;
            out[at + 8..at + 12].copy_from_slice(&level.tag.to_le_bytes());
            if level.children != 0 {
                out[at + 16..at + 24].copy_from_slice(&(base + (i as u64 + 1) * 24).to_le_bytes());
            }
        }
        Ok(out)
    }
}
/// Reproduces the selected format factory's actual version HAL and two level
/// initializations, rather than treating a boot ID as a format object. Native
/// 040785 supports only2;040762 initializes64K and128K;040755 selects newest
/// present family and040786's actual big-page setting (zero falls back to64K).
pub struct Formats {
    present_families: [bool; 3],
    actual_big_page: u64,
    formats: [Format; 2],
}
impl Formats {
    pub fn initialize_selected(
        runtime: RuntimeVariant,
        actual_big_page: u64,
    ) -> Result<Self, Error> {
        if runtime != RuntimeVariant::PfMonolithic {
            return Err(Error::Unsupported);
        }
        let present_families = [1, 2, 3].map(Self::version_supported);
        Ok(Self {
            present_families,
            actual_big_page,
            formats: [Format { big_shift: 16 }, Format { big_shift: 17 }],
        })
    }
    pub const fn version_supported(version: u32) -> bool {
        version == 2
    }
    pub fn get(&self, version: u32, requested_big_page: u64) -> Option<Format> {
        let family = if version == 0 {
            self.present_families.iter().rposition(|present| *present)?
        } else {
            [1, 2, 3]
                .iter()
                .position(|candidate| *candidate == version)
                .filter(|index| self.present_families[*index])?
        };
        if family != 1 {
            return None;
        }
        let big = if requested_big_page != 0 {
            requested_big_page
        } else if self.actual_big_page != 0 {
            self.actual_big_page
        } else {
            65536
        };
        match big {
            65536 => Some(self.formats[0]),
            131072 => Some(self.formats[1]),
            _ => None,
        }
    }
    pub fn default_format(&self) -> Result<Format, Error> {
        self.get(0, 0).ok_or(Error::BigPage)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    start: u64,
    end_exclusive: u64,
}
impl Window {
    pub fn new(start: u64, end_exclusive: u64) -> Result<Self, Error> {
        if start >= end_exclusive
            || start & 4095 != 0
            || end_exclusive & 4095 != 0
            || end_exclusive > 1u64 << 49
        {
            return Err(Error::Window);
        }
        Ok(Self {
            start,
            end_exclusive,
        })
    }
    pub const fn start(self) -> u64 {
        self.start
    }
    pub const fn end_exclusive(self) -> u64 {
        self.end_exclusive
    }
    pub const fn bytes(self) -> u64 {
        self.end_exclusive - self.start
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HiddenDemand {
    nonreplayable: u32,
    total: u32,
}
fn page_up(bytes: u32) -> Result<u32, Error> {
    Ok(bytes.checked_add(4095).ok_or(Error::Overflow)? & !4095)
}
impl HiddenDemand {
    /// Actual039316 contributions: BOTH original fault byte counts, every real
    /// partition contribution, and actual FIFO fault-method buffer total. An
    /// empty partition slice requires actual no-partitions knowledge. No default
    /// zero FIFO/replayable values or single-buffer aperture size is invented.
    pub fn from_actual(
        nonreplayable: u32,
        replayable: u32,
        partitions: &[u32],
        fifo: u32,
    ) -> Result<Self, Error> {
        let mut total = page_up(nonreplayable)?
            .checked_add(page_up(replayable)?)
            .ok_or(Error::Overflow)?;
        for &bytes in partitions {
            total = total.checked_add(bytes).ok_or(Error::Overflow)?;
        }
        total = page_up(total.checked_add(fifo).ok_or(Error::Overflow)?)?;
        if nonreplayable == 0 || total == 0 {
            return Err(Error::Demand);
        }
        Ok(Self {
            nonreplayable,
            total,
        })
    }
    pub const fn bytes(self) -> u32 {
        self.total
    }
    pub const fn nonreplayable_bytes(self) -> u32 {
        self.nonreplayable
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoardPlan {
    format: Format,
    visible: Option<Window>,
    hidden: Window,
    demand: HiddenDemand,
    va_limit: u64,
}
impl BoardPlan {
    /// Ranges are actual owned board BAR2 policy, not inferred from fault size or
    /// PCI ID. New software roots may use them only before any other BAR2 users
    /// exist, or after preserving/rebuilding every existing mapping. The prior
    /// nonzero vaLimit must match original039455's selected actual hidden limit.
    pub fn from_actual(
        format: Format,
        visible: Option<Window>,
        hidden: Window,
        demand: HiddenDemand,
        prior_limit: u64,
    ) -> Result<Self, Error> {
        // Revalidate public Window fields; arithmetic must remain checked even
        // when input did not originate from Window::new.
        Window::new(hidden.start, hidden.end_exclusive)?;
        if hidden.bytes() < u64::from(demand.total) {
            return Err(Error::Demand);
        }
        if let Some(v) = visible {
            Window::new(v.start, v.end_exclusive)?;
            if v.start < hidden.end_exclusive && hidden.start < v.end_exclusive {
                return Err(Error::Window);
            }
        }
        let va_limit = hidden.end_exclusive - 1;
        if prior_limit != 0 && prior_limit != va_limit {
            return Err(Error::ExistingLimit);
        }
        Ok(Self {
            format,
            visible,
            hidden,
            demand,
            va_limit,
        })
    }
    pub const fn format(self) -> Format {
        self.format
    }
    pub const fn visible(self) -> Option<Window> {
        self.visible
    }
    pub const fn hidden(self) -> Window {
        self.hidden
    }
    pub const fn demand(self) -> HiddenDemand {
        self.demand
    }
    pub const fn va_limit(self) -> u64 {
        self.va_limit
    }
}
#[cfg(test)]
#[path = "bar2_tests.rs"]
mod tests;
