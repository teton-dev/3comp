//! filling triangles on the host's GPU through Vulkan. the GPU runs the
//! title's vertex shader, clips and culls, then does what costs, the
//! pixels, texturing, lighting, the combiners, the tests and blending. a
//! draw with a geometry shader has the CPU work out its triangles the way
//! the software path does instead.
//!
//! guest memory stays where images live between command lists. a buffer a
//! list draws into goes up to the GPU the first time the list needs it,
//! unless it is still as the GPU left it, and comes back down only when
//! something else is about to read it, a texture, a fill or the CPU.
//!
//! a display transfer out of such a buffer runs on the GPU as well, then its
//! batch goes to the GPU without waiting for it, along with a copy of the
//! output for the host to read later. recording goes on in a second command
//! buffer meanwhile, so the CPU rarely waits for the GPU.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::Cursor;
use std::sync::{mpsc, Arc, Condvar, Mutex, PoisonError};
use std::thread;

use ash::vk;

use super::{BoundTexture, DepthMap, DrawnTexture, Pass, Screen, Wrap, TEXTURE_UNIT_BASES};
use crate::blend::LogicOp;
use crate::fog;
use crate::pack::Material;
use crate::proctex;
use crate::{Picture, ScreenRef};

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

// process-wide time the emulation thread spent blocked on the GPU, as
// (count, nanoseconds). readbacks include the fence waits inside them
static FENCE_WAITS: (AtomicU32, AtomicU64) = (AtomicU32::new(0), AtomicU64::new(0));
static READBACKS: (AtomicU32, AtomicU64) = (AtomicU32::new(0), AtomicU64::new(0));

#[derive(Clone, Copy)]
enum Caller {
    Sync,
    Fill,
    Rows,
    Read,
    Flush,
    Picture,
    Room,
}

// per caller, count and nanoseconds. read is prepare_read, which is also
// counted under sync when it has to write back
static CALLERS: [(AtomicU32, AtomicU64); 7] = [const { (AtomicU32::new(0), AtomicU64::new(0)) }; 7];

fn note_caller(caller: Caller, start: std::time::Instant) {
    note_wait(&CALLERS[caller as usize], start);
}

/// returns and resets (count, time) per caller: sync, fill, rows, read,
/// flush, picture, room.
pub fn take_caller_stats() -> [(u32, std::time::Duration); 7] {
    std::array::from_fn(|i| (CALLERS[i].0.swap(0, Ordering::Relaxed), std::time::Duration::from_nanos(CALLERS[i].1.swap(0, Ordering::Relaxed))))
}

fn note_wait(bucket: &(AtomicU32, AtomicU64), start: std::time::Instant) {
    bucket.0.fetch_add(1, Ordering::Relaxed);
    bucket.1.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// returns and resets (fence waits, their time, readbacks, their time).
pub fn take_wait_stats() -> (u32, std::time::Duration, u32, std::time::Duration) {
    let take = |bucket: &(AtomicU32, AtomicU64)| (bucket.0.swap(0, Ordering::Relaxed), std::time::Duration::from_nanos(bucket.1.swap(0, Ordering::Relaxed)));
    let (waits, wait_time) = take(&FENCE_WAITS);
    let (reads, read_time) = take(&READBACKS);
    (waits, wait_time, reads, read_time)
}
use crate::format::{morton_offset, ColorFormat};
use crate::lighting::{self, Lighting, Tables};
use crate::registers::*;
use crate::device::SharedDevice;
use crate::shader::glsl::{self, SEMANTICS};
use crate::shader::{Program, ShaderUnit, Vec4, DESCRIPTOR_SIZE, INPUT_REGISTERS, PROGRAM_SIZE};
use crate::GpuMemory;
use hasher::{QuickMap, QuickSet};

mod hasher;
pub mod precompile;

const SHADE_SPIRV: &[u8] = include_bytes!("../../shaders/shade.vert.spv");
const VERTEX_SPIRV: &[u8] = include_bytes!("../../shaders/raster.vert.spv");
const FRAGMENT_SPIRV: &[u8] = include_bytes!("../../shaders/raster.frag.spv");
/// raster.frag built with WRITES_DEPTH, for the draws whose depth the
/// rasterizer can't work out.
const FRAGMENT_DEPTH_SPIRV: &[u8] = include_bytes!("../../shaders/raster_depth.frag.spv");
const TRANSFER_SPIRV: &[u8] = include_bytes!("../../shaders/transfer.comp.spv");
/// the transfer shaders' push constants, see shaders/transfer.comp.
const TRANSFER_CONSTANTS: usize = 12;
/// the pixels across and down of transfer.comp's groups, its local size.
const TRANSFER_GROUP: (u32, u32) = (32, 4);
const DEPTH_SPIRV: &[u8] = include_bytes!("../../shaders/depth.comp.spv");
const UPRIGHT_SPIRV: &[u8] = include_bytes!("../../shaders/upright.comp.spv");
/// upright.comp built with TO_IMAGE, for a presenter sharing the device.
const UPRIGHT_IMAGE_SPIRV: &[u8] = include_bytes!("../../shaders/upright_image.comp.spv");
const TONE_SPIRV: &[u8] = include_bytes!("../../shaders/tone.comp.spv");

const COLOR_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const DEPTH_FORMAT: vk::Format = vk::Format::D24_UNORM_S8_UINT;
/// the depth format on GPUs that can't draw into DEPTH_FORMAT, AMD's and
/// Apple's, its floats standing for the console's 24 bits, see float_depth.
const FLOAT_DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;

/// where a batch keeps its vertices, uniforms and uploads.
const RING_SIZE: u64 = 64 << 20;
/// batches the GPU may be running while the next one is recorded, so the
/// emulation goes on meanwhile.
const IN_FLIGHT: usize = 3;
/// a batch past this much is run before the next draw, so a draw always
/// finds room.
const RING_FLUSH: u64 = RING_SIZE / 2;
/// where vertex arrays that stay the same go once and stay, rather than
/// into each batch's ring again, see Hardware::kept.
const HEAP_SIZE: u64 = 32 << 20;
/// the heap starts over before a draw once this much is in it, each draw
/// finding room for the 4 MiB of arrays raw_inputs hands over at most.
const HEAP_FLUSH: u64 = HEAP_SIZE - (8 << 20);
/// how many arrays are looked out for, past which those seen once go,
/// titles putting what they write each frame somewhere else each time,
/// and past half of which in the heap it starts over.
const MOST_ARRAYS: usize = 1 << 14;

/// a vertex is six vectors, position, color, texture coordinates 0 and 1,
/// coordinate 2 with the mapped depth, the quaternion and the view vector.
const VERTEX_SIZE: usize = 24 * 4;
/// the words of a draw's uniform block, the combiners, the texture units
/// and the flags, then the lighting.
/// the procedural texture's registers, at the end of the uniforms.
const PROCTEX_WORDS: usize = 8;
/// the fog's color, and room.
const FOG_WORDS: usize = 4;
const UNIFORM_WORDS: usize = 12 * 4 + 4 + 3 * 4 + 4 + 328 + PROCTEX_WORDS + FOG_WORDS;
const UNIFORM_SIZE: u64 = (UNIFORM_WORDS * 4) as u64;
/// 24 lighting tables of 256 entries, each a value and a step.
/// the lighting tables, then the procedural texture's, its noise, color
/// map and alpha map as values and steps and its colors and their steps as
/// two pairs each, then the fog's, a value and a step an entry.
const TABLES_SIZE: u64 = (24 * 256 + 3 * proctex::MAP_ENTRIES + 4 * proctex::COLOR_ENTRIES + fog::ENTRIES) as u64 * 8;
/// a set of tables as the batch copied it, the hashes of the lighting
/// tables and the generations of the procedural texture's and the fog's,
/// which titles seldom change.
#[derive(Clone, Copy, PartialEq, Eq)]
struct TablesKey {
    light: [u64; lighting::TABLES],
    procedural: u64,
    fog: u64,
    read: Read,
}

/// the tables a draw reads, the lighting ones a bit each, and whether the
/// procedural texture's and the fog's.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct Read {
    light: u32,
    procedural: bool,
    fog: bool,
}

/// a hash of a lighting table's entries. every step is one to one, so two
/// tables apart in a single entry never share it. eight lanes, so that
/// the multiplies overlap.
fn table_hash(table: &[[f32; 2]; 256]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mix = |hash: u64, word: u64| {
        let mixed = (hash ^ word).wrapping_mul(K);
        mixed ^ (mixed >> 29)
    };
    let mut lanes: [u64; 8] = std::array::from_fn(|lane| (lane as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93));
    for chunk in table.as_chunks::<8>().0 {
        for (lane, &[value, step]) in lanes.iter_mut().zip(chunk) {
            *lane = mix(*lane, u64::from(value.to_bits()) | u64::from(step.to_bits()) << 32);
        }
    }
    lanes.into_iter().fold(0, mix)
}

/// a shader program and its operand descriptors.
const PROGRAM_BYTES: u64 = ((PROGRAM_SIZE + DESCRIPTOR_SIZE) * 4) as u64;
/// the words of what a vertex shader reads besides its program, the float
/// uniforms, the integer ones, the bools and the entry point, the
/// semantics, the depth map, the viewport, and where each input register
/// finds its attribute and what it reads without one.
const SHADING_WORDS: usize = 96 * 4 + 4 * 4 + 4 + 24 + 4 + 4 + 16 * 4 + 16 * 4;
const SHADING_SIZE: u64 = (SHADING_WORDS * 4) as u64;
/// a semantic no output register carries, which takes its default.
pub(super) const MISSING: u32 = u32::MAX;
/// a semantic in an output attribute past the enabled registers, zero.
pub(super) const ZERO: u32 = u32::MAX - 1;

/// where each combiner stage's registers start.
const STAGE_REGISTERS: [usize; 6] = [0x0C0, 0x0C8, 0x0D0, 0x0D8, 0x0F0, 0x0F8];
const REG_UPDATE_BUFFER: usize = 0x0E0;
const REG_BUFFER_COLOR: usize = 0x0FD;
const REG_BLEND_COLOR: usize = 0x103;

/// the PICA's comparisons in its own order.
const COMPARES: [vk::CompareOp; 8] = [
    vk::CompareOp::NEVER,
    vk::CompareOp::ALWAYS,
    vk::CompareOp::EQUAL,
    vk::CompareOp::NOT_EQUAL,
    vk::CompareOp::LESS,
    vk::CompareOp::LESS_OR_EQUAL,
    vk::CompareOp::GREATER,
    vk::CompareOp::GREATER_OR_EQUAL,
];

/// what a draw needs from the rasterizer.
pub(super) struct Draw<'a> {
    pub(super) registers: &'a [u32],
    pub(super) target: u32,
    pub(super) format: ColorFormat,
    pub(super) width: u32,
    pub(super) height: u32,
    /// the pixels the draw may touch, left, bottom, right and top in window
    /// coordinates, y up.
    pub(super) scissor: [i32; 4],
    /// the depth and stencil buffer and its bytes per sample, when the draw
    /// uses one.
    pub(super) depth: Option<(u32, u32)>,
    pub(super) depth_map: DepthMap,
    pub(super) geometry: Geometry<'a>,
    pub(super) textures: &'a [Option<BoundTexture>; 3],
    pub(super) lighting: Option<&'a Lighting>,
    pub(super) tables: &'a Tables,
    /// whether the procedural texture is on, and its tables.
    pub(super) proctex: bool,
    pub(super) proctex_tables: &'a proctex::Tables,
    /// whether the fog is on, and its table.
    pub(super) fog: bool,
    pub(super) fog_table: &'a fog::Table,
}

/// where something is staged in the ring, and its bytes.
type Staged = (u64, u64);

/// compact hardware vertex input layout for translated vertex shaders,
/// bound dynamically via VK_EXT_vertex_input_dynamic_state without multiplying
/// compiled pipelines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct VertexLayout {
    /// bitmask of input registers 0..16 read by the shader unit.
    declared: u16,
    /// number of active vertex buffer bindings (0..=12).
    binding_count: u8,
    /// whether any declared register uses the stride-0 dummy binding (SSBO fallback or default).
    has_dummy: bool,
    /// stride in bytes for each active binding.
    strides: [u32; 12],
    /// per input register 0..16: (binding_idx, format_code, byte_offset).
    /// format_code 0 = dummy binding (R32_SFLOAT at offset 0).
    /// format_code 1..=16 = (ty * 4 + count) mapped through vertex_formats.
    attrs: [(u8, u8, u32); 16],
}

/// queries which PICA200 vertex attribute formats the GPU supports natively
/// for VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT, promoting 3-component integer
/// formats to 4-component when 3-component is unsupported (ring & heap pad +4B).
fn query_vertex_formats(instance: &ash::Instance, physical: vk::PhysicalDevice) -> [vk::Format; 17] {
    let supports = |fmt: vk::Format| -> bool {
        // SAFETY: physical came from instance
        let props = unsafe { instance.get_physical_device_format_properties(physical, fmt) };
        props.buffer_features.contains(vk::FormatFeatureFlags::VERTEX_BUFFER)
    };
    let pick = |primary: vk::Format, fallback: vk::Format| -> vk::Format {
        if supports(primary) {
            primary
        } else if fallback != vk::Format::UNDEFINED && supports(fallback) {
            fallback
        } else {
            vk::Format::UNDEFINED
        }
    };
    [
        vk::Format::R32_SFLOAT, // 0: dummy / fallback binding (4 bytes at ring offset 0)
        // ty 0: BYTE (signed 8-bit)
        pick(vk::Format::R8_SSCALED, vk::Format::UNDEFINED),
        pick(vk::Format::R8G8_SSCALED, vk::Format::UNDEFINED),
        pick(vk::Format::R8G8B8_SSCALED, vk::Format::R8G8B8A8_SSCALED),
        pick(vk::Format::R8G8B8A8_SSCALED, vk::Format::UNDEFINED),
        // ty 1: UBYTE (unsigned 8-bit)
        pick(vk::Format::R8_USCALED, vk::Format::UNDEFINED),
        pick(vk::Format::R8G8_USCALED, vk::Format::UNDEFINED),
        pick(vk::Format::R8G8B8_USCALED, vk::Format::R8G8B8A8_USCALED),
        pick(vk::Format::R8G8B8A8_USCALED, vk::Format::UNDEFINED),
        // ty 2: SHORT (signed 16-bit)
        pick(vk::Format::R16_SSCALED, vk::Format::UNDEFINED),
        pick(vk::Format::R16G16_SSCALED, vk::Format::UNDEFINED),
        pick(vk::Format::R16G16B16_SSCALED, vk::Format::R16G16B16A16_SSCALED),
        pick(vk::Format::R16G16B16A16_SSCALED, vk::Format::UNDEFINED),
        // ty 3: FLOAT (32-bit IEEE float, mandatory in Vulkan 1.0)
        pick(vk::Format::R32_SFLOAT, vk::Format::UNDEFINED),
        pick(vk::Format::R32G32_SFLOAT, vk::Format::UNDEFINED),
        pick(vk::Format::R32G32B32_SFLOAT, vk::Format::UNDEFINED),
        pick(vk::Format::R32G32B32A32_SFLOAT, vk::Format::UNDEFINED),
    ]
}

/// where stage_shading put what the vertex shader reads.
#[derive(Clone, Copy)]
struct ShadingStaged {
    /// the program, its uniforms, the inputs and the indices.
    ranges: [Staged; 4],
    /// how wide the indices are, none for vertices in a row.
    index_type: Option<vk::IndexType>,
    /// whether the inputs are the heap's rather than the ring's.
    kept: bool,
    /// dynamic hardware vertex input layout and per-binding buffer offsets.
    vertex_layout: VertexLayout,
    vertex_offsets: [u64; 12],
}

/// what the command buffer was last set to draw with, which draws in a row
/// mostly share, each draw setting only what it changes, a call into the
/// driver for each costing more than the comparing. a command buffer
/// starts with nothing set.
#[derive(Clone, Copy, Default)]
struct Set {
    pipeline: Option<vk::Pipeline>,
    viewport: Option<[u32; 6]>,
    cull: Option<vk::CullModeFlags>,
    topology: Option<vk::PrimitiveTopology>,
    scissor: Option<[i32; 4]>,
    depth_test: Option<bool>,
    depth_compare: Option<vk::CompareOp>,
    depth_write: Option<bool>,
    /// whether the test is on, its register, the op register and whether
    /// the draw may write.
    stencil: Option<(bool, u32, u32, bool)>,
    blend_constants: Option<[u32; 4]>,
    /// the blend's configuration and the color mask.
    blend: Option<(Option<u32>, u32)>,
    logic_op: Option<Option<LogicOp>>,
    vertex_layout: Option<VertexLayout>,
}

/// the bindings of the draws' descriptor set, three textures, the
/// uniforms, the tables, then the program, its uniforms and the inputs of
/// a draw the GPU shades.
const BINDINGS: usize = 8;

/// a vertex array a draw read, what memory gave to tell whether something
/// wrote over it since, and where the heap has it once it was seen the
/// same twice.
struct Seen {
    watch: u64,
    at: Option<u32>,
}

/// a draw as recorded, once what it reads is staged, so the same draw can
/// go into the twins of its buffers later.
#[derive(Clone, Copy)]
struct Recorded {
    color: usize,
    depth: Option<usize>,
    pipeline: vk::Pipeline,
    viewport: vk::Viewport,
    scissor: vk::Rect2D,
    cull: vk::CullModeFlags,
    depth_test: bool,
    depth_compare: vk::CompareOp,
    depth_write: bool,
    stencil_test: bool,
    /// the stencil test register and the stencil op one.
    stencil: (u32, u32),
    writable: bool,
    blend_constants: [f32; 4],
    blend: Option<u32>,
    color_mask: u32,
    logic_op: Option<LogicOp>,
    views: [vk::ImageView; 3],
    samplers: [vk::Sampler; 3],
    uniforms: u64,
    tables: u64,
    /// what the vertex shader reads, for a draw the GPU shades.
    shaded: Option<ShadingStaged>,
    /// whether this draw uses a translated vertex shader (and dynamic vertex input when enabled).
    translated: bool,
    /// where the vertices and the indices are, for one the CPU placed.
    placed: (u64, u64),
    count: u32,
    topology: vk::PrimitiveTopology,
    /// left out by crate::EXPERIMENT.
    skip: bool,
}

/// the triangles of a draw.
#[derive(Clone, Copy)]
pub(super) enum Geometry<'a> {
    /// shaded, clipped and culled on the CPU, placed vertices and the
    /// triangles, three indices each, that share them.
    Placed { vertices: &'a [Screen], indices: &'a [u32] },
    /// for the GPU to shade.
    Shaded(&'a Shading<'a>),
}

/// vertices the GPU runs the vertex shader over.
pub(super) struct Shading<'a> {
    pub(super) unit: &'a ShaderUnit,
    pub(super) inputs: Inputs<'a>,
    /// how the inputs go together into triangles.
    pub(super) primitives: Primitives<'a>,
    /// where each varying is in the output registers.
    pub(super) semantics: [u32; 24],
    /// left, bottom, width and height.
    pub(super) viewport: (f32, f32, f32, f32),
    /// the face culling register.
    pub(super) cull: u32,
}

/// the inputs of each triangle of a draw, as the GPU puts them together.
#[derive(Clone, Copy)]
pub(super) enum Primitives<'a> {
    /// three inputs a triangle.
    Triangles(&'a [u32]),
    /// a list or a strip of the inputs, in a row or in the order the
    /// guest's own index buffer has them, which goes to the GPU nearly as it
    /// is rather than three indices a triangle.
    Raw { strip: bool, order: RawOrder<'a> },
}

/// which input each vertex of a draw from raw arrays is.
#[derive(Clone, Copy)]
pub(super) enum RawOrder<'a> {
    /// that many, the first input on.
    InARow(usize),
    /// the guest's index buffer, a byte an index or a halfword when short,
    /// less the first index, which the arrays start at.
    Indexed { bytes: &'a [u8], short: bool, first: u32 },
}

impl RawOrder<'_> {
    pub(super) fn len(&self) -> usize {
        match *self {
            RawOrder::InARow(count) => count,
            RawOrder::Indexed { bytes, short, .. } => bytes.len() >> short as u32,
        }
    }
}

impl Primitives<'_> {
    /// the vertices the GPU takes, a list's last triangle whole.
    fn count(&self) -> usize {
        match *self {
            Primitives::Triangles(indices) => indices.len(),
            Primitives::Raw { strip: true, order } => order.len(),
            Primitives::Raw { strip: false, order } => order.len() / 3 * 3,
        }
    }

    pub(super) fn triangles(&self) -> usize {
        match *self {
            Primitives::Raw { strip: true, order } => order.len().saturating_sub(2),
            _ => self.count() / 3,
        }
    }

    fn topology(&self) -> vk::PrimitiveTopology {
        match *self {
            Primitives::Raw { strip: true, .. } => vk::PrimitiveTopology::TRIANGLE_STRIP,
            _ => vk::PrimitiveTopology::TRIANGLE_LIST,
        }
    }
}

/// a draw's input registers, as the vertex shader gets them.
#[derive(Clone, Copy)]
pub(super) enum Inputs<'a> {
    /// each vertex's registers, worked out on the CPU.
    Decoded(&'a [[Vec4; INPUT_REGISTERS]]),
    /// the vertex arrays as guest memory holds them, the shader working
    /// out each vertex's registers itself.
    Raw(&'a RawInputs),
}

/// a draw's vertex arrays for the GPU to decode.
#[derive(Default)]
pub(super) struct RawInputs {
    /// each array's bytes from the first vertex the draw uses to the last,
    /// as an address and a length in one piece of host memory.
    pub(super) arrays: Vec<(u32, u32)>,
    /// for each input register, the attribute an array gives it.
    pub(super) fields: [Option<RawField>; INPUT_REGISTERS],
    /// what each register reads where no attribute gives a component.
    pub(super) defaults: [Vec4; INPUT_REGISTERS],
}

/// where an attribute is in its array, and what it is.
#[derive(Clone, Copy)]
pub(super) struct RawField {
    pub(super) array: usize,
    /// from one vertex to the next, and from a vertex's start, in bytes.
    pub(super) stride: u32,
    pub(super) offset: u32,
    /// signed byte, byte, signed short or float, and how many components.
    pub(super) ty: u32,
    pub(super) count: u32,
}

/// a block of words a draw stages, the uniforms or what else the vertex
/// shader reads, and the last one of its kind the batch holds.
#[derive(Default)]
struct Block {
    /// the words being gathered.
    words: Vec<u32>,
    /// the words staged last, and where, until the batch is handed over.
    last: Vec<u32>,
    at: Option<u64>,
}

impl Block {
    /// where the batch holds the words gathered, when they are the words
    /// the last block of the kind staged.
    fn staged(&self) -> Option<u64> {
        self.at.filter(|_| self.words == self.last)
    }

    /// the words gathered went into the batch at offset.
    fn staged_at(&mut self, offset: u64) {
        std::mem::swap(&mut self.words, &mut self.last);
        self.at = Some(offset);
    }
}

fn vk_error(what: &'static str) -> impl Fn(vk::Result) -> String {
    move |error| format!("could not {what}, {error}")
}

struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    mapped: *mut u8,
    /// the host's view needs invalidating before it reads what the GPU wrote.
    incoherent: bool,
}

#[derive(Clone, Copy)]
struct TransferView {
    image: vk::Image,
    view: vk::ImageView,
    usage: vk::ImageUsageFlags,
}

impl Image {
    fn transfer_view(&self) -> TransferView {
        TransferView { image: self.image, view: self.view, usage: self.usage }
    }
}

struct Image {
    usage: vk::ImageUsageFlags,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    /// a sampled depth and stencil image's views of its depth and of its
    /// stencil alone, which a shader reads them through, see copy_depth.
    aspect_views: Option<[vk::ImageView; 2]>,
    /// where in a pooled block of memory it lies, and how far that reaches,
    /// none when the memory is its own.
    pooled: Option<(u64, u64)>,
}

/// device memory pictures are carved from, rather than one allocation each.
const POOL_BLOCK: u64 = 64 << 20;

struct HeapBlock {
    memory: vk::DeviceMemory,
    kind: u32,
    size: u64,
    /// the free (offset, length) ranges, by offset, none touching.
    free: Vec<(u64, u64)>,
}

/// takes size bytes at align from the first free range with room.
fn carve(free: &mut Vec<(u64, u64)>, size: u64, align: u64) -> Option<u64> {
    let (index, start) = free.iter().enumerate().find_map(|(i, &(at, len))| {
        let start = at.next_multiple_of(align.max(1));
        (start + size <= at + len).then_some((i, start))
    })?;
    let (at, len) = free.remove(index);
    let mut put = index;
    if start > at {
        free.insert(put, (at, start - at));
        put += 1;
    }
    if start + size < at + len {
        free.insert(put, (start + size, at + len - start - size));
    }
    Some(start)
}

/// gives a range back, joining the ranges it touches.
fn uncarve(free: &mut Vec<(u64, u64)>, at: u64, size: u64) {
    let index = free.partition_point(|&(from, _)| from < at);
    free.insert(index, (at, size));
    if index + 1 < free.len() && free[index].0 + free[index].1 == free[index + 1].0 {
        free[index].1 += free[index + 1].1;
        free.remove(index + 1);
    }
    if index > 0 && free[index - 1].0 + free[index - 1].1 == free[index].0 {
        free[index - 1].1 += free[index].1;
        free.remove(index);
    }
}

/// a picture whose texels are being copied to staging memory on another
/// thread, to be uploaded from there once done.
struct Copying {
    staging: Buffer,
    done: Arc<std::sync::atomic::AtomicBool>,
    picture: Arc<crate::pack::Picture>,
    used: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Color(ColorFormat),
    /// bytes per sample, 2 for D16, 3 for D24 and 4 for D24S8.
    Depth(u32),
}

impl Kind {
    fn bytes(self) -> u32 {
        match self {
            Kind::Color(format) => format.bytes_per_pixel() as u32,
            Kind::Depth(bytes) => bytes,
        }
    }
}

/// a color or depth buffer of the guest's, kept on the GPU with its rows
/// bottom first, the other way from memory, see draw.
#[derive(Clone, Copy)]
enum PendingClear {
    Color(vk::ClearColorValue),
    Depth(vk::ClearDepthStencilValue),
}

impl PendingClear {
    fn new(kind: Kind, pixel: &[u8]) -> Self {
        match kind {
            Kind::Color(format) => Self::Color(vk::ClearColorValue { float32: format.decode(pixel).map(|c| c as f32 / 255.0) }),
            Kind::Depth(sample) => {
                let (depth, stencil) = match sample {
                    2 => (((u16::from_le_bytes([pixel[0], pixel[1]]) as u64 * 0xFF_FFFF + 0x7FFF) / 0xFFFF) as u32, 0),
                    3 => (u32::from_le_bytes([pixel[0], pixel[1], pixel[2], 0]), 0),
                    _ => (u32::from_le_bytes([pixel[0], pixel[1], pixel[2], 0]), pixel[3] as u32),
                };
                Self::Depth(vk::ClearDepthStencilValue { depth: float_depth(depth), stencil })
            }
        }
    }

    fn value(self) -> vk::ClearValue {
        match self {
            Self::Color(color) => vk::ClearValue { color },
            Self::Depth(depth_stencil) => vk::ClearValue { depth_stencil },
        }
    }
}

struct Surface {
    /// Pending initialization belongs to these physical images, independently.
    pending_clear: [Option<PendingClear>; 2],
    image: Image,
    addr: u32,
    width: u32,
    height: u32,
    kind: Kind,
    /// tiled the way the PICA draws, or in plain rows, as a display
    /// transfer can leave its output.
    tiled: bool,
    /// the guest's bytes the last time the image matched them.
    shadow: Vec<u8>,
    /// the pixel all of those are, when a fill left them so or memory held
    /// nothing else, standing in for them. a frame's fills would copy
    /// megabytes into shadows, and memory compares faster with a pixel.
    pixel: Option<[u8; 4]>,
    /// what memory gave to watch the buffer's bytes when they last held
    /// what the shadow does. while nothing wrote over them since, a lookup
    /// takes them as unchanged rather than comparing them again.
    watch: Option<u64>,
    /// the image is known to match guest memory in this batch.
    checked: bool,
    /// the rows drawn into since guest memory last got the image, rows of
    /// memory from the buffer's start, whole rows of tiles.
    dirty: Option<(u32, u32)>,
    /// the rows of those whose reads the CPU was told to ask for first.
    guarded: Option<(u32, u32)>,
    /// and those its writes have to wait for, see guard_writes.
    write_guarded: Option<(u32, u32)>,
    /// rows a fill cleared while others it drew had not come down, which
    /// another surface over the same memory may have drawn over since.
    cleared: Option<(u32, u32)>,
    /// bytes a fill wrote after the GPU drew there, from the buffer's start,
    /// memory's from then on and none of the image's, what it drew past
    /// them still has to come down, around them.
    stale: Option<(u32, u32)>,
    capture: Option<Capture>,
    /// when drawing scaled, an image at the console's resolution the
    /// surface goes through on its way to and from guest memory, and a
    /// copy of the scaled image for showing it.
    native: Option<Image>,
    screen: Option<Capture>,
    /// the picture screen would copy out, kept on the GPU instead when the
    /// presenter shares the device.
    upright: Option<Upright>,
    /// counts the changes to the image, for the textures copied from it.
    generation: u64,
    /// the buffer as frame interpolation's picture in between has it, kept
    /// made for the next time once it no longer differs.
    twin: Option<Image>,
    /// the twin holds the buffer in between, which differs from the image.
    twinned: bool,
    /// the buffer at half the scale, kept made once bottom-screen draws went into it, see
    /// halve_for_draw.
    half: Option<Image>,
    /// half holds the buffer in place of the image, which is out of date until unhalve.
    halved: bool,
    /// counts the changes to the twin, as generation does the image's.
    twin_generation: u64,
    /// the twin turned upright, as upright has the image.
    twin_upright: Option<Upright>,
    /// the screen picture a transfer left, when the presenter draws it straight from the surface
    /// instead of an upright copy, see Shot, and the same for the picture in between.
    shot: Option<Shot>,
    twin_shot: Option<Shot>,
    /// captures for the host replaced before anything read them, in a row, and whether
    /// the surface is captured no more after so many: buffers in between that only the GPU
    /// reads, a blur's steps, cost a download each frame for nothing (B05). a write-back
    /// that finds it uncaptured downloads it as for any other and turns capturing on again.
    captures_unread: u8,
    uncaptured: bool,
    /// the batch being recorded when a screen last asked for the surface's picture, or
    /// when it was made, see UNSHOWN_BATCHES.
    asked: u64,
    /// merged into a surface that contains its memory (see Hardware::merge_into_containing):
    /// it holds nothing of its own any more and no lookup finds it. kept rather than
    /// removed, other code holds surfaces by index.
    retired: bool,
}

impl Surface {
    fn size(&self) -> u32 {
        self.width * self.height * self.kind.bytes()
    }

    fn overlaps(&self, addr: u32, len: u32) -> bool {
        addr < self.addr + self.size() && self.addr < addr + len
    }

    /// the bytes a row of the buffer takes.
    fn row_bytes(&self) -> u32 {
        self.width * self.kind.bytes()
    }

    /// whether the shadow holds bytes over a range of the buffer's memory,
    /// one starting at a pixel. the shadow holds all of the buffer or none.
    fn shadows(&self, range: std::ops::Range<usize>, bytes: &[u8]) -> bool {
        match self.pixel {
            Some(pixel) => {
                debug_assert!(range.start.is_multiple_of(self.kind.bytes() as usize));
                range.end <= self.size() as usize
                    && bytes.len() == range.len()
                    && crate::pattern::holds(bytes, &pixel[..self.kind.bytes() as usize])
            }
            None => self.shadow.get(range) == Some(bytes),
        }
    }

    /// has the shadow hold the buffer's bytes as memory does, through the
    /// pixel they all are when they are, as memory under a buffer the GPU
    /// draws often is.
    fn keep(&mut self, bytes: &[u8]) {
        self.watch = None;
        let bpp = self.kind.bytes() as usize;
        let size = self.size() as usize;
        match bytes.get(..bpp).filter(|pixel| bytes.len() == size && crate::pattern::holds(bytes, pixel)) {
            Some(pixel) => self.keep_pixel(pixel),
            None => {
                // copied, so each shadow keeps a size of its own
                self.pixel = None;
                self.shadow.clear();
                self.shadow.extend_from_slice(bytes);
            }
        }
    }

    /// has the shadow hold the pixel all over the buffer.
    fn keep_pixel(&mut self, pixel: &[u8]) {
        self.watch = None;
        let mut kept = [0; 4];
        kept[..pixel.len()].copy_from_slice(pixel);
        self.pixel = Some(kept);
    }

    /// has the shadow hold the pixel over a range of the buffer's memory,
    /// one starting at a pixel, when it holds the buffer at all.
    fn keep_rows(&mut self, range: std::ops::Range<usize>, pixel: &[u8]) {
        // a shadow all of the same pixel holds them already
        if self.pixel.is_none_or(|kept| kept[..pixel.len()] != *pixel) {
            if let Some(shadow) = self.shadow().get_mut(range) {
                crate::pattern::fill(shadow, pixel);
            }
        }
    }

    /// the shadow's bytes, written out where a pixel stood in for them.
    fn shadow(&mut self) -> &mut Vec<u8> {
        // whatever is done with it, memory is to be compared with it again
        self.watch = None;
        if let Some(pixel) = self.pixel.take() {
            self.shadow.resize(self.size() as usize, 0);
            crate::pattern::fill(&mut self.shadow, &pixel[..self.kind.bytes() as usize]);
        }
        &mut self.shadow
    }

    /// whether guest memory over a range is behind the image, where the GPU
    /// drew. titles pack buffers tightly, one's unused rows can be
    /// another's, and only rows really drawn matter.
    fn dirty_overlaps(&self, addr: u32, len: u32) -> bool {
        self.dirty.is_some_and(|(start, end)| {
            let (from, to) = (self.addr + start * self.row_bytes(), self.addr + end * self.row_bytes());
            let overlaps = |from: u32, to: u32| from < to && addr < to && from < addr + len;
            match self.stale {
                // what a fill wrote over since is memory's
                Some((stale_from, stale_to)) => {
                    overlaps(from, to.min(self.addr + stale_from)) || overlaps(from.max(self.addr + stale_to), to)
                }
                None => overlaps(from, to),
            }
        })
    }

    /// a fill wrote over some of the bytes it drew, which are memory's now,
    /// the rest of what it drew stays on the GPU until something needs it.
    /// false when they do not join the bytes stale already, one span holds
    /// them all.
    fn supersede(&mut self, addr: u32, len: u32) -> bool {
        let start = addr.max(self.addr) - self.addr;
        let end = ((addr as u64 + len as u64).min(self.addr as u64 + self.size() as u64) - self.addr as u64) as u32;
        let joined = match self.stale {
            None => Some((start, end)),
            Some((from, to)) if start <= to && from <= end => Some((from.min(start), to.max(end))),
            Some(_) => None,
        };
        if let Some(span) = joined {
            self.stale = Some(span);
            // memory is newer than the image there, a draw looks again
            self.checked = false;
        }
        joined.is_some()
    }

    /// whether a fill has since written over every byte the GPU drew, so that memory holds the
    /// newest of all of them and nothing of the image needs to come down.
    fn drawn_is_superseded(&self) -> bool {
        self.dirty.is_some() && self.stale.is_some() && !self.dirty_overlaps(self.addr, self.size())
    }

    /// drops what the GPU drew, which memory has been written over since: what a write-back of
    /// it would leave (see store), without reading the image from the GPU. the image is behind
    /// memory, which it takes again before it is used.
    fn forget_superseded(&mut self) {
        self.dirty = None;
        self.guarded = None;
        self.write_guarded = None;
        self.cleared = None;
        self.stale = None;
        self.shadow.clear();
        self.pixel = None;
        self.watch = None;
        self.checked = false;
    }

    /// the GPU changed rows of the image, rows of memory from the start.
    fn drew(&mut self, (start, end): (u32, u32)) {
        let rows = ((start / 8 * 8).min(self.height), end.div_ceil(8).saturating_mul(8).min(self.height));
        self.dirty = Some(match self.dirty {
            Some((from, to)) => (from.min(rows.0), to.max(rows.1)),
            None => rows,
        });
        self.replaced();
    }

    /// the GPU changed the whole image.
    fn changed(&mut self) {
        self.drew((0, self.height));
    }

    /// has the CPU's reads of the rows drawn ask for them first, until
    /// guest memory gets them. draw does it for depth buffers alone.
    fn guard<M: GpuMemory>(&mut self, memory: &mut M) {
        let row = self.row_bytes();
        if let Some((addr, len)) = widen(&mut self.guarded, self.dirty, self.addr, row) {
            memory.guard(addr, len);
        }
    }

    /// has the rows drawn reach guest memory before the CPU writes over
    /// them, as on the console, where the GPU put its pixels there at once.
    /// a title can put something else where a buffer it is done with was,
    /// which the drawing written back later would break.
    fn guard_writes<M: GpuMemory>(&mut self, memory: &mut M) {
        let row = self.row_bytes();
        if let Some((addr, len)) = widen(&mut self.write_guarded, self.dirty, self.addr, row) {
            memory.guard_writes(addr, len);
        }
    }

    /// the image holds something new, the copies of it are old.
    fn replaced(&mut self) {
        self.generation += 1;
        for capture in [&mut self.capture, &mut self.screen].into_iter().flatten() {
            capture.current = false;
        }
        if let Some(upright) = &mut self.upright {
            upright.current = false;
        }
    }

    /// what a capture holds, when it still has the image.
    fn captured(&self) -> Option<&Capture> {
        self.capture.as_ref().filter(|capture| self.dirty.is_some() && capture.current)
    }

    /// the buffer is the same in between as it is, all of it was cleared
    /// or memory gave it.
    fn untwin(&mut self) {
        self.twinned = false;
    }

    /// something was drawn into the twin.
    fn twin_changed(&mut self) {
        self.twin_generation += 1;
    }
}

/// a compute pass pushed its descriptors, so the draws after it push all of theirs again.
/// the Adreno 740's driver (0676.53) lets a set pushed for compute disturb the one pushed
/// for graphics, and a draw that pushed only the bindings that changed since the last draw
/// read the rest wrong: Fire Emblem Awakening's ground, drawn right after the copy of the
/// shadows it grabbed, lost its lighting, and its glow, drawn from the same copy made again,
/// went missing (B07).
fn compute_pushed(pushed: &mut [Option<[u64; 3]>; BINDINGS]) {
    *pushed = [None; BINDINGS];
}

/// whether descriptors are pushed (VK_KHR_push_descriptor) rather than written into
/// descriptor sets, and never where the GPU has no such extension (Arm's Mali). Qualcomm's own driver (the Adreno 740's 0676.53) frees memory inside
/// vkCmdPushDescriptorSetKHR and writes to it later, about once a push, whole sets or
/// some bindings alike (Android malloc_debug free_track, Fire Emblem Awakening and Echoes),
/// which corrupted the heap until Echoes crashed (B09). DuckStation and yuzu turn push
/// descriptors off on that driver too. ZAKURO_PUSH_DESCRIPTORS=1 or 0 overrides the choice.
fn pushes_descriptors(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    if !has_push_descriptor(instance, physical) {
        return false;
    }
    if let Ok(value) = std::env::var("ZAKURO_PUSH_DESCRIPTORS") {
        return value != "0";
    }
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
    // SAFETY: the physical device came from this instance, which is Vulkan 1.3
    unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
    driver.driver_id != vk::DriverId::QUALCOMM_PROPRIETARY
}

/// a descriptor set layout's flags: pushed, or for sets from a pool.
fn set_layout_flags(pushes: bool) -> vk::DescriptorSetLayoutCreateFlags {
    if pushes {
        vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR
    } else {
        vk::DescriptorSetLayoutCreateFlags::empty()
    }
}

/// the sets a pool holds, and the descriptors of each kind, enough for that many of the
/// biggest set: a draw's (3 samplers, a uniform buffer, 4 storage buffers) or a dispatch's.
const SETS_PER_POOL: u32 = 1024;

/// the descriptor sets of a batch where descriptors are not pushed: pools, added as the
/// batch needs more, all reset once the GPU is done with it.
#[derive(Default)]
struct SetPools {
    pools: Vec<vk::DescriptorPool>,
    /// the pool sets come from, the ones before it full.
    current: usize,
}

impl SetPools {
    /// a set of the layout, from the current pool or the next, made if there is none.
    fn allocate(&mut self, device: &ash::Device, layout: vk::DescriptorSetLayout) -> Result<vk::DescriptorSet, String> {
        let layouts = [layout];
        loop {
            let fresh = self.current == self.pools.len();
            if fresh {
                let sizes = [
                    (vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 3),
                    (vk::DescriptorType::UNIFORM_BUFFER, 1),
                    (vk::DescriptorType::STORAGE_BUFFER, 4),
                    (vk::DescriptorType::STORAGE_IMAGE, 3),
                    (vk::DescriptorType::SAMPLED_IMAGE, 2),
                ]
                .map(|(kind, count)| vk::DescriptorPoolSize::default().ty(kind).descriptor_count(count * SETS_PER_POOL));
                let info = vk::DescriptorPoolCreateInfo::default().max_sets(SETS_PER_POOL).pool_sizes(&sizes);
                // SAFETY: a valid create info
                let pool = unsafe { device.create_descriptor_pool(&info, None) }.map_err(vk_error("create a descriptor pool"))?;
                self.pools.push(pool);
            }
            let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.pools[self.current]).set_layouts(&layouts);
            // SAFETY: the pool is ours and only this thread allocates from it
            match unsafe { device.allocate_descriptor_sets(&info) } {
                Ok(sets) => return Ok(sets[0]),
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) if !fresh => self.current += 1,
                Err(error) => return Err(vk_error("allocate a descriptor set")(error)),
            }
        }
    }

    /// frees every set, once the GPU is done with the batch that used them.
    fn reset(&mut self, device: &ash::Device) -> Result<(), String> {
        for &pool in &self.pools[..(self.current + 1).min(self.pools.len())] {
            // SAFETY: the batch that used the sets is done
            unsafe { device.reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty()) }.map_err(vk_error("reset a descriptor pool"))?;
        }
        self.current = 0;
        Ok(())
    }

    fn destroy(&self, device: &ash::Device) {
        for &pool in &self.pools {
            // SAFETY: the GPU is done with every batch
            unsafe { device.destroy_descriptor_pool(pool, None) };
        }
    }
}

/// what a surface's picture, or its picture in between, is up to: the generation of the image
/// the presenter would draw it from, see Shot.
fn shot_generation(surface: &Surface, twin: bool) -> u64 {
    if twin && surface.twinned { surface.twin_generation } else { surface.generation }
}

/// the format, the uses and the aspects of the image a surface of a kind
/// draws into, depth buffers in the depth format given.
fn surface_image(kind: Kind, depth_format: vk::Format) -> (vk::Format, vk::ImageUsageFlags, vk::ImageAspectFlags) {
    let (format, usage, aspect) = match kind {
        Kind::Color(_) => (
            COLOR_FORMAT,
            // sampled too: a presenter sharing the device draws a screen straight from it, see upright_screen
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::COLOR,
        ),
        Kind::Depth(_) => (
            depth_format,
            // sampled too: copy_depth reads a texture's depth and stencil straight from it
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        ),
    };
    (format, usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST, aspect)
}

/// how big a game's pipelines get before they are thrown away and compiled
/// again, a session of Ocarina of Time 3D makes 1.3 MB of them.
const MOST_PIPELINE_BYTES: u64 = 64 << 20;

/// where the pipelines compiled for a game are kept, the system's place for
/// caches. each game keeps its own, all of them in one file only grew, the
/// pipelines of every game played and of every version of Zakuro, to
/// hundreds of megabytes read into memory at every start. the tests keep
/// none, theirs are no use to anyone playing.
pub(crate) fn pipeline_cache(title: u64) -> Option<std::path::PathBuf> {
    if cfg!(test) {
        return None;
    }
    let var = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty()).map(std::path::PathBuf::from);
    let dir = if cfg!(windows) {
        var("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        var("HOME").map(|home| home.join("Library/Caches"))
    } else {
        var("XDG_CACHE_HOME").or_else(|| var("HOME").map(|home| home.join(".cache")))
    }?;
    let dir = dir.join("zakuro");
    // the one file every game shared before
    let old = dir.join("pipelines.bin");
    if old.exists() {
        match std::fs::remove_file(&old) {
            Ok(()) => log::info!("removed {}, each game keeps its own pipelines now", old.display()),
            Err(error) => log::warn!("could not remove {}, {error}", old.display()),
        }
    }
    Some(dir.join("pipelines").join(format!("{title:016X}.bin")))
}

/// the pipelines kept for a game, none when there are none or they grew past
/// MOST_PIPELINE_BYTES, which then go.
fn read_pipeline_cache(path: &std::path::Path) -> Option<Vec<u8>> {
    let size = std::fs::metadata(path).ok()?.len();
    if size > MOST_PIPELINE_BYTES {
        log::info!("the {} MB of pipelines in {} are compiled again", size >> 20, path.display());
        let _ = std::fs::remove_file(path);
        return None;
    }
    std::fs::read(path).ok()
}

/// keeps the pipelines compiled so far for the next run, by way of a file
/// of its own, so a run killed halfway leaves the last one whole.
fn save_pipeline_cache(device: &ash::Device, cache: vk::PipelineCache, path: &std::path::Path) {
    // SAFETY: the cache is the device's, and taking its data needs no one
    // else to keep off it
    let data = match unsafe { device.get_pipeline_cache_data(cache) } {
        Ok(data) => data,
        Err(error) => {
            log::warn!("could not read the pipeline cache, {error}");
            return;
        }
    };
    let partial = path.with_extension(format!("{}.partial", std::process::id()));
    let size = data.len();
    let written = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(&partial, data))
        .and_then(|()| std::fs::rename(&partial, path));
    match written {
        Ok(()) => log::debug!(target: "zakuro_gpu::pipelines", "kept {} KB of pipelines in {}", size / 1024, path.display()),
        Err(error) => {
            log::warn!("could not save the pipeline cache to {}, {error}", path.display());
            let _ = std::fs::remove_file(&partial);
        }
    }
}

/// takes the lock on a game's kept pipelines that the process writing them
/// holds, a game or a shader precompile (precompile.rs), in a file beside
/// them. each writes its whole cache over the file, so the one of two at
/// once that wrote last would drop what the other compiled. Ok(None) where
/// the file system can't lock, which goes on writing as before, Err when
/// another process holds it. the lock goes when the file closes, or with
/// the process.
fn lock_kept(path: &std::path::Path) -> Result<Option<std::fs::File>, ()> {
    let file = path.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| {
        std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(path.with_extension("lock"))
    });
    let file = match file {
        Ok(file) => file,
        Err(error) => {
            log::warn!("could not open the lock of {}, {error}", path.display());
            return Ok(None);
        }
    };
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(std::fs::TryLockError::WouldBlock) => Err(()),
        Err(std::fs::TryLockError::Error(error)) => {
            log::warn!("could not lock {}, {error}", path.display());
            Ok(None)
        }
    }
}

/// how long the compiler thread waits between keeping what it compiled, a
/// run that does not end well losing no more than that.
const SAVE_EVERY: std::time::Duration = std::time::Duration::from_secs(60);

/// whether the pipelines of earlier runs are made again at the start.
fn warms_pipelines() -> bool {
    crate::backend::renderer_options().map_or(true, |options| options.warm_pipelines)
}

/// whether the vertex programs of earlier runs are compiled again at the start.
fn warms_programs() -> bool {
    crate::backend::renderer_options().map_or(true, |options| options.warm_vertex_programs)
}

/// the most pipeline keys kept for a game, and the biggest file read for them.
const MOST_KEYS: usize = 4096;
const MOST_KEY_BYTES: u64 = 16 << 20;
const KEYS_MAGIC: &[u8; 4] = b"ZKPK";
const KEYS_VERSION: u32 = 1;
/// bytes of one key in the file.
const KEY_BYTES: usize = 1 + 1 + 4 + 4 + FRAGMENT_CONSTANTS * 4;

const LOGIC_OPS: [LogicOp; 16] = [
    LogicOp::Clear,
    LogicOp::And,
    LogicOp::AndReverse,
    LogicOp::Copy,
    LogicOp::Set,
    LogicOp::CopyInverted,
    LogicOp::Noop,
    LogicOp::Invert,
    LogicOp::Nand,
    LogicOp::Or,
    LogicOp::Nor,
    LogicOp::Xor,
    LogicOp::Equivalent,
    LogicOp::AndInverted,
    LogicOp::OrReverse,
    LogicOp::OrInverted,
];

/// what a keys file made for another shape of key or blend state is told by.
fn keys_header(dynamic: Dynamic) -> u32 {
    FRAGMENT_CONSTANTS as u32 | (dynamic.blend as u32) << 8 | (dynamic.logic_op as u32) << 9
}

/// the file of keys that goes with a pipeline cache's.
fn keys_path(cache: &std::path::Path) -> std::path::PathBuf {
    cache.with_extension("keys")
}

/// the keys as a file holds them. translated vertex stages hold a module of
/// this run and can't be rebuilt, those keys are left out.
fn encode_keys(keys: &[PipelineKey], dynamic: Dynamic) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(12 + keys.len() * KEY_BYTES);
    bytes.extend_from_slice(KEYS_MAGIC);
    bytes.extend_from_slice(&KEYS_VERSION.to_le_bytes());
    bytes.extend_from_slice(&keys_header(dynamic).to_le_bytes());
    for key in keys.iter().take(MOST_KEYS) {
        let vertex = match key.vertex {
            VertexStage::Placed => 0,
            VertexStage::Interpreted => 1,
            VertexStage::Translated(_) => continue,
        };
        bytes.push(key.blend.is_some() as u8 | (key.depth as u8) << 1 | vertex << 2);
        bytes.push(key.logic_op.map_or(0, |op| LOGIC_OPS.iter().position(|&o| o == op).map_or(0, |i| i as u8 + 1)));
        bytes.extend_from_slice(&key.mask.to_le_bytes());
        bytes.extend_from_slice(&key.blend.unwrap_or(0).to_le_bytes());
        for constant in key.fragment {
            bytes.extend_from_slice(&constant.to_le_bytes());
        }
    }
    bytes
}

/// the keys a file holds, none when it is not one made for this shape of
/// key and blend state, or is cut short or corrupt.
fn decode_keys(bytes: &[u8], dynamic: Dynamic) -> Vec<PipelineKey> {
    let word = |at: usize| bytes.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    if bytes.get(..4) != Some(KEYS_MAGIC) || word(4) != Some(KEYS_VERSION) || word(8) != Some(keys_header(dynamic)) {
        return Vec::new();
    }
    let body = &bytes[12..];
    if body.len() % KEY_BYTES != 0 {
        return Vec::new();
    }
    let mut keys = Vec::new();
    for record in body.chunks_exact(KEY_BYTES).take(MOST_KEYS) {
        let word = |at: usize| u32::from_le_bytes([record[at], record[at + 1], record[at + 2], record[at + 3]]);
        let (flags, logic) = (record[0], record[1]);
        let vertex = match flags >> 2 {
            0 => VertexStage::Placed,
            1 => VertexStage::Interpreted,
            _ => return Vec::new(),
        };
        let logic_op = match logic {
            0 => None,
            1..=16 => Some(LOGIC_OPS[logic as usize - 1]),
            _ => return Vec::new(),
        };
        let mut fragment = [0; FRAGMENT_CONSTANTS];
        for (i, constant) in fragment.iter_mut().enumerate() {
            *constant = word(10 + i * 4);
        }
        keys.push(PipelineKey { blend: (flags & 1 != 0).then(|| word(6)), logic_op, mask: word(2), depth: flags & 2 != 0, vertex, fragment });
    }
    keys
}

/// the keys kept for a game, none when there are none or the file is no use.
fn read_keys(path: &std::path::Path, dynamic: Dynamic) -> Vec<PipelineKey> {
    match std::fs::metadata(path) {
        Ok(meta) if meta.len() <= MOST_KEY_BYTES => std::fs::read(path).map(|bytes| decode_keys(&bytes, dynamic)).unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// keeps the keys for the next run, by way of a file of its own.
fn save_keys(path: &std::path::Path, keys: &[PipelineKey], dynamic: Dynamic) {
    let partial = path.with_extension(format!("{}.partial", std::process::id()));
    let written = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(&partial, encode_keys(keys, dynamic)))
        .and_then(|()| std::fs::rename(&partial, path));
    if let Err(error) = written {
        log::warn!("could not save the pipeline keys to {}, {error}", path.display());
        let _ = std::fs::remove_file(&partial);
    }
}

/// how much a surface holds the latest of some of its rows of memory, of
/// those over the same rows, what the GPU drew there and guest memory lacks
/// first, then the taller, which titles draw a shorter buffer into the start
/// of. drawn in other rows, it may have older ones there.
fn newest(surface: &Surface, (start, end): (u32, u32)) -> (bool, u32) {
    (surface.dirty.is_some_and(|(from, to)| from < end && start < to), surface.height)
}

/// the rows of memory of a tiled surface a fill covers, when it covers some
/// of its rows of tiles whole but not all of them.
/// the surface a display transfer reads, its address and size, and the row the input starts
/// at, see Hardware::transfer_input.
type TransferInput = (u32, (u32, u32), u32);

/// a buffer the GPU keeps whole, see Hardware::set_held: its address, its length in bytes
/// and its width in pixels, RGBA8 and tiled.
type Held = (u32, u32, u32);

/// a tile of RGBA8, 8x8 pixels, in bytes: what a held buffer's transfers, copies and fills
/// move whole.
const HELD_TILE: u32 = 64 * 4;

/// experiment bit: held buffers go the usual way, through memory, for A/B.
const HELD_OFF: u32 = 1 << 24;

/// a run of whole tiles in a row of tiles of one buffer and of another: (tile across, row of
/// tiles) in each, and how many tiles.
type TileMove = ((u32, u32), (u32, u32), u32);

/// tiles [from, from + count) of a tiled buffer `from_across` tiles wide moved to tiles
/// [to, to + count) of one `to_across` wide, the same bytes read at another width: the
/// rectangles of whole tiles they are, (tile across, row of tiles) in either and how many
/// tiles, none reaching past a row of tiles of either.
fn tile_moves(from: u32, from_across: u32, to: u32, to_across: u32, count: u32) -> Vec<TileMove> {
    let mut moves = Vec::new();
    let mut done = 0;
    while done < count {
        let (a, b) = (from + done, to + done);
        let tiles = (from_across - a % from_across).min(to_across - b % to_across).min(count - done);
        moves.push(((a % from_across, a / from_across), (b % to_across, b / to_across), tiles));
        done += tiles;
    }
    moves
}

/// tiles of one surface that another, cut at a different width over the same memory, takes
/// on the GPU: the first of them in each, how many, the rows of the taker they fill, and the
/// rows of the giver left drawn, see Hardware::retile_plan.
struct Retile {
    from: u32,
    start: u32,
    tiles: u32,
    rows: (u32, u32),
    rest: Option<(u32, u32)>,
}

/// the rows of tiles, as rows of pixels, tiles [first, first + count) of a buffer `across`
/// tiles wide reach.
fn tile_rows(first: u32, count: u32, across: u32) -> (u32, u32) {
    (first / across * 8, (first + count).div_ceil(across) * 8)
}

fn rows_filled(surface: &Surface, addr: u32, len: u32) -> Option<(u32, u32)> {
    let row = surface.row_bytes() as u64;
    let start = (addr as u64).max(surface.addr as u64) - surface.addr as u64;
    let end = (addr as u64 + len as u64).min(surface.addr as u64 + surface.size() as u64);
    let end = end.checked_sub(surface.addr as u64)?;
    let whole = |offset: u64| offset.is_multiple_of(row * 8);
    let partial = start > 0 || end < surface.size() as u64;
    (surface.tiled && end > start && partial && whole(start) && whole(end)).then(|| ((start / row) as u32, (end / row) as u32))
}

/// which of a draw's buffers it replaces every sample of over all the rows
/// it may touch, whatever they held, the way a fill does.
#[derive(Clone, Copy, Default)]
struct Replaces {
    color: bool,
    depth: bool,
}

/// the experiment bits (see crate::EXPERIMENT) that leave pixels of a draw unwritten: skipping
/// alpha-tested (1), depth-dropping (2), blended (4) or depth-tested (8) draws, no depth write
/// for alpha-tested ones (64), and the one-pixel and left-half scissors (4096, 8192).
const EXPERIMENTS_SKIPPING_WRITES: u32 = 0b1111 | 64 | 4096 | 8192;

/// works out what a draw replaces: one placed on the CPU as a single
/// rectangle over every row, as wide as its scissor, that may_replace them.
fn replaces(draw: &Draw) -> Replaces {
    let Geometry::Placed { vertices, indices } = draw.geometry else { return Replaces::default() };
    let [_, _, right, top] = draw.scissor;
    match may_replace(draw) {
        may if (may.color || may.depth) && covers(vertices, indices, (right as f32, top as f32)) => may,
        _ => Replaces::default(),
    }
}

/// what a draw replaces if its triangles cover its scissor, from its state
/// alone: a scissor over every row with nothing that keeps a pixel of what
/// was there or lets a fragment fail. the scissor has to leave out no more
/// than a sixteenth of the columns, the padding of a screen's width rounded
/// up for the buffer (240 of 256, 480 of 512), which is never drawn: the
/// bytes there keep what memory held rather than what a buffer of another
/// shape drew over them.
fn may_replace(draw: &Draw) -> Replaces {
    let r = draw.registers;
    let none = Replaces::default();
    let [left, bottom, right, top] = draw.scissor;
    let (width, height) = (draw.width as i32, draw.height as i32);
    if left != 0 || bottom != 0 || top != height || right <= 0 || width - right > width / 16 {
        return none;
    }
    // the output merger in its usual mode, no fragment dropped for its
    // alpha, and the experiments that skip draws, drop depth or narrow the scissor off (the
    // shading ones still write every pixel)
    let usual = r[REG_COLOR_OPERATION] & 3 == 0 && r[REG_ALPHA_TEST] & 1 == 0;
    if !usual || crate::EXPERIMENT.load(Ordering::Relaxed) & EXPERIMENTS_SKIPPING_WRITES != 0 {
        return none;
    }
    let mask = r[REG_DEPTH_COLOR_MASK];
    // the depth test passes always or is off, the stencil test is off
    let depth_passes = draw.depth.is_none() || mask & 1 == 0 || (mask >> 4) & 7 == 1;
    let stencil_passes = draw.depth.is_none_or(|(_, bytes)| bytes != 4) || r[REG_STENCIL_TEST] & 1 == 0;
    // every channel written, from the fragment alone: blending ONE, ZERO
    // and adding, or the logic op copying
    let blend = r[REG_BLEND_FUNC];
    let copies = match r[REG_COLOR_OPERATION] & 0x100 != 0 {
        true => blend & 0x0707 == 0 && (blend >> 16) & 0xF == 1 && (blend >> 20) & 0xF == 0 && (blend >> 24) & 0xF == 1 && blend >> 28 == 0,
        false => LogicOp::read(r).is_none(),
    };
    let color = r[REG_COLOR_BUFFER_WRITE] != 0 && (mask >> 8) & 0xF == 0xF && copies && depth_passes && stencil_passes;
    // the test on and passing always, depth written, a buffer with no
    // stencil the draw would have to replace as well
    let writes_depth = r[REG_DEPTH_STENCIL_WRITE] != 0 && mask & (1 << 12) != 0;
    let depth = draw.depth.is_some_and(|(_, bytes)| bytes != 4) && mask & 1 != 0 && (mask >> 4) & 7 == 1 && writes_depth;
    Replaces { color, depth }
}

/// whether two triangles are the halves of one rectangle, split along a
/// diagonal, that holds the window from its corner to (right, top).
fn covers(vertices: &[Screen], indices: &[u32], (right, top): (f32, f32)) -> bool {
    let Some(points) = (indices.len() == 6)
        .then(|| indices.iter().map(|&i| vertices.get(i as usize).map(|v| (v.x, v.y))).collect::<Option<Vec<_>>>())
        .flatten()
    else {
        return false;
    };
    let (x0, x1) = points.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p.0), hi.max(p.0)));
    let (y0, y1) = points.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p.1), hi.max(p.1)));
    if x0 > 0.0 || y0 > 0.0 || x1 < right || y1 < top {
        return false;
    }
    // each point a corner, as a bit each for right and top
    let corner = |(x, y): (f32, f32)| {
        ((x == x0 || x == x1) && (y == y0 || y == y1)).then_some((x == x1) as u8 | ((y == y1) as u8) << 1)
    };
    let Some(corners) = points.into_iter().map(corner).collect::<Option<Vec<u8>>>() else { return false };
    let set = |t: &[u8]| t.iter().fold(0u8, |set, &c| set | 1 << c);
    let (a, b) = (set(&corners[..3]), set(&corners[3..]));
    // three corners each, two of them shared and across from each other
    let shared = a & b;
    a.count_ones() == 3 && b.count_ones() == 3 && a != b && (shared == 0b1001 || shared == 0b0110)
}

/// the rows of a span left once other rows are taken out of it, which can
/// only shorten it at either end, rows in its middle leave all of it.
fn without((start, end): (u32, u32), (from, to): (u32, u32)) -> Option<(u32, u32)> {
    if from <= start && end <= to {
        None
    } else if from <= start && start < to {
        Some((to, end))
    } else if from < end && end <= to {
        Some((start, from))
    } else {
        Some((start, end))
    }
}

/// where a pixel's bytes are in a buffer of guest memory, from its start.
fn pixel_offset(tiled: bool, x: u32, y: u32, width: u32, bpp: u32) -> usize {
    if tiled {
        morton_offset(x, y, width, bpp) as usize
    } else {
        ((y * width + x) * bpp) as usize
    }
}

/// a screen's newest picture turned upright into an image that a presenter
/// sharing the device draws straight from, and the batch that drew it. one
/// is enough, every batch starts with a barrier that waits for the presents
/// submitted before it, so no picture is drawn over while one shows it.
struct Upright {
    image: Image,
    batch: u64,
    /// nothing changed the surface since.
    current: bool,
}

/// a screen's newest picture, left in its surface for a presenter sharing the device to draw
/// straight from, turned upright as it draws: the batch whose transfer left it and the surface's
/// generation then (its twin's, when twin), so a later change to the surface shows it gone.
/// it saves the upright copy, a full pass per picture at the drawing scale.
#[derive(Clone, Copy)]
struct Shot {
    batch: u64,
    generation: u64,
    twin: bool,
}

/// a copy of a surface on its way to the host, recorded along with what
/// changed the surface so reading it back needs no batch of its own.
struct Capture {
    buffer: Buffer,
    /// the batch that fills it.
    batch: u64,
    /// nothing changed the surface since.
    current: bool,
    /// a screen shows the surface, so each picture is read out of the
    /// buffer as its batch finishes, before a later one fills it again.
    watched: bool,
    /// the last pictures read out, and the batches that drew them.
    pictures: VecDeque<(u64, Arc<Vec<u8>>)>,
    /// a write-back took what it holds, see Surface::captures_unread.
    read: bool,
}

/// kinds of work the GPU does, to tell where its time goes.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Work {
    Other,
    Draw,
    Upload,
    Clear,
    Transfer,
    Capture,
    Copy,
    Download,
    Barrier,
    /// draws into twins, see draw_twins
    TwinDraw,
    /// a scaled screen turned upright for the presenter, see upright_image
    Upright,
    /// a twin made from its surface, see make_twin
    TwinCopy,
    /// a rectangle copied between surfaces, see copy_rect
    Rect,
    /// a title's glow, see tone
    Tone,
    /// a whole buffer filled, see filled
    Fill,
}

const WORK_NAMES: [&str; 15] = [
    "other", "draw", "upload", "clear", "transfer", "capture", "copy", "download", "barrier", "twin_draw", "upright", "twin_copy", "rect",
    "tone", "fill",
];

/// what the pipeline statistics count, in the order the results come.
const STATISTICS: vk::QueryPipelineStatisticFlags = vk::QueryPipelineStatisticFlags::from_raw(
    vk::QueryPipelineStatisticFlags::VERTEX_SHADER_INVOCATIONS.as_raw()
        | vk::QueryPipelineStatisticFlags::CLIPPING_PRIMITIVES.as_raw()
        | vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS.as_raw()
        | vk::QueryPipelineStatisticFlags::COMPUTE_SHADER_INVOCATIONS.as_raw(),
);
/// timestamps a batch can take.
const TIMESTAMPS: u32 = 4096;
/// renderings into twins since the timing line last said, and the draws in them, see draw_twins.
static TWIN_RENDERINGS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// transfers since the timing line last said, and their pixels at the drawing scale: display transfers and
/// their twins', texture copies and their twins', and the texture copies in RGBA8 among them.
/// fills cleared on their own and fills cleared as a rendering began (load_op CLEAR), and their
/// pixels at the drawing scale, since the timing line last said.
static CLEARS: [[std::sync::atomic::AtomicU64; 2]; 2] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 2];

/// draws the GPU shaded since the timing line last said, by the pipeline they went through: their translated
/// program's, the interpreter's (a program not translated, yet or at all), the interpreter's in place of a
/// translated one's not made yet or turned down, the generic one's.
static SHADE_PATHS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn count_clear(kind: usize, surface: &Surface, scale: u32) {
    CLEARS[kind][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    CLEARS[kind][1].fetch_add(u64::from(surface.width * surface.height * scale * scale), std::sync::atomic::Ordering::Relaxed);
}

/// images made and pooled memory blocks allocated since the timing line last said.
static MADE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
static COPY_KINDS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
static TRANSFERS: [[std::sync::atomic::AtomicU64; 2]; 5] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 5];

/// counts a transfer for the timing line, see TRANSFERS.
fn count_transfer(kind: usize, (width, height): (u32, u32)) {
    TRANSFERS[kind][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    TRANSFERS[kind][1].fetch_add(u64::from(width) * u64::from(height), std::sync::atomic::Ordering::Relaxed);
}
/// batches the times are added up over before they are logged.
const TIMED_BATCHES: u32 = 600;

/// the GPU's time per kind of work, from timestamps written whenever the
/// work changes kind, ZAKURO_GPU_TIMES=1 turns it on.
struct Timing {
    /// nanoseconds a tick of the GPU's clock lasts.
    period: f64,
    /// each command buffer's timestamps, and the work between them.
    pools: HashMap<vk::CommandBuffer, (vk::QueryPool, Vec<Work>)>,
    current: Work,
    /// work that began while a rendering was open, stamped once it ends: a timestamp inside
    /// a render pass lands wherever a tiler runs the pass, giving its draws to the work after
    deferred: Option<Work>,
    /// the render pass target each mark's segment drew into, by command buffer, and the
    /// one being recorded: (address, width, height, depth attached).
    targets: HashMap<vk::CommandBuffer, Vec<Option<PassTarget>>>,
    current_target: Option<PassTarget>,
    /// milliseconds, render passes and draws per target, see add_times.
    per_target: HashMap<PassTarget, (f64, u32, u32)>,
    /// vertices (or indices) drawn per target, as the host asked for them.
    vertices: HashMap<PassTarget, u64>,
    /// what work came between a target's render passes, the reason each one began again.
    since_pass: Option<Work>,
    breaks: HashMap<(PassTarget, Work), u32>,
    /// per class of draw (alpha test, blend, texture units + procedural, lighting): draws,
    /// triangles and the area of its triangles in pixels at the render scale, an upper
    /// bound of the fragments rasterized, for draws the CPU placed.
    areas: HashMap<(bool, bool, u32, bool), (u32, u64, f64)>,
    /// per class (alpha test, lighting on, the alpha test can come first, the combiners
    /// read lighting, texture units): draws, and the first one's sources, operands and
    /// combiners, to see which shortcuts of raster.frag apply (B05).
    shortcuts: HashMap<(bool, bool, bool, bool, u32), (u32, [u32; 18])>,
    /// lit draws by what their lighting does, see Lighting::summary.
    lightings: HashMap<String, u32>,
    /// milliseconds per kind of work.
    totals: [f64; WORK_NAMES.len()],
    batches: u32,
    barriers: u64,
    renderings: u64,
    draws: u64,
    /// each command buffer's pipeline statistics, when the device keeps
    /// them, and the vertices, primitives past clipping, fragments and
    /// compute invocations they added up to.
    statistics: Option<HashMap<vk::CommandBuffer, vk::QueryPool>>,
    counts: [u64; 4],
    /// milliseconds the host waited for the GPU and how many times, for a
    /// batch to record the next in, then for what it needed done.
    waited: [(f64, u32); 2],
}

/// whether a pipeline's fragment constants let raster.frag test alpha before lighting and
/// the combiners, and whether its combiners read fragment lighting at all: the conditions
/// the shader works out from the same constants (B05). only the inputs an operation reads
/// count.
pub(crate) fn fragment_shortcuts(fragment: &[u32]) -> (bool, bool) {
    let lit = |source: u32| source == 1 || source == 2;
    let chained = |source: u32| source > 6 && source != 0xE;
    let reads = |op: u32, input: u32| match input {
        0 => true,
        1 => op & 0xF != 0,
        _ => op & 0xF == 4 || op & 0xF >= 8,
    };
    let early = fragment[27] & 1 != 0
        && (0..6).all(|stage| {
            (0..3).all(|i| {
                let source = (fragment[stage] >> (16 + 4 * i)) & 0xF;
                !reads(fragment[12 + stage] >> 16, i)
                    || (!lit(source) && (!chained(source) || (fragment[6 + stage] >> (12 + 4 * i)) & 7 < 2))
            }) && fragment[12 + stage] & 0xF != 7
        });
    let lighting = (0..6).any(|stage| {
        (0..3).any(|i| {
            (reads(fragment[12 + stage], i) && lit((fragment[stage] >> (4 * i)) & 0xF))
                || (reads(fragment[12 + stage] >> 16, i) && lit((fragment[stage] >> (16 + 4 * i)) & 0xF))
        })
    });
    (early, lighting)
}

/// a render pass's color target for GPU timing: address, width, height, depth attached.
type PassTarget = (u32, u32, u32, bool);

/// what the host waited for the GPU for.
#[derive(Clone, Copy)]
enum Wait {
    /// a batch to record in, all of them in flight.
    Room,
    /// work done, to read what it wrote or reuse what it read.
    Done,
}

/// a batch's command buffer, the fence the GPU signals once done with it and
/// the ring it stages in.
struct Frame {
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    ring: Buffer,
    sets: SetPools,
    /// the batch it holds while the GPU may still be running it.
    pending: Option<u64>,
}

/// captures of a surface replaced unread, in a row, before it is captured no more.
const UNREAD_CAPTURES: u8 = 4;

/// how many batches a display transfer's output goes without a screen asking for its
/// picture before the transfers into it stop turning it upright for the presenter, a pass
/// over the whole scaled picture each. a title keeps transferring the top screen's
/// picture for the right eye with 3D off, Fire Emblem Awakening every frame, which nothing
/// shows. the first screen to ask again gets none for that picture, as for one the GPU
/// did not draw, and the next transfer makes it one.
const UNSHOWN_BATCHES: u64 = 120;

/// a display transfer's registers, taken apart.
pub(crate) struct Transfer {
    pub(crate) input: u32,
    pub(crate) output: u32,
    pub(crate) input_width: u32,
    /// the input's rows, of which the copy reads scale.1 for each it writes.
    /// Only OpenGL ES's transfers read it.
    #[cfg_attr(not(feature = "gles"), allow(dead_code))]
    pub(crate) input_height: u32,
    pub(crate) output_width: u32,
    pub(crate) output_height: u32,
    /// the pixels written, width and height.
    pub(crate) copy: (u32, u32),
    /// the input pixels averaged into each output pixel, across and down.
    pub(crate) scale: (u32, u32),
    pub(crate) flip: bool,
    pub(crate) input_linear: bool,
    pub(crate) output_tiled: bool,
    pub(crate) input_format: ColorFormat,
    pub(crate) output_format: ColorFormat,
    /// the output keeps the input's alpha whatever its format, for the bottom layer
    /// (bottom_layer); memory still gets the format's bytes when it is read back.
    pub(crate) keep_alpha: bool,
}

/// a compute pipeline, the shader and what it takes.
struct Compute {
    shader: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

/// a texture copied from a surface the GPU drew.
struct Copied {
    image: Image,
    surface: usize,
    /// the surface's generation when it was copied.
    generation: u64,
    /// the texture as memory held it, for the rows past the surface when
    /// it reaches past its last row.
    memory: Option<Arc<[[u8; 4]]>>,
    used: u64,
}

struct Texture {
    image: Image,
    /// holds the decoded texels the key points at, so the key stays theirs.
    _texels: Arc<[[u8; 4]]>,
    used: u64,
}

/// a texture pack's picture, drawn with for every texture it replaces.
struct Replaced {
    image: Image,
    bytes: u64,
    used: u64,
    width: u32,
    height: u32,
    levels: u32,
}

impl Replaced {
    /// the smallest of its sizes a texture of this size is drawn with, the
    /// one nearest the texture's own and no smaller, so that what a game
    /// shows at a distance stays as it was, and alpha tested leaves and
    /// fences do not thin out as smaller sizes average them away.
    fn smallest(&self, (width, height): (u32, u32)) -> u32 {
        let times = (self.width / width.max(1)).min(self.height / height.max(1));
        times.max(1).ilog2().min(self.levels - 1)
    }
}

/// how a sampler filters and wraps, and goes between an image's sizes.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Filtering {
    /// bilinear rather than point sampling, magnifying and minifying.
    magnify: bool,
    minify: bool,
    /// blends the two sizes about the level of detail rather than taking
    /// the nearer.
    between: bool,
    s: Wrap,
    t: Wrap,
    /// the levels of detail it is kept between, see Lod, and its bias in
    /// 256ths.
    levels: (u8, u8),
    bias: i16,
}

impl Filtering {
    /// a unit's, for its texture's sizes.
    fn of(bound: &BoundTexture) -> Filtering {
        let lod = bound.lod;
        match bound.levels {
            // one size is only ever magnified
            1 => Filtering { minify: bound.linear, between: false, levels: (0, 0), bias: 0, ..Filtering::wrapping(bound) },
            _ => Filtering { minify: lod.linear, between: lod.between, levels: (lod.min, lod.max), bias: lod.bias, ..Filtering::wrapping(bound) },
        }
    }

    /// for a texture pack's picture, going between its sizes down to
    /// smallest, a little sharper than the rate the coordinates change
    /// gives, so that one drawn a little smaller than its own size, as at 3
    /// times the console's resolution, stays as sharp as it is.
    fn picture(bound: &BoundTexture, smallest: u32) -> Filtering {
        Filtering {
            minify: bound.linear,
            between: smallest > 0 && bound.linear,
            levels: (0, smallest as u8),
            bias: if smallest > 0 { -128 } else { 0 },
            ..Filtering::wrapping(bound)
        }
    }

    /// the unit's magnifying filter and wrapping, one size of its texture.
    fn wrapping(bound: &BoundTexture) -> Filtering {
        Filtering { s: bound.wrap_s, t: bound.wrap_t, magnify: bound.linear, ..Filtering::OFF }
    }

    /// what a unit that is off samples with.
    const OFF: Filtering =
        Filtering { magnify: false, minify: false, between: false, s: Wrap::ClampToEdge, t: Wrap::ClampToEdge, levels: (0, 0), bias: 0 };
}

/// how long a refresh spends uploading texture pack pictures, and how many
/// bytes of them it uploads, past the first picture, so that a scene's
/// pictures coming in at once are spread over a few frames rather than hold
/// one up. each costs most of a millisecond however small.
const REPLACING_TIME: std::time::Duration = std::time::Duration::from_millis(2);
const REPLACING_BYTES: u64 = 64 << 20;
/// the bytes a refresh uploads with the size budget on, more only for one
/// picture alone that has been put off once.
const UPLOAD_BYTES: u64 = 8 << 20;

fn replacement_fits(spent: std::time::Duration, uploaded: u64, bytes: u64) -> bool {
    // One oversized picture must fit an empty budget or it can never upload.
    spent < REPLACING_TIME && (uploaded == 0 || bytes <= REPLACING_BYTES.saturating_sub(uploaded))
}

/// whether a picture of bytes may upload with the size budget on: when it
/// fits what is left, or is on its own in a refresh and has waited a turn.
fn upload_fits(spent: std::time::Duration, uploaded: u64, bytes: u64, deferred: bool) -> bool {
    spent < REPLACING_TIME && (bytes <= UPLOAD_BYTES.saturating_sub(uploaded) || (uploaded == 0 && deferred))
}

/// pictures up to this size are staged in the ring rather than a buffer
/// of their own, which takes a while to make.
const RING_PICTURE: u64 = 4 << 20;

/// batches a picture goes unused before it goes to make room for others,
/// when they take most of the room they may, otherwise they stay.
const REPLACED_IDLE: u64 = 60;
/// HD movie pictures go into a few images the size of a movie's canvas,
/// reused in turn, through a few staging buffers, each reused once no batch
/// in flight can still be reading it: making an image and a staging buffer
/// for every picture, 30 a second, cost the frame that did it 12-17 ms on
/// an Adreno 740. both go once no movie has been drawn for a while.
const MOVIE_IMAGES: usize = 6;
const MOVIE_STAGING: usize = 4;
const MOVIE_REUSE: u64 = IN_FLIGHT as u64 + 2;
const MOVIE_IDLE: u64 = 600;

/// an image holding an HD movie picture in its top-left.
struct MovieImage {
    /// the frame it holds, none while it holds none.
    id: Option<u64>,
    image: Image,
    size: (u32, u32),
    used: u64,
}

/// batches a picture read for a texture no longer drawn waits to be
/// uploaded before the memory it takes goes.
const WAITING_IDLE: u64 = 120;

/// batches pictures wait to be read and uploaded after the GPU had no
/// memory for one.
const REPLACING_PAUSE: u64 = 60;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey {
    /// the blend function register, when blending.
    blend: Option<u32>,
    /// the logic op, when one other than copy is in use.
    logic_op: Option<LogicOp>,
    /// red, green, blue and alpha writes, one bit each.
    mask: u32,
    depth: bool,
    vertex: VertexStage,
    /// the fragment shader's specialization constants, what decides its
    /// shape, the combiners, the units, lighting, the alpha test, depth.
    fragment: [u32; FRAGMENT_CONSTANTS],
}

/// the fragment shader's specialization constants, as raster.frag numbers
/// them: 29 makes it the generic shader, 30 is the lighting lookups' shape.
const FRAGMENT_CONSTANTS: usize = 31;

/// raster.frag's DYNAMIC constant, which makes the generic shader.
const DYNAMIC_CONSTANT: usize = 29;

/// the generic fragment shader's specialization, which reads what the
/// others have as constants from the draw's registers.
const GENERIC: [u32; FRAGMENT_CONSTANTS] = {
    let mut constants = [0; FRAGMENT_CONSTANTS];
    constants[DYNAMIC_CONSTANT] = 1;
    constants
};

/// the generic fragment shader for a draw's constants. it keeps whether
/// lighting and the procedural texture are on as constants, a lot of code
/// it goes without when they are off, which costs a lot on a small GPU, and
/// which build of the shader it is.
fn generic(fragment: &[u32; FRAGMENT_CONSTANTS]) -> [u32; FRAGMENT_CONSTANTS] {
    let mut generic = GENERIC;
    generic[25] = fragment[25] & 0x400;
    // lighting on or off; its shape the generic shader reads from the uniforms
    generic[26] = fragment[26] & 1;
    generic[28] = fragment[28] & WRITES_DEPTH;
    generic
}

/// the bit of the depth mode constant for the build of raster.frag that
/// works depth out itself.
const WRITES_DEPTH: u32 = 4;

/// the state draws set as they go rather than their pipelines hold, when
/// the device can, so that draws differing only in it share a pipeline.
/// the generic pipelines are then few enough to make them all at the start,
/// rather than each on the draw that first needs it, which stalled the game
/// for as long as the driver took, up to a third of a second.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Dynamic {
    /// blending on or off, its equation, and the color write mask.
    pub(crate) blend: bool,
    /// the logic op on or off, and which.
    pub(crate) logic_op: bool,
    /// vertex input bindings and attributes (VK_EXT_vertex_input_dynamic_state).
    pub(crate) vertex_input: bool,
}

/// every generic pipeline a draw can need when the blend state is dynamic,
/// with the vertex stages that draws have.
fn generic_keys(shades: bool) -> Vec<PipelineKey> {
    let vertices: &[VertexStage] = if shades { &[VertexStage::Interpreted, VertexStage::Placed] } else { &[VertexStage::Placed] };
    let mut keys = Vec::new();
    for &vertex in vertices {
        for depth in [true, false] {
            for lighting in [0, 1] {
                for procedural in [0, 0x400] {
                    for writes in [0, WRITES_DEPTH] {
                        let mut fragment = GENERIC;
                        fragment[25] = procedural;
                        fragment[26] = lighting;
                        fragment[28] = writes;
                        keys.push(PipelineKey { blend: None, logic_op: None, mask: 0xF, depth, vertex, fragment });
                    }
                }
            }
        }
    }
    keys
}

/// what the PICA's blend function register asks for.
fn blend_equation(config: u32) -> vk::ColorBlendEquationEXT {
    let factor = |raw: u32| {
        if raw & 0xF == 15 {
            vk::BlendFactor::ONE
        } else {
            // the PICA numbers its factors the way Vulkan does
            vk::BlendFactor::from_raw((raw & 0xF) as i32)
        }
    };
    let equation = |raw: u32| {
        if raw & 7 > 4 {
            vk::BlendOp::ADD
        } else {
            vk::BlendOp::from_raw((raw & 7) as i32)
        }
    };
    vk::ColorBlendEquationEXT::default()
        .color_blend_op(equation(config))
        .alpha_blend_op(equation(config >> 8))
        .src_color_blend_factor(factor(config >> 16))
        .dst_color_blend_factor(factor(config >> 20))
        .src_alpha_blend_factor(factor(config >> 24))
        .dst_alpha_blend_factor(factor(config >> 28))
}

/// the build of raster.frag a pipeline runs, of the one leaving depth to
/// the rasterizer and the one working it out.
fn fragment_module([plain, writing]: [vk::ShaderModule; 2], key: &PipelineKey) -> vk::ShaderModule {
    if key.fragment[28] & WRITES_DEPTH != 0 {
        writing
    } else {
        plain
    }
}

/// what a draw's vertices go through on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum VertexStage {
    /// triangles the CPU shaded and placed, raster.vert passing them on.
    Placed,
    /// the title's program interpreted, shade.vert.
    Interpreted,
    /// the title's program translated into a module of its own.
    Translated(vk::ShaderModule),
}

/// a program translated, by its fingerprint, its entry point and where
/// its outputs go, what the translation is made from.
type ProgramKey = (u64, u32, [u32; SEMANTICS]);

/// why a draw of a translated program is shaded on the CPU while its
/// pipeline is made, where the driver turns down the interpreter's.
pub(crate) const NOT_MADE_YET: &str = "the translated pipeline is not made yet";

/// how far a program's translation got.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Translation {
    /// the compiler is on it.
    Pending,
    /// it is shaded on the CPU, see shades_program.
    Failed,
    Done(vk::ShaderModule),
}

/// work for the compiler thread.
enum Job {
    /// a program to translate.
    Translate(ProgramKey, Arc<Program>),
    /// a pipeline to compile, with its vertex shader's module.
    Compile(PipelineKey, vk::ShaderModule),
}

/// what the compiler thread made of a job.
enum Made {
    /// the SPIR-V and the source it came from, which programs that run
    /// the same share a module by.
    Translated(ProgramKey, Result<(Vec<u32>, String), String>),
    Compiled(PipelineKey, Result<vk::Pipeline, String>),
}

/// the jobs waiting for the compiler threads, translations first, as they
/// are quick and pipelines wait for them, then the generic pipelines made at
/// the start, which draws fall back on, then the pipelines asked for last,
/// as those are what is being drawn now, and whether the threads should stop.
struct Queue {
    translations: VecDeque<Job>,
    generic: VecDeque<Job>,
    compiles: Vec<Job>,
    /// the pipelines of earlier runs, made when nothing else waits, and by
    /// no more of the threads than leaves one for what is asked for.
    warm: VecDeque<Job>,
    warm_running: usize,
    warm_limit: usize,
    warm_left: usize,
    warm_started: Option<std::time::Instant>,
    /// the keys of the pipelines asked for, those of earlier runs too, and
    /// how many were kept on disk. none when they are not kept.
    keys: Option<Vec<PipelineKey>>,
    keys_saved: usize,
    stopped: bool,
    /// pipelines compiled since the cache was last kept on disk, and when
    /// that was, which a thread with nothing else to do sees to.
    compiled: usize,
    saved: std::time::Instant,
    /// a pipeline was compiled on a draw, which stalled it: the cache is kept
    /// at once rather than at the next SAVE_EVERY, as a run killed before then
    /// (Android stops apps without warning) would stall on it again.
    save_now: bool,
}

/// threads translating programs and compiling pipelines, which takes the
/// driver up to seconds for one. draws go on meanwhile through pipelines
/// that draw the same, rather than stall.
struct Compiler {
    queue: Arc<(Mutex<Queue>, Condvar)>,
    made: mpsc::Receiver<Made>,
    /// the jobs queued and not made yet.
    outstanding: usize,
    /// the pipelines asked for, each only once.
    asked: QuickSet<PipelineKey>,
    /// the pipelines of translated programs queued and not made yet.
    compiling: usize,
    threads: Vec<thread::JoinHandle<()>>,
}

impl Compiler {
    /// the threads, compiling with a cache, a layout and a fragment shader
    /// that outlive them. a slow driver takes a long while over a scene's
    /// pipelines, which are drawn through the slower generic shader until
    /// then, so there is one for each core the emulation and the driver
    /// leave, up to three.
    fn start(
        device: ash::Device,
        cache: vk::PipelineCache,
        kept: Option<Arc<std::path::Path>>,
        layout: vk::PipelineLayout,
        fragments: [vk::ShaderModule; 2],
        dynamic: Dynamic,
        depth_format: vk::Format,
    ) -> Compiler {
        let waiting = Queue {
            translations: VecDeque::new(),
            generic: VecDeque::new(),
            compiles: Vec::new(),
            warm: VecDeque::new(),
            warm_running: 0,
            warm_limit: 1,
            warm_left: 0,
            warm_started: None,
            keys: (kept.is_some() && warms_pipelines()).then(Vec::new),
            keys_saved: 0,
            stopped: false,
            compiled: 0,
            saved: std::time::Instant::now(),
            save_now: false,
        };
        let queue = Arc::new((Mutex::new(waiting), Condvar::new()));
        let (sent, made) = mpsc::channel();
        let count = thread::available_parallelism().map_or(1, |cores| cores.get().saturating_sub(2).clamp(1, 3));
        queue.0.lock().unwrap_or_else(PoisonError::into_inner).warm_limit = count.saturating_sub(1).max(1);
        let threads = (0..count)
            .map_while(|_| {
                let (jobs, sent, device, kept) = (queue.clone(), sent.clone(), device.clone(), kept.clone());
                thread::Builder::new()
                    .name("shader compiler".into())
                    .spawn(move || compile(&jobs, &sent, &device, cache, kept.as_deref(), layout, fragments, dynamic, depth_format))
                    .ok()
            })
            .collect();
        Compiler { queue, made, outstanding: 0, asked: QuickSet::default(), compiling: 0, threads }
    }

    /// queues a generic pipeline ahead of the pipelines asked for, unless
    /// there are no threads, when it is not made until a draw needs it.
    fn send_generic(&mut self, job: Job) {
        if self.threads.is_empty() {
            return;
        }
        let (queue, ready) = &*self.queue;
        queue.lock().unwrap_or_else(PoisonError::into_inner).generic.push_back(job);
        ready.notify_one();
        self.outstanding += 1;
    }

    /// queues the pipelines of earlier runs behind everything else, and
    /// has the keys kept from now on. their pipelines land in the map as
    /// the others do, before the game asks for them.
    fn warm(&mut self, keys: Vec<PipelineKey>, mut job: impl FnMut(PipelineKey) -> Job) {
        let (queue, ready) = &*self.queue;
        let mut waiting = queue.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(kept) = waiting.keys.as_mut() else {
            return;
        };
        *kept = keys.clone();
        waiting.keys_saved = keys.len();
        if self.threads.is_empty() || keys.is_empty() {
            return;
        }
        log::info!("{} pipelines of earlier runs are made in the background", keys.len());
        let count = keys.len();
        crate::WARM_QUEUED[1].store(count, std::sync::atomic::Ordering::Relaxed);
        crate::WARM_LEFT[1].store(count, std::sync::atomic::Ordering::Relaxed);
        waiting.warm_left = count;
        waiting.warm_started = Some(std::time::Instant::now());
        waiting.warm.extend(keys.into_iter().map(&mut job));
        ready.notify_all();
        self.outstanding += count;
    }

    /// notes a pipeline compiled on a draw: its key is kept, so the next run
    /// makes it in the background before a draw asks, and the cache is kept
    /// on disk soon. neither happened before, and a stand-in pipeline compiled
    /// on a draw stalled every run that ended within SAVE_EVERY of it.
    fn compiled_on_draw(&self, key: PipelineKey) {
        self.record(key);
        let (queue, ready) = &*self.queue;
        let mut waiting = queue.lock().unwrap_or_else(PoisonError::into_inner);
        waiting.compiled += 1;
        waiting.save_now = true;
        ready.notify_one();
    }

    /// notes a pipeline the game asked for, to be kept for the next run.
    fn record(&self, key: PipelineKey) {
        let (queue, ready) = &*self.queue;
        let mut waiting = queue.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(keys) = waiting.keys.as_mut() {
            if keys.len() < MOST_KEYS && !matches!(key.vertex, VertexStage::Translated(_)) && !keys.contains(&key) {
                keys.push(key);
                ready.notify_one();
            }
        }
    }

    /// queues a job for the threads, or gives it back when there are none.
    fn send(&mut self, job: Job) -> Option<Job> {
        if self.threads.is_empty() {
            return Some(job);
        }
        let (queue, ready) = &*self.queue;
        let mut waiting = queue.lock().unwrap_or_else(PoisonError::into_inner);
        if let Job::Compile(PipelineKey { vertex: VertexStage::Translated(_), .. }, _) = job {
            self.compiling += 1;
        }
        match job {
            Job::Translate(..) => waiting.translations.push_back(job),
            Job::Compile(..) => waiting.compiles.push(job),
        }
        ready.notify_one();
        self.outstanding += 1;
        None
    }

    /// a pipeline came back, made or turned down: one send queued, unless
    /// it was made without the threads.
    fn compiled(&mut self, key: &PipelineKey) {
        if let VertexStage::Translated(_) = key.vertex {
            self.compiling = self.compiling.saturating_sub(1);
        }
    }

    /// waits for the jobs the threads are on and drops the rest, giving
    /// back the pipelines they made that no one took.
    fn finish(&mut self) -> Vec<vk::Pipeline> {
        let (queue, ready) = &*self.queue;
        let mut waiting = queue.lock().unwrap_or_else(PoisonError::into_inner);
        waiting.stopped = true;
        waiting.translations.clear();
        waiting.generic.clear();
        waiting.compiles.clear();
        waiting.warm.clear();
        crate::WARM_LEFT[1].store(0, std::sync::atomic::Ordering::Relaxed);
        ready.notify_all();
        drop(waiting);
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
        let made = self.made.try_iter().filter_map(|made| match made {
            Made::Compiled(_, Ok(pipeline)) => Some(pipeline),
            _ => None,
        });
        made.collect()
    }
}

/// what a compiler thread does until it is told to stop, jobs as they come,
/// and keeping the cache on disk now and then when there are none.
#[allow(clippy::too_many_arguments)]
fn compile(
    jobs: &(Mutex<Queue>, Condvar),
    sent: &mpsc::Sender<Made>,
    device: &ash::Device,
    cache: vk::PipelineCache,
    kept: Option<&std::path::Path>,
    layout: vk::PipelineLayout,
    fragments: [vk::ShaderModule; 2],
    dynamic: Dynamic,
    depth_format: vk::Format,
) {
    let (queue, ready) = jobs;
    let lock = || queue.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        let mut waiting = lock();
        let mut warmed = false;
        let job = loop {
            if waiting.stopped {
                return;
            }
            if let Some(job) =
                waiting.translations.pop_front().or_else(|| waiting.generic.pop_front()).or_else(|| waiting.compiles.pop())
            {
                break job;
            }
            if waiting.warm_running < waiting.warm_limit {
                if let Some(job) = waiting.warm.pop_front() {
                    waiting.warm_running += 1;
                    warmed = true;
                    break job;
                }
            }
            if waiting.compiled == 0 && waiting.keys.as_ref().map_or(0, Vec::len) == waiting.keys_saved {
                waiting = ready.wait(waiting).unwrap_or_else(PoisonError::into_inner);
            } else if let Some(left) = SAVE_EVERY.checked_sub(waiting.saved.elapsed()).filter(|left| !left.is_zero() && !waiting.save_now) {
                waiting = ready.wait_timeout(waiting, left).unwrap_or_else(PoisonError::into_inner).0;
            } else {
                // the others find nothing to keep meanwhile
                (waiting.compiled, waiting.saved, waiting.save_now) = (0, std::time::Instant::now(), false);
                let keys = waiting.keys.clone();
                waiting.keys_saved = keys.as_ref().map_or(0, Vec::len);
                drop(waiting);
                if let Some(path) = kept {
                    save_pipeline_cache(device, cache, path);
                    if let Some(keys) = keys {
                        save_keys(&keys_path(path), &keys, dynamic);
                    }
                }
                waiting = lock();
            }
        };
        drop(waiting);
        let compiles = matches!(job, Job::Compile(..));
        let made = work(job, device, cache, layout, fragments, dynamic, depth_format);
        let mut waiting = lock();
        waiting.compiled += compiles as usize;
        if warmed {
            waiting.warm_running -= 1;
            waiting.warm_left -= 1;
            crate::WARM_LEFT[1].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            if waiting.warm_left == 0 {
                if let Some(started) = waiting.warm_started.take() {
                    log::info!("the pipelines of earlier runs are made, in {:.1} s", started.elapsed().as_secs_f64());
                }
            }
        }
        drop(waiting);
        if sent.send(made).is_err() {
            return;
        }
    }
}

/// a job done, on the compiler thread or, when waiting for it, on the
/// caller's.
fn work(
    job: Job,
    device: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    fragments: [vk::ShaderModule; 2],
    dynamic: Dynamic,
    depth_format: vk::Format,
) -> Made {
    let started = std::time::Instant::now();
    match job {
        Job::Translate(key, program) => {
            // a panic is a bug in the translation, which the CPU covers for
            let source = std::panic::catch_unwind(|| glsl::translate_native(&program, key.1, &key.2, dynamic.vertex_input))
                .unwrap_or_else(|_| Err("the translation panicked".to_owned()));
            let made = source.and_then(|source| Ok((glsl::compile(&source)?, source)));
            match &made {
                Ok((_, source)) => log::debug!(
                    target: "zakuro_gpu::programs",
                    "translated program {:016X} from {} in {:.1} ms, {} bytes of GLSL{}",
                    key.0,
                    key.1,
                    started.elapsed().as_secs_f64() * 1000.0,
                    source.len(),
                    if source.contains("switch (pc)") { ", dispatched" } else { "" }
                ),
                Err(error) => log::debug!(
                    target: "zakuro_gpu::programs",
                    "program {:016X} from {} is shaded on the CPU, {error}",
                    key.0,
                    key.1
                ),
            }
            Made::Translated(key, made)
        }
        Job::Compile(key, module) => {
            let modules = [module, fragment_module(fragments, &key)];
            let made = compile_pipeline(device, cache, layout, modules, &key, vk::PipelineCreateFlags::empty(), dynamic, depth_format);
            log::debug!(
                target: "zakuro_gpu::pipelines",
                "compiled a pipeline while drawing went on, in {:.1} ms",
                started.elapsed().as_secs_f64() * 1000.0
            );
            Made::Compiled(key, made)
        }
    }
}

/// a draw pipeline for a key, with its vertex and fragment shader modules,
/// drawing depth in the depth format given.
#[allow(clippy::too_many_arguments)]
fn compile_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    [vertex, fragment]: [vk::ShaderModule; 2],
    key: &PipelineKey,
    flags: vk::PipelineCreateFlags,
    dynamic: Dynamic,
    depth_format: vk::Format,
) -> Result<vk::Pipeline, String> {
    crate::PIPELINES_COMPILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let entries: Vec<vk::SpecializationMapEntry> = (0..FRAGMENT_CONSTANTS as u32)
        .map(|id| vk::SpecializationMapEntry::default().constant_id(id).offset(id * 4).size(4))
        .collect();
    let constants: Vec<u8> = key.fragment.iter().flat_map(|value| value.to_le_bytes()).collect();
    let specialization = vk::SpecializationInfo::default().map_entries(&entries).data(&constants);
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vertex)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fragment)
            .name(c"main")
            .specialization_info(&specialization),
    ];
    let bindings = [vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(VERTEX_SIZE as u32)
        .input_rate(vk::VertexInputRate::VERTEX)];
    let attributes: Vec<_> = (0..6)
        .map(|location| {
            vk::VertexInputAttributeDescription::default()
                .location(location)
                .binding(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(location * 16)
        })
        .collect();
    // the shaded pipelines read their vertices out of a storage buffer
    let vertex_input = match key.vertex {
        VertexStage::Placed => vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes),
        _ => vk::PipelineVertexInputStateCreateInfo::default(),
    };
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    // depth comes from the fragment shader, what the CPU sends it has
    // been clipped already, what the GPU shades has z clipped to 0..w.
    // the images run bottom up, so a triangle wound counter-clockwise
    // with y up is wound clockwise to Vulkan, which culls per draw
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(key.vertex == VertexStage::Placed)
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE)
        .line_width(1.0);
    let multisample =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
    let mut attachment = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::from_raw(key.mask));
    if let Some(config) = key.blend {
        let equation = blend_equation(config);
        attachment = attachment
            .blend_enable(true)
            .color_blend_op(equation.color_blend_op)
            .alpha_blend_op(equation.alpha_blend_op)
            .src_color_blend_factor(equation.src_color_blend_factor)
            .dst_color_blend_factor(equation.dst_color_blend_factor)
            .src_alpha_blend_factor(equation.src_alpha_blend_factor)
            .dst_alpha_blend_factor(equation.dst_alpha_blend_factor);
    }
    let attachments = [attachment];
    let mut blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
    if let Some(op) = key.logic_op {
        blend = blend.logic_op_enable(true).logic_op(logic_op(op));
    }
    let mut dynamic_states = vec![
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::DEPTH_TEST_ENABLE,
        vk::DynamicState::DEPTH_WRITE_ENABLE,
        vk::DynamicState::DEPTH_COMPARE_OP,
        vk::DynamicState::STENCIL_TEST_ENABLE,
        vk::DynamicState::STENCIL_OP,
        vk::DynamicState::STENCIL_COMPARE_MASK,
        vk::DynamicState::STENCIL_WRITE_MASK,
        vk::DynamicState::STENCIL_REFERENCE,
        vk::DynamicState::BLEND_CONSTANTS,
        vk::DynamicState::CULL_MODE,
        vk::DynamicState::PRIMITIVE_TOPOLOGY,
    ];
    if dynamic.blend {
        dynamic_states.extend([
            vk::DynamicState::COLOR_BLEND_ENABLE_EXT,
            vk::DynamicState::COLOR_BLEND_EQUATION_EXT,
            vk::DynamicState::COLOR_WRITE_MASK_EXT,
        ]);
    }
    if dynamic.logic_op {
        dynamic_states.extend([vk::DynamicState::LOGIC_OP_ENABLE_EXT, vk::DynamicState::LOGIC_OP_EXT]);
    }
    if dynamic.vertex_input && matches!(key.vertex, VertexStage::Translated(_)) {
        dynamic_states.push(vk::DynamicState::VERTEX_INPUT_EXT);
    }
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let color_formats = [COLOR_FORMAT];
    let depth_format = if key.depth { depth_format } else { vk::Format::UNDEFINED };
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(depth_format)
        .stencil_attachment_format(depth_format);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    // SAFETY: every state the create info points at lives until it
    // returns
    unsafe { device.create_graphics_pipelines(cache, &[info], None) }
        .map(|pipelines| pipelines[0])
        .map_err(|(_, error)| format!("could not create a pipeline, {error}"))
}

pub struct Hardware {
    /// the device, maybe the presenter's too, kept until this lets go.
    _shared: Arc<SharedDevice>,
    /// whether the presenter shares the device, and shows screens straight
    /// from the images the GPU turns them upright into.
    direct: bool,
    device: ash::Device,
    push: ash::khr::push_descriptor::Device,
    /// whether descriptors are pushed or written into sets, see pushes_descriptors.
    pushes: bool,
    /// the batch's descriptor sets where they are not pushed.
    sets: SetPools,
    /// why a draw could not get its descriptor set, its batch then failing to submit: the
    /// draws are recorded where nothing can return an error.
    unbound: Option<String>,
    queue: vk::Queue,
    memory_types: vk::PhysicalDeviceMemoryProperties,
    uniform_alignment: u64,
    storage_alignment: u64,
    pool: vk::CommandPool,
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    /// the batches handed to the GPU that it may still be running, oldest
    /// first.
    in_flight: VecDeque<Frame>,
    /// command buffers, fences and rings free for the next batch.
    free: Vec<Frame>,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    vertex_shader: vk::ShaderModule,
    fragment_shader: vk::ShaderModule,
    depth_fragment_shader: vk::ShaderModule,
    shade_shader: vk::ShaderModule,
    /// whether draws go to shade_shader.
    shades: bool,
    /// whether programs are translated rather than interpreted.
    translates: bool,
    /// what a surface's memory was read into last, the next read's buffer.
    scratch: Vec<u8>,
    /// the programs seen and how far their translation got.
    translated: QuickMap<ProgramKey, Translation>,
    /// the last draw's program and how far its translation got, which the
    /// next draw mostly shares, until the compiler brings anything in.
    last_translation: Option<(ProgramKey, Translation)>,
    /// the translated modules some pipeline is made with, to say when the
    /// driver first takes one.
    built: HashSet<vk::ShaderModule>,
    /// the batch a translation or a translated program's pipeline last
    /// came in during, see pipeline_path.
    settled: u64,
    /// the modules made, by their source, which programs differing only in
    /// words they never run share, and so their pipelines.
    modules: HashMap<String, vk::ShaderModule>,
    /// whether draws wait for their translations and pipelines rather than
    /// draw the same through others meanwhile.
    waits: bool,
    /// whether draws always go through the generic fragment shader, to
    /// compare the two.
    generic: bool,
    compiler: Compiler,
    /// whether the device does logic ops.
    logic_ops: bool,
    /// the state draws set as they go, and what sets it.
    dynamic: Dynamic,
    blend_state: Option<ash::ext::extended_dynamic_state3::Device>,
    logic_op_state: Option<ash::ext::extended_dynamic_state2::Device>,
    vertex_input_state: Option<ash::ext::vertex_input_dynamic_state::Device>,
    /// supported native Vulkan vertex attribute formats (indexed by format_code 0..=16).
    vertex_formats: [vk::Format; 17],
    /// hardware limits on vertex input binding stride and attribute offset.
    max_vertex_stride: u32,
    max_vertex_offset: u32,
    /// where the batch copied programs, by their fingerprints.
    programs: QuickMap<u64, u64>,
    /// the blocks the last draw staged, its uniforms and what else its
    /// vertex shader read.
    uniforms: Block,
    shading: Block,
    pipelines: QuickMap<PipelineKey, vk::Pipeline>,
    /// the last pipeline a draw found made for its own key, which the next
    /// draw mostly shares. a pipeline stays in the map for good.
    last_pipeline: Option<(PipelineKey, vk::Pipeline)>,
    /// made the first time a display transfer runs here.
    transfer: Option<Compute>,
    fragment_transfer: Option<Compute>,
    /// made the first time a texture is read out of a depth buffer, with
    /// where the samples go on the way.
    depth: Option<Compute>,
    /// made the first time a scaled screen is captured.
    upright: Option<Compute>,
    /// the same writing an image, made the first time it is needed.
    upright_image: Option<Compute>,
    tone: Option<Compute>,
    samplers: QuickMap<Filtering, vk::Sampler>,
    /// the furthest a sampler's bias reaches, past which a unit's is cut.
    max_bias: f32,
    ring: Buffer,
    used: u64,
    /// vertex arrays kept across batches, how much of it they take, and
    /// the arrays draws read, by address and length, see kept.
    heap: Buffer,
    heap_used: u64,
    arrays: QuickMap<u64, Seen>,
    /// what the command buffer was last set to draw with.
    set: Set,
    /// what each binding of the draws' descriptor set was last pushed
    /// with in the command buffer, a view and a sampler or a buffer, where
    /// in it and how much. the rest keep theirs when a draw pushes some,
    /// the layout being the same for every draw.
    pushed: [Option<[u64; 3]>; BINDINGS],
    readback: Option<Buffer>,
    surfaces: Vec<Surface>,
    /// by the address of the decoded texels.
    textures: QuickMap<usize, Texture>,
    /// textures copied from surfaces, by what they are.
    copies: QuickMap<DrawnTexture, Copied>,
    /// texture pack pictures, by the hash of the textures they replace.
    replaced: HashMap<u64, Replaced>,
    /// HD movie pictures, see movie.rs and MOVIE_IMAGES: the images, the
    /// staging buffers with the batch that last used each, and how long the
    /// uploads took on this thread, how many, in all and the longest.
    movie_images: Vec<MovieImage>,
    movie_staging: Vec<(Buffer, u64)>,
    movie_uploads: (u32, std::time::Duration, std::time::Duration),
    /// the bytes those take, and how many they may, half the GPU's memory.
    replaced_bytes: u64,
    replaced_budget: u64,
    /// how many of them may stay, each being memory of its own, of which
    /// some drivers give out 4096 in all.
    replaced_most: usize,
    /// how long this refresh spent uploading them, and how many
    /// bytes it uploaded.
    replacing: (std::time::Duration, u64),
    /// the buffers they were uploaded from, by batch, freed once it is done.
    staged: Vec<(u64, Buffer)>,
    /// the switches for pooled memory, the size budget and copying
    /// pictures on another thread.
    pooled_uploads: bool,
    upload_size_budget: bool,
    threaded_picture_copy: bool,
    /// device memory blocks pictures are carved from.
    image_pool: std::cell::RefCell<Vec<HeapBlock>>,
    /// staging buffers the GPU is done with, kept for the next big picture.
    spare: Vec<Buffer>,
    /// pictures being copied to staging memory, by hash.
    copying: HashMap<u64, Copying>,
    /// pictures put off for their size, by hash.
    deferred: std::collections::HashSet<u64>,
    /// pictures asked for and not uploaded yet, by hash, with the batch
    /// they were last asked for in.
    waiting: HashMap<u64, (Arc<Material>, u64)>,
    /// the batch pictures are read and uploaded again from, after the GPU
    /// had no memory for one.
    replacing_from: u64,
    /// the widest or highest image the GPU makes.
    max_image_size: u32,
    /// what unused texture units sample.
    blank: Image,
    /// the tables' generation and where the batch copied them.
    tables: Option<((u64, u64, u64, Read), u64)>,
    /// a hash of each lighting table, with the generation it was taken
    /// at, and which tables those were.
    light_hashes: (u64, [(u64, u64); lighting::TABLES]),
    /// the sets of tables the batch copied and where, by the hashes of
    /// the lighting tables and the generations of the others.
    copied_tables: Vec<(TablesKey, u64)>,
    recording: bool,
    /// uploads waiting for a barrier before anything reads them.
    uploads: bool,
    /// the color and depth surfaces being rendered into.
    rendering: Option<(usize, Option<usize>)>,
    /// what the draws do for frame interpolation.
    pub(crate) pass: Pass,
    /// whether draws go into twins at all, which frame interpolation turns
    /// on for a title drawing a picture every other refresh.
    twins: bool,
    /// the setting drawing the bottom screen at half the scale, see bottom_scale.
    half_bottom: bool,
    /// the next draws go into the bottom screen's buffer, see halve_for_draw.
    pub(crate) bottom_draw: bool,
    /// the color and depth buffers, by address and width, that the title draws twice as wide
    /// as the screen and halves itself, a supersampling of its own. above the console's
    /// resolution they are drawn at half the scale across, into the left half of their
    /// images, so the title's halving meets the screen's own pixels, see set_squeezed.
    squeezed: Vec<(u32, u32)>,
    /// buffers a title works on a tile at a time, the GPU keeping them whole, see set_held.
    held: Vec<Held>,
    /// depth buffers whose lookup finds the color the GPU drew over the same memory dead, see
    /// set_dead_colors.
    dead_colors: Vec<u32>,
    /// the images a held buffer is read or written through at another width, by size.
    held_images: Vec<((u32, u32), Image)>,
    /// the tone's glow and spread images, a quarter of a scene's size at 1x either way, by
    /// that size and which, kept as long as the rasterizer: work recorded earlier may still
    /// read them, and a title has a size or two. see tone.comp.
    tone_images: Vec<((u32, u32), usize, Image)>,
    /// draws waiting to go into twins, after the rendering they follow ends,
    /// so that each run of draws into the same buffers renders into their
    /// twins once rather than once a draw.
    twin_draws: Vec<Recorded>,
    /// the color surface the draw being recorded draws into, for the profiler (see COPY_KINDS).
    draw_target: Option<usize>,
    /// surfaces that draws waiting in twin_draws sample straight from (see direct_source) while
    /// the surface itself is untwinned: a real draw into one has to wait until those are recorded.
    twin_reads: Vec<usize>,
    /// textures sampled straight from their surfaces so far, see direct_source.
    pub(crate) direct_samples: u64,
    /// always copies textures out of surfaces, for comparing in tests, as experiment 1 << 24 does.
    pub(crate) copies_only: bool,
    /// textures copied from twins, as copies has those from surfaces.
    twin_copies: QuickMap<DrawnTexture, Copied>,
    /// the batch the draw a draw in between follows staged its vertices
    /// and its indices in, and where, which the one in between reads too.
    twinned_inputs: Option<(u64, Staged, Staged, bool, VertexLayout, [u64; 12])>,
    batch: u64,
    name: String,
    /// how many times the console's resolution surfaces are drawn at.
    scale: u32,
    /// what depth buffers are drawn into, DEPTH_FORMAT, or where the GPU
    /// can't, FLOAT_DEPTH_FORMAT.
    depth_format: vk::Format,
    /// whether the GPU can blit the color format, which scaling needs.
    blits: bool,
    /// whether it can blit the depth format too. Intel's drivers for
    /// Windows can't blit into it, so there a depth buffer is scaled on the
    /// CPU on its way to and from memory, which is rare, and it has no image
    /// at the console's resolution.
    depth_blits: bool,
    timing: Option<Timing>,
    barriers: u64,
    /// whether anything that writes memory was recorded since the last
    /// barrier, without which another one adds nothing.
    unfenced: bool,
    renderings: u64,
    draws: u64,
    /// the pipelines compiled before, kept on disk between runs, so a
    /// combination of fragment stages seen once does not stall again.
    pipeline_cache: vk::PipelineCache,
    /// the file they are kept in, none for nowhere.
    kept_pipelines: Option<Arc<std::path::Path>>,
    /// whether this run writes them, holding their lock, see lock_kept.
    /// one that can't take it reads them and keeps nothing.
    saves_pipelines: bool,
    _kept_lock: Option<std::fs::File>,
    /// surfaces a memory fill just covered whole, whose shadow holds what
    /// memory does exactly, for watch_filled.
    filled_whole: Vec<usize>,
}

impl Hardware {
    /// on a device of its own, keeping no pipelines, as the tests draw.
    #[cfg(test)]
    pub fn new() -> Result<Hardware, String> {
        Hardware::with_device(Arc::new(own_device()?), false, None)
    }

    /// draws with a device made by render_device, which the presenter may
    /// share, and then shows screens straight from the GPU when direct. the
    /// pipelines it compiles are kept in the file given.
    pub fn with_device(shared: Arc<SharedDevice>, direct: bool, kept_pipelines: Option<std::path::PathBuf>) -> Result<Hardware, String> {
        // development switch: ZAKURO_FRESH_PIPELINES (debug.zakuro.fresh_pipelines on Android) neither reads
        // nor writes the kept pipelines, so every pipeline is compiled as on a first run
        let fresh = std::env::var_os("ZAKURO_FRESH_PIPELINES").is_some();
        let kept_pipelines: Option<Arc<std::path::Path>> = kept_pipelines.filter(|_| !fresh).map(Into::into);
        let (instance, device, physical, family) = (shared.instance.clone(), shared.device.clone(), shared.physical, shared.family);
        let (logic_ops, statistics, dynamic) = (shared.logic_ops, shared.statistics, shared.dynamic);
        // SAFETY: the physical device came from this instance
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        let name = properties.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let push = ash::khr::push_descriptor::Device::new(&instance, &device);
        let pushes = pushes_descriptors(&instance, physical);
        if !pushes {
            log::info!("descriptors are written into sets, not pushed: this driver mishandles pushes (B09)");
        }

        // SAFETY: everything below is made from the device just created,
        // with create infos that live as long as each call
        unsafe {
            let queue = shared.queue;
            let memory_types = instance.get_physical_device_memory_properties(physical);
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
                        .queue_family_index(family),
                    None,
                )
                .map_err(vk_error("create a command pool"))?;
            let buffers = device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(IN_FLIGHT as u32 + 1),
                )
                .map_err(vk_error("allocate a command buffer"))?;
            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vk_error("create a fence"))?;
            let mut spares = Vec::with_capacity(IN_FLIGHT);
            for &commands in &buffers[1..] {
                let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vk_error("create a fence"))?;
                spares.push((commands, fence));
            }

            // the fragment stages', then the program, what else it reads and
            // the inputs of the vertex shader
            let bindings: Vec<_> = (0..8)
                .map(|binding| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(binding)
                        .descriptor_type(match binding {
                            0..=2 => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                            3 => vk::DescriptorType::UNIFORM_BUFFER,
                            _ => vk::DescriptorType::STORAGE_BUFFER,
                        })
                        .descriptor_count(1)
                        .stage_flags(if binding < 5 { vk::ShaderStageFlags::FRAGMENT } else { vk::ShaderStageFlags::VERTEX })
                })
                .collect();
            let set_layout = device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().flags(set_layout_flags(pushes)).bindings(&bindings),
                    None,
                )
                .map_err(vk_error("create a descriptor set layout"))?;
            let set_layouts = [set_layout];
            let layout = device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts), None)
                .map_err(vk_error("create a pipeline layout"))?;
            let module = |spirv: &[u8]| -> Result<vk::ShaderModule, String> {
                let words = ash::util::read_spv(&mut Cursor::new(spirv)).map_err(|e| e.to_string())?;
                device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                    .map_err(vk_error("create a shader module"))
            };
            let vertex_shader = module(VERTEX_SPIRV)?;
            let fragment_shader = module(FRAGMENT_SPIRV)?;
            let depth_fragment_shader = module(FRAGMENT_DEPTH_SPIRV)?;
            let shade_shader = module(SHADE_SPIRV)?;

            let unmade = || Buffer {
                buffer: vk::Buffer::null(),
                memory: vk::DeviceMemory::null(),
                size: 0,
                mapped: std::ptr::null_mut(),
                incoherent: false,
            };
            let depth_format = depth_format(&instance, physical).ok_or("the GPU can't draw into a depth and stencil format")?;
            if depth_format == FLOAT_DEPTH_FORMAT {
                log::info!("depth buffers are drawn in 32-bit floats standing for the console's 24 bits");
            }
            let blits_into = |format| {
                let features = instance.get_physical_device_format_properties(physical, format).optimal_tiling_features;
                features.contains(vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST)
            };
            let blits = blits_into(COLOR_FORMAT);
            // ZAKURO_DEPTH_BLITS=0 scales depth buffers the other way all the
            // same, to tell the two apart
            let depth_blits = blits_into(depth_format) && crate::backend::renderer_options().map_or_else(|| std::env::var("ZAKURO_DEPTH_BLITS").map_or(true, |v| v != "0"), |options| options.depth_blits);
            if !depth_blits {
                log::info!("the GPU can't blit depth buffers, they are scaled on the CPU on their way to and from memory");
            }
            let timestamps = instance.get_physical_device_queue_family_properties(physical)[family as usize].timestamp_valid_bits > 0;
            // the driver checks the data is for this GPU and ignores it if not
            let saved = kept_pipelines.as_deref().and_then(read_pipeline_cache).unwrap_or_default();
            let pipeline_cache = device
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&saved), None)
                .or_else(|_| device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None))
                .map_err(vk_error("create a pipeline cache"))?;
            let (kept_lock, saves_pipelines) = match kept_pipelines.as_deref().map(lock_kept) {
                Some(Err(())) => {
                    log::warn!("another process is writing this game's pipelines, a shader precompile: this run reads them and keeps nothing");
                    (None, false)
                }
                Some(Ok(lock)) => (lock, true),
                None => (None, true),
            };
            let saving = kept_pipelines.clone().filter(|_| saves_pipelines);
            let compiler = Compiler::start(device.clone(), pipeline_cache, saving, layout, [fragment_shader, depth_fragment_shader], dynamic, depth_format);
            let blend_state = dynamic.blend.then(|| ash::ext::extended_dynamic_state3::Device::new(&instance, &device));
            let logic_op_state = dynamic.logic_op.then(|| ash::ext::extended_dynamic_state2::Device::new(&instance, &device));
            let vertex_input_state = dynamic.vertex_input.then(|| ash::ext::vertex_input_dynamic_state::Device::new(&instance, &device));
            let vertex_formats = query_vertex_formats(&instance, physical);
            let max_vertex_stride = properties.limits.max_vertex_input_binding_stride;
            let max_vertex_offset = properties.limits.max_vertex_input_attribute_offset;
            let mut hardware = Hardware {
                ring: unmade(),
                sets: SetPools::default(),
                in_flight: VecDeque::with_capacity(IN_FLIGHT),
                free: spares.into_iter().map(|(commands, fence)| Frame { commands, fence, ring: unmade(), sets: SetPools::default(), pending: None }).collect(),
                blank: Image { usage: vk::ImageUsageFlags::empty(), image: vk::Image::null(), memory: vk::DeviceMemory::null(), view: vk::ImageView::null(), aspect_views: None, pooled: None },
                _shared: shared,
                direct,
                device,
                push,
                pushes,
                unbound: None,
                queue,
                memory_types,
                uniform_alignment: properties.limits.min_uniform_buffer_offset_alignment.max(16),
                storage_alignment: properties.limits.min_storage_buffer_offset_alignment.max(16),
                pool,
                commands: buffers[0],
                fence,
                set_layout,
                layout,
                vertex_shader,
                fragment_shader,
                depth_fragment_shader,
                shade_shader,
                // shading on the CPU instead, to tell the two apart. an
                // integrated GPU does worse at it than the CPU, its draws
                // read each vertex's inputs and uniforms out of storage
                // buffers, a load after another. ZAKURO_GPU_SHADERS=1 has
                // it shade all the same
                shades: crate::backend::renderer_options().map_or_else(|| match (std::env::var_os("ZAKURO_CPU_SHADERS"), std::env::var_os("ZAKURO_GPU_SHADERS")) {
                    (Some(_), _) => false,
                    (None, Some(_)) => true,
                    (None, None) => properties.device_type != vk::PhysicalDeviceType::INTEGRATED_GPU,
                }, |options| options.gpu_shaders.unwrap_or(properties.device_type != vk::PhysicalDeviceType::INTEGRATED_GPU)),
                // interpreting them all instead, to tell the two apart
                translates: crate::backend::renderer_options().map_or_else(|| std::env::var_os("ZAKURO_INTERPRET_SHADERS").is_none(), |options| options.translate_shaders),
                scratch: Vec::new(),
                translated: QuickMap::default(),
                last_translation: None,
                built: HashSet::new(),
                settled: 0,
                modules: HashMap::new(),
                // to draw through the pipeline made for each draw from the
                // first on, as the tests do
                waits: cfg!(test) || crate::backend::renderer_options().map_or_else(|| std::env::var_os("ZAKURO_WAIT_FOR_SHADERS").is_some(), |options| options.wait_for_shaders),
                generic: crate::backend::renderer_options().map_or_else(|| std::env::var_os("ZAKURO_GENERIC_SHADERS").is_some(), |options| options.generic_shaders),
                compiler,
                logic_ops,
                dynamic,
                blend_state,
                logic_op_state,
                vertex_input_state,
                vertex_formats,
                max_vertex_stride,
                max_vertex_offset,
                programs: QuickMap::default(),
                uniforms: Block::default(),
                shading: Block::default(),
                pipelines: QuickMap::default(),
                last_pipeline: None,
                transfer: None,
                fragment_transfer: None,
                depth: None,
                upright: None,
                upright_image: None,
                tone: None,
                samplers: QuickMap::default(),
                max_bias: properties.limits.max_sampler_lod_bias,
                used: 0,
                heap: unmade(),
                heap_used: 0,
                arrays: QuickMap::default(),
                set: Set::default(),
                pushed: [None; BINDINGS],
                readback: None,
                surfaces: Vec::new(),
                textures: QuickMap::default(),
                copies: QuickMap::default(),
                replaced: HashMap::new(),
                movie_images: Vec::new(),
                movie_staging: Vec::new(),
                movie_uploads: Default::default(),
                replaced_bytes: 0,
                // half the GPU's own memory, up to 4 GiB, and a quarter, up
                // to 2, of an integrated one's, which is the computer's
                replaced_budget: {
                    let heaps = &memory_types.memory_heaps[..memory_types.memory_heap_count as usize];
                    let local = heaps.iter().filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|heap| heap.size);
                    let local = local.max().unwrap_or(1 << 30);
                    match properties.device_type {
                        vk::PhysicalDeviceType::INTEGRATED_GPU => (local / 4).min(2 << 30),
                        _ => (local / 2).min(4 << 30),
                    }
                },
                replaced_most: (properties.limits.max_memory_allocation_count / 2).min(4096) as usize,
                replacing: (std::time::Duration::ZERO, 0),
                staged: Vec::new(),
                pooled_uploads: crate::backend::renderer_options().map_or(true, |options| options.pooled_uploads),
                upload_size_budget: crate::backend::renderer_options().map_or(true, |options| options.upload_size_budget),
                threaded_picture_copy: crate::backend::renderer_options().map_or(true, |options| options.threaded_picture_copy),
                image_pool: std::cell::RefCell::new(Vec::new()),
                spare: Vec::new(),
                copying: HashMap::new(),
                deferred: std::collections::HashSet::new(),
                waiting: HashMap::new(),
                replacing_from: 0,
                max_image_size: properties.limits.max_image_dimension2_d,
                tables: None,
                light_hashes: (u64::MAX, [(0, 0); lighting::TABLES]),
                copied_tables: Vec::new(),
                recording: false,
                uploads: false,
                rendering: None,
                pass: Pass::Real,
                twins: false,
                half_bottom: false,
                bottom_draw: false,
                squeezed: Vec::new(),
                held: Vec::new(),
                dead_colors: Vec::new(),
                held_images: Vec::new(),
                tone_images: Vec::new(),
                twin_draws: Vec::new(),
                draw_target: None,
                twin_reads: Vec::new(),
                direct_samples: 0,
                copies_only: false,
                twin_copies: QuickMap::default(),
                twinned_inputs: None,
                batch: 0,
                name,
                scale: 1,
                depth_format,
                blits,
                depth_blits,
                // the queue has to count time for timestamps to mean anything
                timing: (std::env::var_os("ZAKURO_GPU_TIMES").is_some() && timestamps).then(|| Timing {
                        period: properties.limits.timestamp_period as f64,
                        pools: HashMap::new(),
                        current: Work::Other,
                        deferred: None,
                        targets: HashMap::new(),
                        current_target: None,
                        per_target: HashMap::new(),
                        vertices: HashMap::new(),
                        since_pass: None,
                        breaks: HashMap::new(),
                        areas: HashMap::new(),
                        shortcuts: HashMap::new(),
                        lightings: HashMap::new(),
                        totals: [0.0; WORK_NAMES.len()],
                        batches: 0,
                        barriers: 0,
                        renderings: 0,
                        draws: 0,
                        statistics: statistics.then(HashMap::new),
                        counts: [0; 4],
                        waited: [(0.0, 0); 2],
                    }),
                barriers: 0,
                unfenced: true,
                renderings: 0,
                draws: 0,
                pipeline_cache,
                kept_pipelines,
                saves_pipelines,
                _kept_lock: kept_lock,
                filled_whole: Vec::new(),
            };
            let ring_usage = vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC;
            hardware.ring = hardware.buffer(RING_SIZE, ring_usage, false)?;
            for i in 0..hardware.free.len() {
                hardware.free[i].ring = hardware.buffer(RING_SIZE, ring_usage, false)?;
            }
            hardware.heap = hardware.buffer(
                HEAP_SIZE,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::VERTEX_BUFFER,
                false,
            )?;
            log::debug!(
                target: "zakuro_gpu::programs",
                "storage buffers bind up to {} bytes at offsets of {}, the heap's {} and the ring's {} bytes, vertex fetch robust {}",
                properties.limits.max_storage_buffer_range,
                properties.limits.min_storage_buffer_offset_alignment,
                HEAP_SIZE,
                RING_SIZE,
                std::env::var_os("ZAKURO_ROBUST").is_some()
            );
            hardware.begin()?;
            hardware.blank = hardware.image(
                1,
                1,
                COLOR_FORMAT,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            )?;
            // the generic pipelines, while the title starts. a draw that
            // needs one before it is made makes it itself, as before
            if dynamic.blend && !hardware.waits {
                for key in generic_keys(hardware.shades) {
                    let module = hardware.vertex_module(key.vertex);
                    hardware.compiler.send_generic(Job::Compile(key, module));
                }
            }
            if let Some(path) = hardware.kept_pipelines.clone().filter(|_| !hardware.waits) {
                if warms_pipelines() {
                    let keys = read_keys(&keys_path(&path), dynamic);
                    let modules = [hardware.vertex_shader, hardware.shade_shader];
                    let shades = hardware.shades;
                    // an interpreted key is of no use to a run that does not shade
                    let keys = keys.into_iter().filter(|key| shades || key.vertex == VertexStage::Placed).collect();
                    hardware.compiler.warm(keys, |key| Job::Compile(key, if key.vertex == VertexStage::Placed { modules[0] } else { modules[1] }));
                }
                if warms_programs() {
                    let programs = path.parent().and_then(std::path::Path::parent).zip(path.file_stem()).map(|(zakuro, title)| {
                        zakuro.join("programs").join(title).with_extension("bin")
                    });
                    crate::shader::jit::start_title(programs);
                }
            }
            Ok(hardware)
        }
    }

    /// the GPU it draws with.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// whether it runs vertex shaders.
    pub(crate) fn shades(&self) -> bool {
        self.shades
    }

    /// whether a draw would replace rows that another buffer over the same
    /// memory drew and memory lacks, were its triangles placed on the CPU,
    /// where replaces can see them cover its scissor. a draw the GPU shades
    /// has that buffer brought down first, a wait for the GPU.
    pub(super) fn replaces_if_placed(&self, draw: &Draw) -> bool {
        let may = may_replace(draw);
        let drawn_over = |addr: u32, kind: Kind| {
            let len = draw.width * draw.height * kind.bytes();
            self.surfaces.iter().any(|s| {
                let same = s.addr == addr && s.width == draw.width && s.height == draw.height && s.kind == kind;
                !s.retired && !same && s.dirty_overlaps(addr, len)
            })
        };
        (may.color && drawn_over(draw.target, Kind::Color(draw.format)))
            || (may.depth && draw.depth.is_some_and(|(addr, bytes)| drawn_over(addr, Kind::Depth(bytes))))
    }

    /// how many times the console's resolution it draws at.
    pub fn scale(&self) -> u32 {
        self.scale
    }

    /// draws the bottom screen at half the scale, see bottom_scale. turned off, the buffers
    /// drawn so come back to the whole scale.
    pub fn set_half_bottom(&mut self, on: bool) -> Result<(), String> {
        self.half_bottom = on;
        if !on {
            for index in 0..self.surfaces.len() {
                self.unhalve(index)?;
            }
        }
        Ok(())
    }

    /// the scale bottom-screen draws go in at, when not the whole one.
    fn half_scale(&self) -> Option<u32> {
        crate::bottom_scale(self.scale, self.half_bottom)
    }

    /// draws at a multiple of the console's resolution, before anything is
    /// drawn, when the GPU can scale surfaces, and says the one it took.
    pub fn set_scale(&mut self, scale: u32) -> u32 {
        self.materialize_clears();
        if self.surfaces.is_empty() && self.blits {
            // up to 8, and no more than keeps the largest buffers, 1024
            // pixels across, within what the GPU makes
            self.scale = scale.clamp(1, 8).min((self.max_image_size / 1024).max(1));
        }
        self.scale
    }

    /// a host visible buffer, mapped for as long as it lives. one the host
    /// reads back from is cached, reading uncached memory is slow.
    fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, readback: bool) -> Result<Buffer, String> {
        // SAFETY: plain object creation on our device
        unsafe {
            let buffer = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .map_err(vk_error("create a buffer"))?;
            let requirements = self.device.get_buffer_memory_requirements(buffer);
            let visible = vk::MemoryPropertyFlags::HOST_VISIBLE;
            let allocated = if readback {
                self.allocate(requirements, visible | vk::MemoryPropertyFlags::HOST_CACHED)
                    .or_else(|_| self.allocate(requirements, visible | vk::MemoryPropertyFlags::HOST_COHERENT))
            } else {
                self.allocate(requirements, visible | vk::MemoryPropertyFlags::HOST_COHERENT)
            };
            // what was made goes again when a later step fails
            let (memory, flags) = match allocated {
                Ok(allocated) => allocated,
                Err(error) => {
                    self.device.destroy_buffer(buffer, None);
                    return Err(error);
                }
            };
            let mapped = self.device.bind_buffer_memory(buffer, memory, 0).map_err(vk_error("bind buffer memory")).and_then(|()| {
                self.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(vk_error("map memory"))
            });
            let mapped = match mapped {
                Ok(mapped) => mapped as *mut u8,
                Err(error) => {
                    self.device.destroy_buffer(buffer, None);
                    self.device.free_memory(memory, None);
                    return Err(error);
                }
            };
            let incoherent = !flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
            Ok(Buffer { buffer, memory, size, mapped, incoherent })
        }
    }

    /// memory with at least flags, and the flags it really has.
    fn allocate(
        &self,
        requirements: vk::MemoryRequirements,
        flags: vk::MemoryPropertyFlags,
    ) -> Result<(vk::DeviceMemory, vk::MemoryPropertyFlags), String> {
        let types = &self.memory_types.memory_types[..self.memory_types.memory_type_count as usize];
        let index = types
            .iter()
            .enumerate()
            .position(|(i, t)| requirements.memory_type_bits & (1 << i) != 0 && t.property_flags.contains(flags))
            .ok_or("no memory type fits")?;
        // SAFETY: an allocation of a type the device reported
        let memory = unsafe {
            self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default().allocation_size(requirements.size).memory_type_index(index as u32),
                None,
            )
        }
        .map_err(vk_error("allocate memory"))?;
        Ok((memory, types[index].property_flags))
    }

    /// an image in device memory, put in the general layout by the batch
    /// being recorded, which it never leaves.
    fn image(&self, width: u32, height: u32, format: vk::Format, usage: vk::ImageUsageFlags, aspect: vk::ImageAspectFlags) -> Result<Image, String> {
        self.image_levels(width, height, 1, format, usage, aspect)
    }

    /// the same with levels sizes, each half the last.
    fn image_levels(
        &self,
        width: u32,
        height: u32,
        levels: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Result<Image, String> {
        self.image_in(width, height, levels, format, usage, aspect, false)
    }

    /// memory for an image carved from a pooled block, with the offset in
    /// it and whether it is pooled, otherwise memory of its own.
    fn image_memory(&self, requirements: vk::MemoryRequirements) -> Result<(vk::DeviceMemory, u64, bool), String> {
        let flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let types = &self.memory_types.memory_types[..self.memory_types.memory_type_count as usize];
        let index = types.iter().enumerate().position(|(i, t)| requirements.memory_type_bits & (1 << i) != 0 && t.property_flags.contains(flags));
        let (Some(index), true) = (index, requirements.size <= POOL_BLOCK) else {
            return self.allocate(requirements, flags).map(|(memory, _)| (memory, 0, false));
        };
        let mut heap = self.image_pool.borrow_mut();
        for block in heap.iter_mut().filter(|block| block.kind == index as u32) {
            if let Some(at) = carve(&mut block.free, requirements.size, requirements.alignment) {
                return Ok((block.memory, at, true));
            }
        }
        // SAFETY: an allocation of a type the device reported
        let made = unsafe {
            self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(POOL_BLOCK).memory_type_index(index as u32), None)
        };
        let Ok(memory) = made else {
            drop(heap);
            return self.allocate(requirements, flags).map(|(memory, _)| (memory, 0, false));
        };
        MADE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut block = HeapBlock { memory, kind: index as u32, size: POOL_BLOCK, free: vec![(0, POOL_BLOCK)] };
        let at = carve(&mut block.free, requirements.size, requirements.alignment).unwrap_or(0);
        heap.push(block);
        Ok((memory, at, true))
    }

    /// gives pooled memory back, and a block wholly free goes unless it is
    /// the only one. ponytail: that one stays, 64 MB held for good.
    fn pool_free(&self, memory: vk::DeviceMemory, at: u64, size: u64) {
        let mut heap = self.image_pool.borrow_mut();
        let Some(index) = heap.iter().position(|block| block.memory == memory) else { return };
        uncarve(&mut heap[index].free, at, size);
        if heap.len() > 1 && heap[index].free == [(0, heap[index].size)] {
            // SAFETY: nothing is carved from it, and the GPU is done with what was
            unsafe { self.device.free_memory(memory, None) };
            heap.remove(index);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn image_in(
        &self,
        width: u32,
        height: u32,
        levels: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
        pooled: bool,
    ) -> Result<Image, String> {
        MADE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: plain object creation on our device, and a barrier into
        // the command buffer being recorded
        unsafe {
            let image = self
                .device
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(vk::Extent3D { width, height, depth: 1 })
                        .mip_levels(levels)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::OPTIMAL)
                        .usage(usage)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )
                .map_err(vk_error("create an image"))?;
            let requirements = self.device.get_image_memory_requirements(image);
            // what was made goes again when a later step fails
            let made = if pooled {
                self.image_memory(requirements)
            } else {
                self.allocate(requirements, vk::MemoryPropertyFlags::DEVICE_LOCAL).map(|(memory, _)| (memory, 0, false))
            };
            let (memory, at, carved) = match made {
                Ok(made) => made,
                Err(error) => {
                    self.device.destroy_image(image, None);
                    return Err(error);
                }
            };
            let pooled = carved.then_some((at, requirements.size));
            let range = vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(levels).layer_count(1);
            let make_view = |aspect: vk::ImageAspectFlags| {
                self.device
                    .create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_2D)
                            .format(format)
                            .subresource_range(range.aspect_mask(aspect)),
                        None,
                    )
                    .map_err(vk_error("create an image view"))
            };
            let views = self.device.bind_image_memory(image, memory, at).map_err(vk_error("bind image memory")).and_then(|()| {
                let view = make_view(aspect)?;
                // a sampled view has one aspect, a depth and stencil image has a view of each
                let both = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
                if aspect != both || !usage.contains(vk::ImageUsageFlags::SAMPLED) {
                    return Ok((view, None));
                }
                let depth = make_view(vk::ImageAspectFlags::DEPTH).inspect_err(|_| self.device.destroy_image_view(view, None))?;
                let stencil = make_view(vk::ImageAspectFlags::STENCIL).inspect_err(|_| {
                    self.device.destroy_image_view(view, None);
                    self.device.destroy_image_view(depth, None);
                })?;
                Ok((view, Some([depth, stencil])))
            });
            let (view, aspect_views) = match views {
                Ok(views) => views,
                Err(error) => {
                    self.device.destroy_image(image, None);
                    match pooled {
                        Some((at, size)) => self.pool_free(memory, at, size),
                        None => self.device.free_memory(memory, None),
                    }
                    return Err(error);
                }
            };
            let barrier = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(image)
                .subresource_range(range)];
            debug_assert!(self.rendering.is_none(), "an image made inside a rendering, where its layout barrier is not allowed");
            self.device.cmd_pipeline_barrier2(self.commands, &vk::DependencyInfo::default().image_memory_barriers(&barrier));
            Ok(Image { image, memory, view, aspect_views, pooled, usage })
        }
    }

    fn destroy_image(&self, image: &Image) {
        // SAFETY: only called once the GPU is done with the image
        unsafe {
            self.device.destroy_image_view(image.view, None);
            for &view in image.aspect_views.iter().flatten() {
                self.device.destroy_image_view(view, None);
            }
            self.device.destroy_image(image.image, None);
            match image.pooled {
                Some((at, size)) => self.pool_free(image.memory, at, size),
                None => self.device.free_memory(image.memory, None),
            }
        }
    }

    fn begin(&mut self) -> Result<(), String> {
        if !self.recording {
            // SAFETY: the command buffer is not in use, the last batch was
            // waited for
            unsafe {
                self.device
                    .begin_command_buffer(
                        self.commands,
                        &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(vk_error("begin a command buffer"))?;
            }
            self.recording = true;
            self.set = Set::default();
            self.pushed = [None; BINDINGS];
            self.start_timing()?;
            // the batch before may still be running
            self.unfenced = true;
            self.barrier();
        }
        Ok(())
    }

    /// stamps the start of a batch, when its time is being measured.
    fn start_timing(&mut self) -> Result<(), String> {
        let commands = self.commands;
        let Some(timing) = &mut self.timing else { return Ok(()) };
        let pool = match timing.pools.get_mut(&commands) {
            Some((pool, marks)) => {
                marks.clear();
                *pool
            }
            None => {
                let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(TIMESTAMPS);
                // SAFETY: a pool of ours, made once per command buffer
                let pool = unsafe { self.device.create_query_pool(&info, None) }.map_err(vk_error("create a query pool"))?;
                timing.pools.insert(commands, (pool, Vec::new()));
                pool
            }
        };
        timing.current = Work::Other;
        timing.deferred = None;
        // SAFETY: recording, outside rendering
        unsafe {
            self.device.cmd_reset_query_pool(commands, pool, 0, TIMESTAMPS);
            self.device.cmd_write_timestamp2(commands, vk::PipelineStageFlags2::ALL_COMMANDS, pool, 0);
        }
        if let Some(statistics) = &mut timing.statistics {
            let pool = match statistics.get(&commands) {
                Some(&pool) => pool,
                None => {
                    let info = vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::PIPELINE_STATISTICS)
                        .query_count(1)
                        .pipeline_statistics(STATISTICS);
                    // SAFETY: a pool of ours, made once per command buffer
                    let pool = unsafe { self.device.create_query_pool(&info, None) }.map_err(vk_error("create a query pool"))?;
                    statistics.insert(commands, pool);
                    pool
                }
            };
            // SAFETY: recording, outside rendering, ended before submitting
            unsafe {
                self.device.cmd_reset_query_pool(commands, pool, 0, 1);
                self.device.cmd_begin_query(commands, pool, 0, vk::QueryControlFlags::empty());
            }
        }
        Ok(())
    }

    /// the GPU starts on another kind of work, the time since the last
    /// stamp goes to the kind before. ended stamps the end of the batch.
    fn mark(&mut self, work: Work, ended: bool) {
        let commands = self.commands;
        let open = self.rendering.is_some();
        let Some(timing) = &mut self.timing else { return };
        if open && !ended && work != Work::Draw {
            timing.deferred = Some(work);
            return;
        }
        timing.deferred = None;
        if !self.recording || (timing.current == work && !ended) {
            return;
        }
        if let Some((pool, marks)) = timing.pools.get_mut(&commands) {
            if (marks.len() as u32) + 1 < TIMESTAMPS {
                // SAFETY: recording, the query was reset when the batch began
                unsafe { self.device.cmd_write_timestamp2(commands, vk::PipelineStageFlags2::ALL_COMMANDS, *pool, marks.len() as u32 + 1) };
                marks.push(timing.current);
                timing.targets.entry(commands).or_default().push(timing.current_target);
            }
        }
        if work != Work::Draw {
            timing.since_pass = Some(work);
        }
        timing.current = work;
        timing.current_target = None;
    }

    /// starts a timed segment of draws into a render pass target, for the per-target times.
    fn mark_pass(&mut self, color: usize, depth: bool) {
        if self.timing.is_none() {
            return;
        }
        self.mark(Work::Draw, true);
        let s = &self.surfaces[color];
        let target = (s.addr, s.width, s.height, depth);
        if let Some(timing) = &mut self.timing {
            timing.current_target = Some(target);
            timing.per_target.entry(target).or_default().1 += 1;
            let reason = timing.since_pass.take().unwrap_or(Work::Draw);
            *timing.breaks.entry((target, reason)).or_default() += 1;
        }
    }

    /// adds up a finished batch's times, and logs them every so many.
    fn add_times(&mut self, commands: vk::CommandBuffer) -> Result<(), String> {
        let barriers = std::mem::take(&mut self.barriers);
        let renderings = std::mem::take(&mut self.renderings);
        let draws = std::mem::take(&mut self.draws);
        let surface_count = self.surfaces.len();
        let Some(timing) = &mut self.timing else { return Ok(()) };
        let Some((pool, marks)) = timing.pools.get_mut(&commands) else { return Ok(()) };
        if !marks.is_empty() {
            let mut stamps = vec![0u64; marks.len() + 1];
            // SAFETY: the batch finished, its fence was waited for
            unsafe {
                self.device
                    .get_query_pool_results(*pool, 0, &mut stamps, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
                    .map_err(vk_error("read timestamps"))?;
            }
            let targets = timing.targets.remove(&commands).unwrap_or_default();
            for (i, &work) in marks.iter().enumerate() {
                let ms = stamps[i + 1].wrapping_sub(stamps[i]) as f64 * timing.period / 1e6;
                timing.totals[work as usize] += ms;
                if let Some(Some(target)) = targets.get(i) {
                    timing.per_target.entry(*target).or_default().0 += ms;
                }
            }
            marks.clear();
        }
        if let Some(&pool) = timing.statistics.as_ref().and_then(|statistics| statistics.get(&commands)) {
            let mut values = [[0u64; 4]];
            // SAFETY: the batch finished, its fence was waited for
            unsafe {
                self.device
                    .get_query_pool_results(pool, 0, &mut values, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
                    .map_err(vk_error("read pipeline statistics"))?;
            }
            for (count, value) in timing.counts.iter_mut().zip(values[0]) {
                *count += value;
            }
        }
        timing.barriers += barriers;
        timing.renderings += renderings;
        timing.draws += draws;
        timing.batches += 1;
        if timing.batches == TIMED_BATCHES {
            let total: f64 = timing.totals.iter().sum();
            let parts: Vec<String> = WORK_NAMES
                .iter()
                .zip(timing.totals)
                .filter(|&(_, ms)| ms > 0.0)
                .map(|(name, ms)| format!("{name} {ms:.1}"))
                .collect();
            let shaded = match timing.statistics {
                Some(_) => {
                    let millions = timing.counts.map(|count| count as f64 / 1e6);
                    format!(
                        ", shaded {:.2}M vertices, {:.2}M primitives, {:.2}M fragments, {:.2}M compute",
                        millions[0], millions[1], millions[2], millions[3]
                    )
                }
                None => String::new(),
            };
            let [(room, rooms), (done, dones)] = timing.waited;
            let surfaces = surface_count;
            log::info!(
                target: "zakuro_gpu::times",
                "GPU over {TIMED_BATCHES} batches: {total:.1} ms, {}, {} barriers, {} render passes, {} draws{shaded}, \
                 the host waited {room:.1} ms for room {rooms} times and {done:.1} ms for work done {dones} times, \
                 twins: {} render passes, {} draws, transfers (count/Mpixels): {}, texture copies partial/own target/whole/sampled directly: {:?},                  images made {}, memory blocks allocated {}, surfaces made {} twins made {} copies made {}, surfaces {},                  fills cleared alone {}/{:.0}M, as renderings began {}/{:.0}M, GPU-shaded draws translated/interpreted/interpreted in place/generic {:?}",
                parts.join(", "),
                timing.barriers,
                timing.renderings,
                timing.draws,
                TWIN_RENDERINGS[0].swap(0, std::sync::atomic::Ordering::Relaxed),
                TWIN_RENDERINGS[1].swap(0, std::sync::atomic::Ordering::Relaxed),
                ["display", "display_twin", "texture", "texture_twin", "texture_rgba8"]
                    .iter()
                    .zip(&TRANSFERS)
                    .map(|(name, [count, pixels])| {
                        let (count, pixels) = (count.swap(0, std::sync::atomic::Ordering::Relaxed), pixels.swap(0, std::sync::atomic::Ordering::Relaxed));
                        format!("{name} {count}/{:.0}", pixels as f64 / 1e6)
                    })
                    .collect::<Vec<_>>()
                    .join(" "),
                COPY_KINDS.each_ref().map(|count| count.swap(0, std::sync::atomic::Ordering::Relaxed)),
                MADE[0].swap(0, std::sync::atomic::Ordering::Relaxed),
                MADE[1].swap(0, std::sync::atomic::Ordering::Relaxed),
                MADE[2].swap(0, std::sync::atomic::Ordering::Relaxed),
                MADE[3].swap(0, std::sync::atomic::Ordering::Relaxed),
                MADE[4].swap(0, std::sync::atomic::Ordering::Relaxed),
                surfaces,
                CLEARS[0][0].swap(0, std::sync::atomic::Ordering::Relaxed),
                CLEARS[0][1].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6,
                CLEARS[1][0].swap(0, std::sync::atomic::Ordering::Relaxed),
                CLEARS[1][1].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6,
                SHADE_PATHS.each_ref().map(|count| count.swap(0, std::sync::atomic::Ordering::Relaxed)),
            );
            timing.waited = [(0.0, 0); 2];
            let mut targets: Vec<(PassTarget, (f64, u32, u32))> = timing.per_target.drain().collect();
            targets.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
            let top: Vec<String> = targets
                .iter()
                .take(8)
                .map(|(target, (ms, passes, draws))| {
                    let (addr, width, height, depth) = target;
                    let vertices = timing.vertices.get(target).copied().unwrap_or(0) as f64 / 1e6;
                    let mut reasons: Vec<(String, u32)> = timing
                        .breaks
                        .iter()
                        .filter(|((t, _), _)| t == target)
                        .map(|((_, work), n)| (WORK_NAMES[*work as usize].to_owned(), *n))
                        .collect();
                    reasons.sort_by(|a, b| b.1.cmp(&a.1));
                    let reasons: Vec<String> = reasons.iter().map(|(name, n)| format!("{name} {n}")).collect();
                    format!(
                        "0x{addr:08X} {width}x{height}{} {ms:.1} ms {passes} passes {draws} draws {vertices:.2}M vertices asked, after [{}]",
                        if *depth { "+depth" } else { "" },
                        reasons.join(", ")
                    )
                })
                .collect();
            timing.vertices.clear();
            timing.breaks.clear();
            let mut areas: Vec<_> = timing.areas.drain().collect();
            areas.sort_by(|a, b| b.1 .2.total_cmp(&a.1 .2));
            let classes: Vec<String> = areas
                .iter()
                .take(8)
                .map(|((alpha, blend, textures, lighting), (draws, triangles, area))| {
                    format!(
                        "{}{}tex 0x{textures:X}{} {draws} draws {:.2}M tris {:.1}M px",
                        if *alpha { "alpha " } else { "" },
                        if *blend { "blend " } else { "" },
                        if *lighting { " lit" } else { "" },
                        *triangles as f64 / 1e6,
                        area / 1e6
                    )
                })
                .collect();
            let _ = classes;
            let mut lightings: Vec<_> = timing.lightings.drain().collect();
            lightings.sort_by(|a, b| b.1.cmp(&a.1));
            for (summary, draws) in lightings.iter().take(4) {
                log::info!(target: "zakuro_gpu::times", "lit draws: {draws} {summary}");
            }
            let mut shortcuts: Vec<_> = timing.shortcuts.drain().collect();
            shortcuts.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
            for ((alpha, lighting, early, reads, textures), (draws, sample)) in shortcuts.iter().take(6) {
                log::info!(
                    target: "zakuro_gpu::times",
                    "draws by class: {draws} alpha_test={alpha} lighting={lighting} early_alpha={early} reads_lighting={reads} tex=0x{textures:X} sources={:08X?} operands={:08X?} combiners={:08X?}",
                    &sample[..6], &sample[6..12], &sample[12..18]
                );
            }
            log::info!(target: "zakuro_gpu::times", "GPU draw time by target over {TIMED_BATCHES} batches: {}", top.join("; "));
            timing.totals = [0.0; WORK_NAMES.len()];
            timing.batches = 0;
            timing.barriers = 0;
            timing.renderings = 0;
            timing.draws = 0;
            timing.counts = [0; 4];
        }
        Ok(())
    }

    /// makes everything recorded so far visible to everything after it,
    /// unless nothing was recorded since the last time.
    fn barrier(&mut self) {
        if !std::mem::take(&mut self.unfenced) {
            return;
        }
        let barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        self.barriers += 1;
        // what it takes is timed on its own, then the work before goes on
        let work = self.timing.as_ref().map(|timing| timing.current);
        self.mark(Work::Barrier, false);
        // SAFETY: recording is on whenever this is called
        unsafe { self.device.cmd_pipeline_barrier2(self.commands, &vk::DependencyInfo::default().memory_barriers(&barrier)) };
        if let Some(work) = work {
            self.mark(work, false);
        }
    }

    /// ends the rendering, and draws what waits to go into twins, before
    /// anything else reads or writes them.
    fn end_rendering(&mut self) {
        let deferred = self.timing.as_mut().and_then(|timing| timing.deferred.take());
        if self.rendering.take().is_some() {
            // SAFETY: rendering was begun in this command buffer
            unsafe { self.device.cmd_end_rendering(self.commands) };
        }
        if !self.twin_draws.is_empty() {
            self.draw_twins();
        }
        if let Some(work) = deferred {
            self.mark(work, false);
        }
    }

    /// records the draws waiting to go into twins, each run of them into
    /// the same buffers in a rendering of its own. what they read was made
    /// before the rendering they follow, behind its barrier, and nothing
    /// else wrote the twins since.
    fn draw_twins(&mut self) {
        self.mark(Work::TwinDraw, false);
        let draws = std::mem::take(&mut self.twin_draws);
        self.twin_reads.clear();
        let mut into = None;
        for recorded in &draws {
            let buffers = (recorded.color, recorded.depth);
            if into != Some(buffers) {
                if into.take().is_some() {
                    // SAFETY: begun below in this command buffer
                    unsafe { self.device.cmd_end_rendering(self.commands) };
                    self.unfenced = true;
                    self.barrier();
                }
                let twin = |index: usize| self.surfaces[index].twin.as_ref().map(|twin| twin.view);
                let Some(color) = twin(recorded.color) else { continue };
                let depth = match recorded.depth {
                    Some(index) => match twin(index) {
                        Some(view) => Some(view),
                        None => continue,
                    },
                    None => None,
                };
                self.begin_rendering_into(recorded.color, color, depth, self.scale);
                TWIN_RENDERINGS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                into = Some(buffers);
            }
            TWIN_RENDERINGS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.record(recorded);
        }
        if into.is_some() {
            // SAFETY: begun above in this command buffer
            unsafe { self.device.cmd_end_rendering(self.commands) };
        }
        self.unfenced = true;
        self.twin_draws = draws;
        self.twin_draws.clear();
    }

    /// room for size bytes in the ring, where it starts.
    fn stage(&mut self, size: u64, align: u64) -> Result<u64, String> {
        let offset = self.used.next_multiple_of(align);
        if offset + size > self.ring.size {
            return Err(format!("a draw needs {size} more bytes than a batch has"));
        }
        self.used = offset + size;
        Ok(offset)
    }

    /// where the batch holds a block's words, staged here unless they are
    /// the words of the last block of its kind, which draws in a row mostly
    /// share, the GPU reading those again. the ring is memory the CPU
    /// writes past its caches, slower than gathering the words and
    /// comparing them, and it takes a run of whole lines best, so the words
    /// go in at once.
    fn stage_block(&mut self, block: &mut Block, size: u64, align: u64) -> Result<u64, String> {
        debug_assert_eq!(block.words.len() as u64 * 4, size);
        if let Some(at) = block.staged() {
            return Ok(at);
        }
        let offset = self.stage(size, align)?;
        for (out, word) in self.ring(offset, size).as_chunks_mut::<4>().0.iter_mut().zip(&block.words) {
            *out = word.to_le_bytes();
        }
        block.staged_at(offset);
        Ok(offset)
    }

    fn ring(&mut self, offset: u64, size: u64) -> &mut [u8] {
        // SAFETY: the ring is mapped for its whole size and stage kept the
        // range inside it, the GPU is not reading it while this batch is
        // being recorded
        unsafe { std::slice::from_raw_parts_mut(self.ring.mapped.add(offset as usize), size as usize) }
    }

    /// the surface for a guest buffer, matching guest memory.
    fn surface<M: GpuMemory>(
        &mut self,
        memory: &mut M,
        addr: u32,
        size: (u32, u32),
        kind: Kind,
        tiled: bool,
    ) -> Result<usize, String> {
        self.surface_rows(memory, addr, size, kind, tiled, None, false, false)
    }

    /// the surface for a guest buffer, matching guest memory over the rows
    /// of memory given, or all of them.
    /// clears rows of memory of a surface to one pixel, on the GPU.
    fn clear_rows(&mut self, index: usize, rows: (u32, u32), pixel: &[u8]) -> Result<(), String> {
        // rows of the whole image, the rest of a halved one brought back first
        self.unhalve(index)?;
        self.materialize_clears();
        self.begin()?;
        self.mark(Work::Clear, false);
        self.end_rendering();
        self.barrier();
        self.clear_rows_of(index, self.surface_view(index, false), rows, pixel);
        // and in between, where it has a twin
        if self.surfaces[index].twinned {
            self.clear_rows_of(index, self.surface_view(index, true), rows, pixel);
        }
        self.uploads = true;
        Ok(())
    }

    /// records clearing rows of a surface's image or its twin's.
    fn clear_rows_of(&mut self, index: usize, view: vk::ImageView, rows: (u32, u32), pixel: &[u8]) {
        let width = self.surfaces[index].width;
        self.clear_rects_of(index, view, &[(0, rows.0, width, rows.1 - rows.0)], pixel);
    }

    /// records clearing rectangles of a surface's image or its twin's, each a column, a row
    /// of memory, a width and a number of rows, in the surface's pixels.
    fn clear_rects_of(&mut self, index: usize, view: vk::ImageView, rects: &[(u32, u32, u32, u32)], pixel: &[u8]) {
        let surface = &self.surfaces[index];
        let (width, height, kind) = (surface.width, surface.height, surface.kind);
        let scale = self.scale;
        self.renderings += 1;
        let attachment = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: width * scale, height: height * scale } };
        let info = vk::RenderingInfo::default().render_area(area).layer_count(1);
        let value = PendingClear::new(kind, pixel).value();
        let (info, aspect) = match kind {
            Kind::Color(_) => (info.color_attachments(&attachment), vk::ImageAspectFlags::COLOR),
            Kind::Depth(_) => (info.depth_attachment(&attachment[0]).stencil_attachment(&attachment[0]), vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL),
        };
        let clear = vk::ClearAttachment::default().aspect_mask(aspect).color_attachment(0).clear_value(value);
        // rows of memory run down from the window's top, which is the
        // image's last row
        let rect: Vec<vk::ClearRect> = rects
            .iter()
            .map(|&(x, row, columns, rows)| {
                vk::ClearRect::default()
                    .rect(vk::Rect2D {
                        offset: vk::Offset2D { x: (x * scale) as i32, y: ((height - row - rows) * scale) as i32 },
                        extent: vk::Extent2D { width: columns * scale, height: rows * scale },
                    })
                    .layer_count(1)
            })
            .collect();
        // SAFETY: recording, outside rendering, on an image in the general
        // layout made to be rendered into, the rectangle inside it
        unsafe {
            self.unfenced = true;
            self.device.cmd_begin_rendering(self.commands, &info);
            self.device.cmd_clear_attachments(self.commands, &[clear], &rect);
            self.device.cmd_end_rendering(self.commands);
        }
    }

    /// the height of the tallest surface of a kind at an address and width,
    /// at least height, the one a draw of that height goes into.
    fn taller(&self, addr: u32, kind: Kind, width: u32, height: u32) -> u32 {
        self.surfaces
            .iter()
            .filter(|s| !s.retired && s.addr == addr && s.kind == kind && s.tiled && s.width == width)
            .map(|s| s.height)
            .fold(height, u32::max)
    }

    /// a new surface for a guest buffer, matching nothing yet.
    fn new_surface(&mut self, addr: u32, (width, height): (u32, u32), kind: Kind, tiled: bool) -> Result<usize, String> {
        MADE[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        log::debug!(target: "zakuro_gpu::surfaces", "new surface 0x{addr:08X} {width}x{height} {kind:?} tiled={tiled}, {} in all", self.surfaces.len() + 1);
        let (format, usage, aspect) = surface_image(kind, self.depth_format);
        // the images' layout barriers can't be recorded inside a rendering
        self.end_rendering();
        let image = self.image(width * self.scale, height * self.scale, format, usage, aspect)?;
        let native = match self.scale {
            1 => None,
            // scaled on the CPU on its way to and from memory
            _ if matches!(kind, Kind::Depth(_)) && !self.depth_blits => None,
            _ => {
                let usage = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
                Some(self.image(width, height, format, usage, aspect)?)
            }
        };
        self.uploads = true;
        self.surfaces.push(Surface {
            pending_clear: [None; 2],
            image,
            addr,
            width,
            height,
            kind,
            tiled,
            shadow: Vec::new(),
            pixel: None,
            watch: None,
            checked: false,
            dirty: None,
            guarded: None,
            write_guarded: None,
            cleared: None,
            stale: None,
            capture: None,
            native,
            screen: None,
            upright: None,
            generation: 0,
            twin: None,
            twinned: false,
            half: None,
            halved: false,
            twin_generation: 0,
            twin_upright: None,
            shot: None,
            twin_shot: None,
            retired: false,
            captures_unread: 0,
            uncaptured: false,
            asked: self.batch,
        });
        Ok(self.surfaces.len() - 1)
    }

    // the buffer's own description, the rows used and whether the draw
    // replaces them, which the lookups in draw pass apart for color and depth
    #[allow(clippy::too_many_arguments)]
    fn surface_rows<M: GpuMemory>(
        &mut self,
        memory: &mut M,
        addr: u32,
        (width, height): (u32, u32),
        kind: Kind,
        tiled: bool,
        rows: Option<(u32, u32)>,
        replaced: bool,
        // a draw or transfer that takes a halved surface as it is, see halve_for_draw;
        // anything else brings it back first
        keeps_half: bool,
    ) -> Result<usize, String> {
        let index = match self
            .surfaces
            .iter()
            .position(|s| !s.retired && s.addr == addr && s.width == width && s.height == height && s.kind == kind && s.tiled == tiled)
        {
            Some(index) => index,
            None => self.new_surface(addr, (width, height), kind, tiled)?,
        };
        if !keeps_half {
            self.unhalve(index)?;
        }
        if self.surfaces[index].checked {
            return Ok(index);
        }
        // what another surface over the same memory drew has to reach guest
        // memory before this one reads it, where this one is used
        let size = self.surfaces[index].size();
        let row = self.surfaces[index].row_bytes();
        let (from, to) = rows.map_or((addr, size), |(start, end)| (addr + start * row, (end - start) * row));
        let mut others: Vec<usize> = (0..self.surfaces.len())
            .filter(|&i| i != index && self.surfaces[i].dirty_overlaps(from, to))
            .collect();
        if matches!(kind, Kind::Depth(_)) && self.dead_colors.contains(&addr) {
            // the title clears this depth buffer over a color buffer it has shown already
            others.retain(|&i| !(matches!(self.surfaces[i].kind, Kind::Color(_)) && self.surfaces[i].supersede(from, to)));
        }
        if replaced {
            // the draw about to go into these rows replaces what they hold,
            // so what the others drew there is gone as a fill would leave
            // it, and needs no trip through memory, which waits for the GPU.
            // Echoes draws its scene into buffers twice as wide as the
            // screens and copies it down over the same memory every frame
            others.retain(|&i| !self.surfaces[i].supersede(from, to));
            if rows.is_some_and(|(start, end)| start == 0 && end == self.surfaces[index].height) {
                // and what this one drew before, and what memory has newer
                // than it, the padding columns keeping whichever the image
                // holds
                let surface = &mut self.surfaces[index];
                surface.dirty = None;
                surface.stale = None;
                surface.guarded = None;
                surface.write_guarded = None;
                surface.cleared = None;
            }
        }
        // the others whose tiles go into this one after memory is taken again, see retile_plan
        let mut retiled: Vec<usize> = Vec::new();
        if !others.is_empty() {
            // their rows come into this one's whole image, from theirs
            for &surface in others.iter().chain([&index]) {
                self.unhalve(surface)?;
            }
            self.begin()?;
            others.retain(|&other| {
                if self.surfaces[other].width == self.surfaces[index].width {
                    return !self.copy_held_rows(other, index);
                }
                // at another width its tiles go in after this one's memory is taken
                if self.retile_plan(other, index).is_some() {
                    retiled.push(other);
                    return false;
                }
                true
            });
        }
        if !others.is_empty() {
            self.log_write_back(format_args!("{}x{} {kind:?} at 0x{addr:08X} rows {rows:?}", width, height), &others);
            let t = std::time::Instant::now();
            let done = self.write_back(memory, others);
            note_caller(Caller::Rows, t);
            done?;
            self.begin()?;
        }
        // into the last lookup's buffer, a surface's worth of bytes allocated
        // for each costs more than reading them. compared in place where
        // memory is in one piece, most lookups find nothing changed
        let mut bytes = std::mem::take(&mut self.scratch);
        let whole = 0..size as usize;
        // bytes a fill wrote can hold what the shadow does, and still be
        // newer than the image
        let stale = self.surfaces[index].stale.is_some();
        // and none at all where nothing wrote over them since memory last
        // held what the shadow does, a frame's buffers are megabytes
        let unchanged = !stale && self.surfaces[index].watch.is_some_and(|watch| memory.unchanged(addr, size, watch));
        let same = unchanged
            || (!stale && memory.slice(addr, size as usize).is_some_and(|now| self.surfaces[index].shadows(whole.clone(), now)));
        if !same {
            bytes.resize(size as usize, 0);
            memory.read(addr, &mut bytes);
        }
        if !same && (stale || !self.surfaces[index].shadows(whole, &bytes)) {
            let mut retaken = false;
            if self.surfaces[index].drawn_is_superseded() {
                // a fill wrote over all that the GPU drew, memory has the newest, and the
                // GPU has nothing to wait for to bring it down
                self.surfaces[index].forget_superseded();
            } else if self.surfaces[index].dirty.is_some() {
                retaken = self.retake_undrawn_rows(index, &bytes)?;
                if !retaken {
                    // memory changed beside rows the GPU drew and it lacks, which
                    // an upload alone would lose. they come down first, along
                    // with what changed
                    self.log_write_back(format_args!("memory changed under 0x{addr:08X}, which"), &[index]);
                    let t = std::time::Instant::now();
                    let done = self.write_back(memory, vec![index]);
                    note_caller(Caller::Rows, t);
                    done?;
                    self.begin()?;
                    memory.read(addr, &mut bytes);
                }
            }
            if !retaken {
                // memory's bytes replace the whole buffer, its half-scale picture too
                self.surfaces[index].halved = false;
                self.upload(index, &bytes)?;
            }
            self.surfaces[index].keep(&bytes);
        }
        for other in retiled {
            if self.copy_retiled_tiles(other, index) {
                continue;
            }
            // the plan did not hold once memory was taken again: it comes down the old way
            self.log_write_back(format_args!("retile into 0x{addr:08X} fell back, which"), &[other]);
            self.write_back(memory, vec![other])?;
            self.begin()?;
            bytes.resize(size as usize, 0);
            memory.read(addr, &mut bytes);
            self.surfaces[index].halved = false;
            self.upload(index, &bytes)?;
            self.surfaces[index].keep(&bytes);
        }
        self.scratch = bytes;
        if !unchanged {
            // memory holds what the shadow does now, until something writes
            // over it
            self.surfaces[index].watch = memory.watch(addr, size);
        }
        self.surfaces[index].checked = true;
        Ok(index)
    }

    /// a depth buffer the GPU drew rows of, whose memory changed only over rows it did not draw
    /// (another buffer over the same memory wrote them), takes those rows from memory and keeps
    /// what it drew where it is, instead of coming down whole and going back up. false when it
    /// has to be done the old way. Smash 3DS cuts from the match to the winner with a color buffer
    /// over the start of the depth buffer, redrawn every frame.
    fn retake_undrawn_rows(&mut self, index: usize, bytes: &[u8]) -> Result<bool, String> {
        let s = &self.surfaces[index];
        let (Some((from, to)), Kind::Depth(_)) = (s.dirty, s.kind) else { return Ok(false) };
        // an image at the console's resolution is taken whole (see upload_rows), the others hold
        // bytes the shadow does not, or are not where the rows are
        if s.native.is_some() || s.halved || s.twinned || !s.tiled || s.stale.is_some() {
            return Ok(false);
        }
        let row = s.row_bytes() as usize;
        let drawn = from as usize * row..to as usize * row;
        if !s.shadows(drawn.clone(), &bytes[drawn]) {
            return Ok(false);
        }
        let height = s.height;
        for rows in [(0, from), (to, height)].into_iter().filter(|(start, end)| start < end) {
            self.upload_rows(index, bytes, rows)?;
        }
        // memory is the image's again over the rows it took, which a fill cleared or another buffer drew
        self.surfaces[index].cleared = None;
        Ok(true)
    }

    /// the GPU drew rows of a surface, which other surfaces over the same
    /// memory hold older, the next use of one looks at memory again, after
    /// what this one drew is written back. the other buffer of the same draw
    /// is left alone, titles pack color and depth next to each other.
    fn overdrawn(&mut self, index: usize, (start, end): (u32, u32), pair: Option<usize>) {
        let s = &self.surfaces[index];
        let row = s.row_bytes();
        // whole rows of tiles, as a draw changes tiled memory
        let (start, end) = (start / 8 * 8, end.div_ceil(8).saturating_mul(8).min(s.height));
        let (addr, len) = (s.addr + start * row, end.saturating_sub(start) * row);
        for i in 0..self.surfaces.len() {
            if i != index && Some(i) != pair && self.surfaces[i].overlaps(addr, len) {
                self.surfaces[i].checked = false;
            }
        }
    }

    /// starts the next emulated refresh's texture upload budget.
    pub(crate) fn refresh_done(&mut self) {
        self.replacing = (std::time::Duration::ZERO, 0);
    }

    /// whether draws go into twins.
    pub(crate) fn twins(&self) -> bool {
        self.twins
    }

    /// draws pictures in between into twins of the surfaces from now on,
    /// for frame interpolation, or stops, the twins no longer different.
    /// the buffers drawn at half the scale across from now on, see squeezed. set before the
    /// title draws into them, a buffer drawn already keeps what it holds as it was drawn.
    pub(crate) fn set_squeezed(&mut self, buffers: Vec<(u32, u32)>) {
        self.squeezed = buffers;
    }

    /// whether a surface is drawn at half the scale across, see squeezed.
    fn squeezed(&self, index: usize) -> bool {
        let s = &self.surfaces[index];
        self.scale > 1 && self.squeezed.contains(&(s.addr, s.width))
    }

    /// the columns of a surface's scaled image its pixels take, all of them but where it is
    /// squeezed, the left half.
    fn columns(&self, index: usize) -> u32 {
        let columns = self.surfaces[index].width * self.scale;
        if self.squeezed(index) { columns / 2 } else { columns }
    }

    pub(crate) fn set_twins(&mut self, twins: bool) {
        // fills waiting on the surfaces keep waiting
        if !twins {
            // what waits for them goes first, it may draw into them
            if self.recording {
                self.end_rendering();
            }
            self.twin_draws.clear();
            self.twin_reads.clear();
            for surface in &mut self.surfaces {
                surface.untwin();
                // a twin no longer different is made again from the surface (make_twin)
                surface.pending_clear[1] = None;
            }
        }
        self.twins = twins;
    }

    /// whether a texture is rows of a surface with a twin.
    fn reads_twin(&self, texture: &DrawnTexture) -> bool {
        self.texture_source(texture).is_some_and(|(index, _)| self.surfaces[index].twinned)
    }

    /// whether a draw goes into the half-scale images of its buffers, the bottom screen drawn
    /// at half the scale (see bottom_scale). lib.rs tells a draw into the buffer the bottom
    /// screen is transferred from (bottom_draw), and such a draw goes there once a clear waits
    /// on its buffers, the half images starting from the clear with nothing to convert. any
    /// other draw into them brings them back first. twins and squeezed buffers stay whole.
    fn halve_for_draw(&mut self, color: usize, depth: Option<usize>) -> Result<bool, String> {
        let starts = |s: &Surface| s.halved || s.pending_clear[0].is_some();
        let halves = self.bottom_draw
            && self.half_scale().is_some()
            && !self.twins
            && !self.squeezed(color)
            && starts(&self.surfaces[color])
            // brought back by a blit, which a depth format may not take
            && depth.is_none_or(|depth| self.depth_blits && starts(&self.surfaces[depth]));
        for index in std::iter::once(color).chain(depth) {
            if halves {
                self.halve(index)?;
            } else {
                self.unhalve(index)?;
            }
        }
        Ok(halves)
    }

    /// the scale a surface's picture is at, half the whole one while halved.
    fn surface_scale(&self, index: usize) -> u32 {
        if self.surfaces[index].halved { self.scale / 2 } else { self.scale }
    }

    /// puts a surface in its half-scale image, which the clear waiting on it goes to, as
    /// the draw's LOAD_OP_CLEAR or materialize_clear.
    fn halve(&mut self, index: usize) -> Result<(), String> {
        if self.surfaces[index].halved {
            return Ok(());
        }
        self.make_half(index)?;
        if self.surfaces[index].pending_clear[0].is_none() {
            return Err(format!("the buffer at 0x{:08X} halved with no clear waiting on it", self.surfaces[index].addr));
        }
        // a pass already into its whole image ends, the next draw going into the half one
        if self.rendering.is_some_and(|(color, depth)| color == index || depth == Some(index)) {
            self.end_rendering();
        }
        self.surfaces[index].halved = true;
        Ok(())
    }

    /// gives a surface its half-scale image, once.
    fn make_half(&mut self, index: usize) -> Result<(), String> {
        if self.surfaces[index].half.is_some() {
            return Ok(());
        }
        let scale = self.scale / 2;
        let s = &self.surfaces[index];
        let (format, usage, aspect) = surface_image(s.kind, self.depth_format);
        let (width, height) = (s.width * scale, s.height * scale);
        // the image's layout barrier can't be recorded inside a rendering
        self.end_rendering();
        let image = self.image(width, height, format, usage, aspect)?;
        self.surfaces[index].half = Some(image);
        Ok(())
    }

    /// brings a halved surface back into its image, blown up from the half one, before
    /// anything but a bottom-screen draw or a display transfer uses it.
    fn unhalve(&mut self, index: usize) -> Result<(), String> {
        if !self.surfaces[index].halved {
            return Ok(());
        }
        // nothing drawn yet over the clear, which waits on the whole image just as well
        if self.surfaces[index].pending_clear[0].is_some() {
            self.surfaces[index].halved = false;
            return Ok(());
        }
        self.begin()?;
        self.end_rendering();
        self.barrier();
        let s = &self.surfaces[index];
        let half = s.half.as_ref().expect("a halved surface's half image").image;
        let (width, height) = (s.width * self.scale, s.height * self.scale);
        let from = (half, (width / 2, height / 2));
        self.record_blit(s.kind, from, (s.image.image, (width, height)));
        self.surfaces[index].halved = false;
        self.uploads = true;
        Ok(())
    }

    /// gives a surface a twin holding what the surface does, before a draw
    /// in between goes into it.
    fn make_twin(&mut self, index: usize) -> Result<(), String> {
        if self.surfaces[index].twinned {
            return Ok(());
        }
        self.begin()?;
        self.end_rendering();
        let (width, height, kind) = {
            let s = &self.surfaces[index];
            (s.width * self.scale, s.height * self.scale, s.kind)
        };
        if self.surfaces[index].twin.is_none() {
            MADE[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let (format, usage, aspect) = surface_image(kind, self.depth_format);
            let image = self.image(width, height, format, usage, aspect)?;
            self.surfaces[index].twin = Some(image);
        }
        self.materialize_clear(index, true);
        if let Some(clear) = self.surfaces[index].pending_clear[0] {
            let s = &mut self.surfaces[index];
            s.pending_clear[1] = Some(clear);
            s.twinned = true;
            s.twin_changed();
            return Ok(());
        }
        self.mark(Work::TwinCopy, false);
        self.barrier();
        let s = &self.surfaces[index];
        let Some(twin) = &s.twin else { unreachable!("made above") };
        let aspect = match kind {
            Kind::Color(_) => vk::ImageAspectFlags::COLOR,
            Kind::Depth(_) => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        };
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
        let region = [vk::ImageCopy::default()
            .src_subresource(layers)
            .dst_subresource(layers)
            .extent(vk::Extent3D { width, height, depth: 1 })];
        // SAFETY: recording, outside rendering, between two images of the
        // same size and format in the general layout made for transfers
        unsafe {
            self.unfenced = true;
            self.device.cmd_copy_image(self.commands, s.image.image, vk::ImageLayout::GENERAL, twin.image, vk::ImageLayout::GENERAL, &region);
        }
        self.uploads = true;
        let s = &mut self.surfaces[index];
        s.twinned = true;
        s.twin_changed();
        Ok(())
    }

    /// copies a guest buffer's bytes into its surface.
    fn upload(&mut self, index: usize, bytes: &[u8]) -> Result<(), String> {
        let height = self.surfaces[index].height;
        self.upload_rows(index, bytes, (0, height))
    }

    /// takes rows of a surface from memory into its image, the rows of memory from the start, which
    /// are the image's from the bottom. a depth buffer scaled on the CPU can take some rows alone,
    /// any other surface all of them.
    fn upload_rows(&mut self, index: usize, bytes: &[u8], (first, last): (u32, u32)) -> Result<(), String> {
        let whole = (first, last) == (0, self.surfaces[index].height);
        if !whole && (self.surfaces[index].native.is_some() || matches!(self.surfaces[index].kind, Kind::Color(_))) {
            return Err(format!("rows {first}..{last} of a surface that takes all of its rows at once"));
        }
        self.materialize_clears();
        self.end_rendering();
        // what drew into or cleared the surface's image in this batch comes
        // first, the copy can go straight into the image it draws in
        self.barrier();
        self.mark(Work::Upload, false);
        let (width, height, kind, tiled) = {
            let s = &self.surfaces[index];
            (s.width, s.height, s.kind, s.tiled)
        };
        let pixels = (width * height) as u64;
        let image = self.surfaces[index].native.as_ref().unwrap_or(&self.surfaces[index].image).image;
        let extent = vk::Extent3D { width, height, depth: 1 };
        let region = |offset: u64, aspect: vk::ImageAspectFlags| {
            vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
                .image_extent(extent)
        };
        match kind {
            Kind::Color(format) => {
                let offset = self.stage(pixels * 4, 16)?;
                let bpp = format.bytes_per_pixel();
                let staging = self.ring(offset, pixels * 4);
                for y in 0..height {
                    for x in 0..width {
                        let at = pixel_offset(tiled, x, y, width, bpp as u32);
                        let rgba = format.decode(&bytes[at..at + bpp]);
                        let out = (((height - 1 - y) * width + x) * 4) as usize;
                        staging[out..out + 4].copy_from_slice(&rgba);
                    }
                }
                let regions = [region(offset, vk::ImageAspectFlags::COLOR)];
                // SAFETY: recording, and the regions lie inside the ring
                unsafe {
                    self.unfenced = true;
                    self.device.cmd_copy_buffer_to_image(self.commands, self.ring.buffer, image, vk::ImageLayout::GENERAL, &regions)
                };
            }
            Kind::Depth(sample) => {
                let rows = last - first;
                let mut values = vec![0u32; (width * rows) as usize];
                let mut stencil = vec![0u8; (width * rows) as usize];
                for y in first..last {
                    for x in 0..width {
                        let at = morton_offset(x, y, width, sample) as usize;
                        let i = ((last - 1 - y) * width + x) as usize;
                        match sample {
                            2 => {
                                let d16 = u16::from_le_bytes([bytes[at], bytes[at + 1]]) as u64;
                                values[i] = ((d16 * 0xFF_FFFF + 0x7FFF) / 0xFFFF) as u32;
                            }
                            3 => values[i] = u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], 0]),
                            _ => {
                                let word = u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
                                values[i] = word & 0xFF_FFFF;
                                stencil[i] = (word >> 24) as u8;
                            }
                        }
                    }
                }
                // a depth buffer with no image at the console's resolution
                // goes straight to its scaled one, scaled here the way a blit
                // up scales, through a buffer of its own when that is more
                // than the ring takes
                let n = if self.surfaces[index].native.is_some() { 1 } else { self.scale };
                let columns = if n > 1 { self.columns(index) } else { width };
                if n > 1 {
                    values = scale_up(&values, width, rows, columns, n);
                    stencil = scale_up(&stencil, width, rows, columns, n);
                }
                let texels = values.len() as u64;
                let in_ring = n == 1 || (texels * 5 <= RING_PICTURE && self.used + texels * 5 + 16 <= RING_FLUSH);
                let (buffer, depths, staging) = if in_ring {
                    (self.ring.buffer, self.stage(texels * 5, 16)?, None)
                } else {
                    let staging = self.buffer(texels * 5, vk::BufferUsageFlags::TRANSFER_SRC, false)?;
                    (staging.buffer, 0, Some(staging))
                };
                let stencils = depths + texels * 4;
                let floats = self.depth_format == FLOAT_DEPTH_FORMAT;
                let out = match &staging {
                    Some(staging) => {
                        // SAFETY: the buffer is mapped for its whole size,
                        // texels * 5 bytes, and the GPU has not seen it yet
                        unsafe { std::slice::from_raw_parts_mut(staging.mapped, (texels * 5) as usize) }
                    }
                    None => self.ring(depths, texels * 5),
                };
                let (words, bytes) = out.split_at_mut((texels * 4) as usize);
                for (word, &value) in words.as_chunks_mut::<4>().0.iter_mut().zip(&values) {
                    *word = if floats { float_depth(value).to_bits() } else { value }.to_le_bytes();
                }
                bytes.copy_from_slice(&stencil);
                let extent = vk::Extent3D { width: columns, height: rows * n, depth: 1 };
                let offset = vk::Offset3D { x: 0, y: ((height - last) * n) as i32, z: 0 };
                let regions = [
                    region(depths, vk::ImageAspectFlags::DEPTH).image_extent(extent).image_offset(offset),
                    region(stencils, vk::ImageAspectFlags::STENCIL).image_extent(extent).image_offset(offset),
                ];
                // SAFETY: as above, the regions lie inside the ring or the
                // buffer made for them
                unsafe {
                    self.unfenced = true;
                    self.device.cmd_copy_buffer_to_image(self.commands, buffer, image, vk::ImageLayout::GENERAL, &regions)
                };
                if let Some(staging) = staging {
                    self.staged.push((self.batch, staging));
                }
            }
        }
        if self.scale > 1 {
            self.barrier();
            self.blit(index, true);
        }
        self.uploads = true;
        // what memory holds is the same in between
        self.surfaces[index].replaced();
        self.surfaces[index].untwin();
        Ok(())
    }

    /// records a blit between a scaled surface and its image at the
    /// console's resolution, up or down, taking the nearest pixel either way.
    /// a surface with no such image, a depth buffer on a GPU that can't blit
    /// them, is scaled on the CPU instead, see scale_up and scale_down_depth.
    fn blit(&mut self, index: usize, up: bool) {
        self.materialize_clears();
        let s = &self.surfaces[index];
        let Some(native) = &s.native else { return };
        let small = (native.image, (s.width, s.height));
        let big = (s.image.image, (self.columns(index), s.height * self.scale));
        let (from, to) = if up { (small, big) } else { (big, small) };
        self.record_blit(s.kind, from, to);
    }

    /// records blitting the whole of one image of a surface's over the whole of another,
    /// nearest, each given with its size.
    fn record_blit(&mut self, kind: Kind, (from, from_size): (vk::Image, (u32, u32)), (to, to_size): (vk::Image, (u32, u32))) {
        let aspect = match kind {
            Kind::Color(_) => vk::ImageAspectFlags::COLOR,
            Kind::Depth(_) => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        };
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
        let corner = |(width, height): (u32, u32)| [vk::Offset3D::default(), vk::Offset3D { x: width as i32, y: height as i32, z: 1 }];
        let region = [vk::ImageBlit::default()
            .src_subresource(layers)
            .src_offsets(corner(from_size))
            .dst_subresource(layers)
            .dst_offsets(corner(to_size))];
        // SAFETY: recording, outside rendering, between two images of the
        // surface's format in the general layout made for transfers
        unsafe {
            self.unfenced = true;
            self.device.cmd_blit_image(
                self.commands,
                from,
                vk::ImageLayout::GENERAL,
                to,
                vk::ImageLayout::GENERAL,
                &region,
                vk::Filter::NEAREST,
            )
        };
    }

    /// the texture's image, uploaded the first time it is drawn with, all
    /// its sizes, or a texture pack's picture in its place once it has been
    /// read, with the smallest of the picture's sizes to draw with.
    fn texture(&mut self, bound: &BoundTexture) -> Result<(vk::ImageView, Option<u32>), String> {
        let _timed = crate::timed(3);
        let size = (bound.width, bound.height);
        if let Some(frame) = &bound.movie {
            if let Some(view) = self.movie_image(frame) {
                return Ok((view, Some(0)));
            }
        }
        if let Some((view, smallest)) = bound.replacement.as_ref().and_then(|material| self.replacement(material, size)) {
            return Ok((view, Some(smallest)));
        }
        let key = Arc::as_ptr(&bound.texels) as *const u8 as usize;
        if let Some(texture) = self.textures.get_mut(&key) {
            texture.used = self.batch;
            return Ok((texture.image.view, None));
        }
        self.mark(Work::Upload, false);
        self.end_rendering();
        // carved from the pooled blocks when pooled uploads are on: a battle's first frame makes
        // dozens of textures, and memory of their own each cost a driver allocation
        let image = self.image_in(
            bound.width,
            bound.height,
            bound.levels,
            COLOR_FORMAT,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::ImageAspectFlags::COLOR,
            self.pooled_uploads,
        )?;
        let size = bound.texels.len() as u64 * 4;
        let offset = self.stage(size, 16)?;
        self.ring(offset, size).copy_from_slice(bound.texels.as_flattened());
        // the sizes one after the other, each half the last
        let regions: Vec<vk::BufferImageCopy> = (0..bound.levels)
            .scan(offset, |start, level| {
                let (width, height) = (bound.width >> level, bound.height >> level);
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(*start)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(level).layer_count(1),
                    )
                    .image_extent(vk::Extent3D { width, height, depth: 1 });
                *start += (width * height) as u64 * 4;
                Some(region)
            })
            .collect();
        // SAFETY: recording, the regions lie inside the ring and the image
        unsafe {
            self.unfenced = true;
            self.device.cmd_copy_buffer_to_image(self.commands, self.ring.buffer, image.image, vk::ImageLayout::GENERAL, &regions)
        };
        self.uploads = true;
        let view = image.view;
        self.textures.insert(key, Texture { image, _texels: bound.texels.clone(), used: self.batch });
        Ok((view, None))
    }

    /// the image of an HD movie picture, uploaded the first time it is drawn,
    /// at once, as a movie frame is on screen for a frame or two, into the
    /// top-left of an image the size of the movie's canvas. none when it
    /// can't be, and the frame the title decoded is drawn.
    fn movie_image(&mut self, frame: &crate::movie::Frame) -> Option<vk::ImageView> {
        let batch = self.batch;
        if let Some(held) = self.movie_images.iter_mut().find(|held| held.id == Some(frame.id)) {
            held.used = batch;
            return Some(held.image.view);
        }
        let started = std::time::Instant::now();
        let picture = &frame.picture;
        let ((width, height), canvas) = ((picture.width, picture.height), frame.canvas);
        if canvas.0 > self.max_image_size || canvas.1 > self.max_image_size || width > canvas.0 || height > canvas.1 {
            return None;
        }
        self.mark(Work::Upload, false);
        self.end_rendering();
        // an image no batch in flight still draws, or a new one
        let free = |used: u64| batch - used > MOVIE_REUSE;
        let image = match self.movie_images.iter().position(|held| held.size == canvas && free(held.used)) {
            Some(at) => at,
            None if self.movie_images.len() < MOVIE_IMAGES => match self.movie_canvas(canvas) {
                Ok(image) => {
                    self.movie_images.push(MovieImage { id: None, image, size: canvas, used: batch });
                    self.movie_images.len() - 1
                }
                Err(error) => {
                    log::warn!("HD movies: no image for a picture, {error}");
                    return None;
                }
            },
            None => return None,
        };
        // and a staging buffer the same way
        let bytes = picture.texels.len() as u64;
        let staging = match self.movie_staging.iter().position(|(buffer, used)| buffer.size >= bytes && free(*used)) {
            Some(at) => at,
            None if self.movie_staging.len() < MOVIE_STAGING => match self.buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC, false) {
                Ok(buffer) => {
                    self.movie_staging.push((buffer, batch));
                    self.movie_staging.len() - 1
                }
                Err(error) => {
                    log::warn!("HD movies: no staging buffer for a picture, {error}");
                    return None;
                }
            },
            None => return None,
        };
        let (buffer, used) = &mut self.movie_staging[staging];
        *used = batch;
        // SAFETY: the buffer is mapped for at least the picture's size, and no
        // batch in flight reads it
        unsafe { std::ptr::copy_nonoverlapping(picture.texels.as_ptr(), buffer.mapped, picture.texels.len()) };
        let source = buffer.buffer;
        let held = &mut self.movie_images[image];
        (held.id, held.used) = (Some(frame.id), batch);
        let (target, view) = (held.image.image, held.image.view);
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(vk::Extent3D { width, height, depth: 1 })];
        // SAFETY: recording, outside rendering, the region inside the buffer
        // and the image, which no batch in flight reads
        unsafe {
            self.unfenced = true;
            self.device.cmd_copy_buffer_to_image(self.commands, source, target, vk::ImageLayout::GENERAL, &region)
        };
        self.uploads = true;
        let spent = started.elapsed();
        let (count, total, worst) = &mut self.movie_uploads;
        (*count, *total, *worst) = (*count + 1, *total + spent, (*worst).max(spent));
        if *count == 120 {
            log::info!(
                "HD movies: 120 pictures uploaded, {:.2} ms each, {:.2} ms at most, {} images, {} staging buffers",
                total.as_secs_f64() * 1000.0 / 120.0,
                worst.as_secs_f64() * 1000.0,
                self.movie_images.len(),
                self.movie_staging.len()
            );
            self.movie_uploads = Default::default();
        }
        Some(view)
    }

    /// an image for HD movie pictures, black, as only the picture's corner
    /// of it is ever written.
    fn movie_canvas(&mut self, (width, height): (u32, u32)) -> Result<Image, String> {
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let image = self.image_in(width, height, 1, COLOR_FORMAT, usage, vk::ImageAspectFlags::COLOR, false)?;
        let range = [vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1)];
        // SAFETY: recording, outside rendering, an image of ours in the
        // general layout image_in leaves it in
        unsafe {
            self.unfenced = true;
            self.device.cmd_clear_color_image(self.commands, image.image, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] }, &range);
        }
        // the picture goes over the black
        self.barrier();
        Ok(image)
    }

    /// the image of a texture pack's picture for a texture of size, and
    /// the smallest of its sizes to draw with, uploaded once it has been
    /// read, none until then, or while the pictures take most of the room
    /// they may, the texture drawing as it is meanwhile.
    fn replacement(&mut self, material: &Arc<Material>, size: (u32, u32)) -> Option<(vk::ImageView, u32)> {
        let (hash, batch) = (material.hash(), self.batch);
        if let Some(replaced) = self.replaced.get_mut(&hash) {
            replaced.used = batch;
            return Some((replaced.image.view, replaced.smallest(size)));
        }
        if self.crowded() || batch < self.replacing_from {
            return None;
        }
        // read meanwhile, uploaded in a batch with room for it
        self.waiting.entry(hash).or_insert_with(|| (material.clone(), batch)).1 = batch;
        // as fine as the GPU draws the largest textures, 1024 texels across
        let kept = (1024 * self.scale).next_power_of_two().max(4096).min(self.max_image_size);
        let picture = material.picture(kept)?;
        let bytes = picture.texels.len() as u64;
        let (width, height) = (picture.width, picture.height);
        if width > self.max_image_size || height > self.max_image_size || bytes > self.replaced_budget {
            log::warn!("a texture pack picture, {width}x{height}, is more than the GPU takes");
            material.refuse();
            self.waiting.remove(&hash);
            return None;
        }
        let (spent, uploaded) = self.replacing;
        // copied on another thread, uploaded once that is done
        let mut copied = None;
        if let Some(copy) = self.copying.get_mut(&hash) {
            copy.used = batch;
            if !copy.done.load(Ordering::Acquire) {
                return None;
            }
            copied = self.copying.remove(&hash);
        }
        // the picture the copy was made from is the one uploaded
        let picture = copied.as_ref().map_or(picture, |copy| copy.picture.clone());
        if copied.is_none() {
            let fits = if self.upload_size_budget {
                upload_fits(spent, uploaded, bytes, self.deferred.contains(&hash))
            } else {
                replacement_fits(spent, uploaded, bytes)
            };
            if !fits {
                if self.upload_size_budget && spent < REPLACING_TIME {
                    self.deferred.insert(hash);
                }
                return None;
            }
            if self.replaced_bytes + bytes > self.replaced_budget {
                return None;
            }
            if self.threaded_picture_copy && bytes > RING_PICTURE {
                match self.start_copy(&picture) {
                    Ok((staging, done)) => {
                        self.copying.insert(hash, Copying { staging, done, picture: picture.clone(), used: batch });
                        self.replacing = (spent, uploaded + bytes);
                    }
                    Err(error) => {
                        log::warn!("a texture pack picture can't go on the GPU yet, {error}");
                        self.replacing_from = batch + REPLACING_PAUSE;
                    }
                }
                return None;
            }
        }
        self.deferred.remove(&hash);
        // a finished copy was charged when it began
        let charged = if copied.is_some() { 0 } else { bytes };
        let start = std::time::Instant::now();
        let image = self.upload_picture(&picture, copied.map(|copy| copy.staging));
        self.replacing = (spent + start.elapsed(), uploaded + charged);
        match image {
            Ok(image) => {
                // the GPU's copy is the one kept, read again should it go
                material.release();
                self.waiting.remove(&hash);
                self.replaced_bytes += bytes;
                let replaced = Replaced { image, bytes, used: batch, width, height, levels: picture.levels.len() as u32 };
                let found = (replaced.image.view, replaced.smallest(size));
                self.replaced.insert(hash, replaced);
                Some(found)
            }
            Err(error) => {
                // memory may well come free, the picture waits until then
                log::warn!("a texture pack picture can't go on the GPU yet, {error}");
                self.replacing_from = batch + REPLACING_PAUSE;
                None
            }
        }
    }

    /// uploads a picture and its smaller sizes, through the ring when there
    /// is room, otherwise through a buffer of its own, as one can be bigger
    /// than the ring.
    fn upload_picture(&mut self, picture: &crate::pack::Picture, copied: Option<Buffer>) -> Result<Image, String> {
        let (width, height) = (picture.width, picture.height);
        self.mark(Work::Upload, false);
        self.end_rendering();
        let size = picture.texels.len() as u64;
        let (source, start, staging) = if let Some(copied) = copied {
            // its texels are in already, from another thread
            (copied.buffer, 0, Some(copied))
        } else if size <= RING_PICTURE && self.used + size <= RING_FLUSH {
            let offset = self.stage(size, 16)?;
            self.ring(offset, size).copy_from_slice(&picture.texels);
            (self.ring.buffer, offset, None)
        } else {
            let staging = self.staging(size)?;
            // SAFETY: the buffer is mapped for its whole size, the picture's
            unsafe { std::ptr::copy_nonoverlapping(picture.texels.as_ptr(), staging.mapped, picture.texels.len()) };
            (staging.buffer, 0, Some(staging))
        };
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
        let levels = picture.levels.len() as u32;
        let image = match self.image_in(width, height, levels, COLOR_FORMAT, usage, vk::ImageAspectFlags::COLOR, self.pooled_uploads) {
            Ok(image) => image,
            Err(error) => {
                if let Some(staging) = staging {
                    self.keep_staging(staging);
                }
                return Err(error);
            }
        };
        let regions: Vec<vk::BufferImageCopy> = picture
            .levels
            .iter()
            .enumerate()
            .map(|(index, level)| {
                vk::BufferImageCopy::default()
                    .buffer_offset(start + level.offset as u64)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(index as u32).layer_count(1),
                    )
                    .image_extent(vk::Extent3D { width: level.width, height: level.height, depth: 1 })
            })
            .collect();
        // SAFETY: recording, the regions lie inside the buffer and the image
        unsafe {
            self.unfenced = true;
            self.device.cmd_copy_buffer_to_image(self.commands, source, image.image, vk::ImageLayout::GENERAL, &regions)
        };
        self.uploads = true;
        if let Some(staging) = staging {
            self.staged.push((self.batch, staging));
        }
        Ok(image)
    }

    /// a mapped staging buffer of size bytes, one the GPU is done with when
    /// pooled uploads are on, otherwise a new one.
    fn staging(&mut self, size: u64) -> Result<Buffer, String> {
        if !self.pooled_uploads {
            return self.buffer(size, vk::BufferUsageFlags::TRANSFER_SRC, false);
        }
        let best = self.spare.iter().enumerate().filter(|(_, spare)| spare.size >= size).min_by_key(|(_, spare)| spare.size).map(|(i, _)| i);
        if let Some(best) = best {
            return Ok(self.spare.swap_remove(best));
        }
        // grown on demand, a bigger picture may follow
        self.buffer(size.next_power_of_two().max(8 << 20), vk::BufferUsageFlags::TRANSFER_SRC, false)
    }

    /// a staging buffer nothing reads any more goes to the spares, a few of
    /// them, otherwise it goes. ponytail: 3 of them, each as big as the
    /// biggest picture rounded up, stay held.
    fn keep_staging(&mut self, buffer: Buffer) {
        if self.pooled_uploads && buffer.size >= RING_PICTURE && self.spare.len() < 3 {
            self.spare.push(buffer);
        } else {
            self.destroy_buffer(&buffer);
        }
    }

    /// starts copying a picture's texels into staging memory on another
    /// thread, and the flag that is set once it is done.
    /// ponytail: one task per picture on rayon's pool, and the picture is
    /// uploaded when it is next asked for, a frame or more later.
    fn start_copy(&mut self, picture: &Arc<crate::pack::Picture>) -> Result<(Buffer, Arc<std::sync::atomic::AtomicBool>), String> {
        let staging = self.staging(picture.texels.len() as u64)?;
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (picture, flag, to) = (picture.clone(), done.clone(), staging.mapped as usize);
        // SAFETY: the buffer is mapped for at least the picture's size, and
        // is no one else's until the flag is set, the Drop waits for it
        rayon::spawn(move || {
            unsafe { std::ptr::copy_nonoverlapping(picture.texels.as_ptr(), to as *mut u8, picture.texels.len()) };
            flag.store(true, Ordering::Release);
        });
        Ok((staging, done))
    }

    fn destroy_buffer(&self, buffer: &Buffer) {
        // SAFETY: only called once the GPU is done with the buffer
        unsafe {
            self.device.destroy_buffer(buffer.buffer, None);
            self.device.free_memory(buffer.memory, None);
        }
    }

    /// a sampler for a unit.
    fn sampler(&mut self, filtering: Filtering) -> Result<vk::Sampler, String> {
        if let Some(&sampler) = self.samplers.get(&filtering) {
            return Ok(sampler);
        }
        // the border is the shader's to draw, past the edge it clamps
        let mode = |wrap: Wrap| match wrap {
            Wrap::Repeat => vk::SamplerAddressMode::REPEAT,
            Wrap::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
            _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        };
        let filter = |linear: bool| if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        let between = if filtering.between { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST };
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(filter(filtering.magnify))
            .min_filter(filter(filtering.minify))
            .mipmap_mode(between)
            .mip_lod_bias((filtering.bias as f32 / 256.0).clamp(-self.max_bias, self.max_bias))
            .address_mode_u(mode(filtering.s))
            .address_mode_v(mode(filtering.t))
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_lod(filtering.levels.0 as f32)
            .max_lod(filtering.levels.1 as f32);
        // SAFETY: plain object creation on our device
        let sampler = unsafe { self.device.create_sampler(&info, None) }.map_err(vk_error("create a sampler"))?;
        self.samplers.insert(filtering, sampler);
        Ok(sampler)
    }

    /// where the batch holds the current lighting tables, the ones a draw
    /// reads, which the rest of what is staged for it lacks.
    fn tables(&mut self, tables: &Tables, procedural: &proctex::Tables, fog: &fog::Table, read: Read) -> Result<u64, String> {
        let generation = (tables.generation(), procedural.generation(), fog.generation(), read);
        if let Some((staged, offset)) = self.tables {
            if staged == generation {
                return Ok(offset);
            }
        }
        // titles switch between a few sets of lighting tables, sending a
        // set again each time it comes back, and a set the batch already
        // copied is found by the hashes of its tables, each taken again
        // only once its table changed. copying is what costs, the ring
        // being memory the CPU writes past its caches
        let (id, hashes) = &mut self.light_hashes;
        let other = *id != tables.id();
        *id = tables.id();
        for ((taken, hash), (&changed, table)) in hashes.iter_mut().zip(tables.changed().iter().zip(tables.entries())) {
            if other || *taken != changed {
                *taken = changed;
                *hash = table_hash(table);
            }
        }
        let mut light = [0; lighting::TABLES];
        for (number, (out, &(_, hash))) in light.iter_mut().zip(hashes.iter()).enumerate() {
            if read.light & (1 << number) != 0 {
                *out = hash;
            }
        }
        let key = TablesKey {
            light,
            procedural: if read.procedural { procedural.generation() } else { 0 },
            fog: if read.fog { fog.generation() } else { 0 },
            read,
        };
        if let Some(&(_, offset)) = self.copied_tables.iter().find(|(copied, _)| *copied == key) {
            self.tables = Some((generation, offset));
            return Ok(offset);
        }
        let offset = self.stage(TABLES_SIZE, self.storage_alignment)?;
        let staging = self.ring(offset, TABLES_SIZE);
        let (colors, steps) = procedural.colors();
        // each lighting table, then the others, in the places the shader
        // reads them from, only the ones the draw reads being copied, a
        // draw reading a few of the 24. a plain loop over each, which goes
        // as fast as copying, a chain of flattened iterators took a
        // quarter of a frame
        let lights = tables.entries().iter().enumerate().map(|(number, table)| (table.as_flattened(), read.light & (1 << number) != 0));
        let parts = [
            (procedural.maps().as_flattened().as_flattened(), read.procedural),
            (colors.as_flattened(), read.procedural),
            (steps.as_flattened(), read.procedural),
            (fog.entries().as_flattened(), read.fog),
        ];
        let mut out = staging.as_chunks_mut::<4>().0;
        for (part, wanted) in lights.chain(parts) {
            let (here, rest) = out.split_at_mut(part.len());
            if wanted {
                for (bytes, value) in here.iter_mut().zip(part) {
                    *bytes = value.to_le_bytes();
                }
            }
            out = rest;
        }
        self.copied_tables.push((key, offset));
        self.tables = Some((generation, offset));
        Ok(offset)
    }

    fn pipeline(&mut self, key: PipelineKey) -> Result<vk::Pipeline, String> {
        if let Some(&pipeline) = self.pipelines.get(&key) {
            return Ok(pipeline);
        }
        let modules = [self.vertex_module(key.vertex), fragment_module(self.fragment_modules(), &key)];
        let started = std::time::Instant::now();
        let pipeline = compile_pipeline(
            &self.device,
            self.pipeline_cache,
            self.layout,
            modules,
            &key,
            vk::PipelineCreateFlags::empty(),
            self.dynamic,
            self.depth_format,
        )?;
        log::debug!(
            target: "zakuro_gpu::pipelines",
            "compiled pipeline {} on the draw in {:.1} ms",
            self.pipelines.len() + 1,
            started.elapsed().as_secs_f64() * 1000.0
        );
        self.compiler.compiled_on_draw(key);
        self.keep(key, pipeline);
        Ok(pipeline)
    }

    /// the pipeline for a key when the cache on disk has it, made without
    /// compiling anything.
    fn cached(&mut self, key: PipelineKey) -> Option<vk::Pipeline> {
        let modules = [self.vertex_module(key.vertex), fragment_module(self.fragment_modules(), &key)];
        let started = std::time::Instant::now();
        let flags = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
        let pipeline = match compile_pipeline(&self.device, self.pipeline_cache, self.layout, modules, &key, flags, self.dynamic, self.depth_format) {
            Ok(pipeline) => pipeline,
            Err(error) => {
                // expected on a cache miss (VK_PIPELINE_COMPILE_REQUIRED); some drivers log it as a failure
                log::debug!(target: "zakuro_gpu::pipelines", "pipeline {} not in the cache ({error}), compiling it", self.pipelines.len() + 1);
                return None;
            }
        };
        log::debug!(
            target: "zakuro_gpu::pipelines",
            "took pipeline {} from the cache in {:.1} ms",
            self.pipelines.len() + 1,
            started.elapsed().as_secs_f64() * 1000.0
        );
        self.keep(key, pipeline);
        Some(pipeline)
    }

    /// a pipeline made, noting the translated module it is made with.
    fn keep(&mut self, key: PipelineKey, pipeline: vk::Pipeline) {
        self.note_built(key);
        self.pipelines.insert(key, pipeline);
    }

    /// says when the driver first takes a pipeline of a translated module.
    fn note_built(&mut self, key: PipelineKey) {
        if let VertexStage::Translated(module) = key.vertex {
            if self.built.insert(module) {
                log::debug!(target: "zakuro_gpu::programs", "the first pipeline of translated module {} is made", self.built.len());
            }
        }
    }

    /// the pipeline a draw goes through. until the one made for its key is
    /// ready the compiler makes it, and the draw goes through one that
    /// draws the same, the interpreter's with the same fragment stages when
    /// there is one, or else the generic fragment shader's, made right away
    /// once per blend function and the like. a program still being
    /// translated does not have its interpreted pipeline asked for, it
    /// would not be used for long.
    fn pipeline_for(&mut self, key: PipelineKey, translating: bool) -> Result<(vk::Pipeline, bool), String> {
        let (pipeline, path) = self.pipeline_path(key, translating)?;
        if key.vertex != VertexStage::Placed {
            SHADE_PATHS[path].fetch_add(1, Ordering::Relaxed);
        }
        Ok((pipeline, path == 0))
    }

    /// pipeline_for's pipeline and which it was, see SHADE_PATHS.
    fn pipeline_path(&mut self, key: PipelineKey, translating: bool) -> Result<(vk::Pipeline, usize), String> {
        let own = match key.vertex { VertexStage::Translated(_) => 0, _ => 1 };
        let vertex = match key.vertex {
            VertexStage::Placed => VertexStage::Placed,
            _ => VertexStage::Interpreted,
        };
        let generic = PipelineKey { vertex, fragment: generic(&key.fragment), ..key };
        if self.generic {
            return Ok((self.pipeline(generic)?, 3));
        }
        let made = self.made_pipeline(key, translating);
        // meanwhile, or for good when the driver turned it down, the CPU
        // shades the draw. the interpreter's pipeline, the one other way, is
        // turned down by Qualcomm's driver on an Adreno 740 but taken on an
        // Adreno 722, by Turnip too, where it runs so long the GPU hangs. it
        // stands in only where the translation's own was waited for and
        // turned down.
        if let VertexStage::Translated(_) = key.vertex {
            // the CPU goes on shading every translated program's draws
            // while a pipeline of any of them is being made, those whose
            // own is ready too, and until the batch one came in during is
            // over. a model is drawn in passes, each with a pipeline and
            // some with another program, and a pass the GPU shades lands a
            // rounding apart in depth from one the CPU shades, which
            // speckles the model where a later pass tests against an
            // earlier one's depth. so all of them change over together,
            // between two batches
            let settling = self.compiler.compiling > 0 || self.settled == self.batch;
            if !self.waits && (made.is_none() || settling) {
                return Err(NOT_MADE_YET.to_owned());
            }
        }
        if let Some(pipeline) = made {
            return Ok((pipeline, own));
        }
        if let VertexStage::Translated(_) = key.vertex {
            let interpreted = PipelineKey { vertex: VertexStage::Interpreted, ..key };
            return Ok((self.pipeline(interpreted)?, 2));
        }
        Ok((self.pipeline(generic)?, 3))
    }

    /// the pipeline made for a key, if it is: the first time the key is
    /// seen it is taken from the cache on disk, or the compiler starts on it.
    fn made_pipeline(&mut self, key: PipelineKey, translating: bool) -> Option<vk::Pipeline> {
        if let Some((last, pipeline)) = self.last_pipeline {
            if last == key {
                return Some(pipeline);
            }
        }
        if let Some(&pipeline) = self.pipelines.get(&key) {
            self.last_pipeline = Some((key, pipeline));
            return Some(pipeline);
        }
        if !translating && self.compiler.asked.insert(key) {
            self.compiler.record(key);
            if let Some(pipeline) = self.cached(key) {
                return Some(pipeline);
            }
            // made right here when waiting for it
            self.hand(Job::Compile(key, self.vertex_module(key.vertex)));
            return self.pipelines.get(&key).copied();
        }
        None
    }

    /// raster.frag leaving depth to the rasterizer, and working it out.
    fn fragment_modules(&self) -> [vk::ShaderModule; 2] {
        [self.fragment_shader, self.depth_fragment_shader]
    }

    /// the module a vertex stage runs.
    fn vertex_module(&self, vertex: VertexStage) -> vk::ShaderModule {
        match vertex {
            VertexStage::Placed => self.vertex_shader,
            VertexStage::Interpreted => self.shade_shader,
            VertexStage::Translated(module) => module,
        }
    }

    /// a memory fill wrote bytes at addr, a pattern of up to four bytes over
    /// and over. a surface it covered with one value is cleared to it on the
    /// GPU as well, rather than uploaded again the next time it is drawn
    /// into.
    pub(crate) fn filled(&mut self, addr: u32, bytes: &[u8]) -> Result<(), String> {
        // Experiment bit 23 restores standalone whole-image clears for device A/B.
        let immediate = crate::EXPERIMENT.load(Ordering::Relaxed) & (1 << 23) != 0;
        self.filled_path(addr, bytes, immediate)
    }

    #[cfg(test)]
    pub(super) fn submit_batch(&mut self) -> Result<(), String> {
        self.submit()
    }

    /// the surfaces in their half-scale images, see halve_for_draw.
    #[cfg(test)]
    pub(super) fn halved(&self) -> usize {
        self.surfaces.iter().filter(|s| s.halved).count()
    }

    #[cfg(test)]
    pub(super) fn pending_clears(&self) -> usize {
        self.surfaces.iter().flat_map(|s| &s.pending_clear).filter(|v| v.is_some()).count()
    }

    pub(super) fn filled_path(&mut self, addr: u32, bytes: &[u8], immediate: bool) -> Result<(), String> {
        let end = addr as u64 + bytes.len() as u64;
        for index in 0..self.surfaces.len() {
            let surface = &self.surfaces[index];
            let size = surface.size() as usize;
            if let Some(rows) = rows_filled(surface, addr, bytes.len() as u32) {
                // whole rows of tiles of it, cleared on the GPU, the rest of
                // what it drew stays there
                let row = surface.row_bytes() as usize;
                let at = (surface.addr as usize + rows.0 as usize * row) - addr as usize;
                let filled = &bytes[at..at + (rows.1 - rows.0) as usize * row];
                let bpp = surface.kind.bytes() as usize;
                if filled.iter().enumerate().take(12).all(|(i, &b)| b == filled[i % bpp]) {
                    let pixel = filled[..bpp].to_vec();
                    self.clear_rows(index, rows, &pixel)?;
                    let surface = &mut self.surfaces[index];
                    surface.keep_rows(rows.0 as usize * row..rows.1 as usize * row, &pixel);
                    if rows == (0, surface.height) {
                        self.filled_whole.push(index);
                    }
                    let surface = &mut self.surfaces[index];
                    // memory holds those rows as the image does now, what
                    // the GPU drew that has not come down is the rest. a
                    // buffer of another shape drawn over the filled rows
                    // does not have this one written back first, Inazuma
                    // Eleven GO draws both screens through one every frame
                    let left = surface.dirty.and_then(|dirty| without(dirty, rows));
                    if left != surface.dirty {
                        surface.dirty = left;
                        // the next draw guards what it draws again
                        surface.guarded = None;
                        surface.write_guarded = None;
                    }
                    if left.is_none() {
                        // nothing it drew is left to come down around them
                        surface.stale = None;
                    } else {
                        // the image holds what memory does over the rows
                        // cleared, none of them stale any more
                        let bytes = (rows.0 * row as u32, rows.1 * row as u32);
                        surface.stale = surface.stale.and_then(|stale| without(stale, bytes));
                    }
                    if left.is_some() {
                        surface.cleared = Some(surface.cleared.map_or(rows, |(from, to)| (from.min(rows.0), to.max(rows.1))));
                    }
                    surface.replaced();
                } else {
                    self.surfaces[index].checked = false;
                }
                continue;
            }
            if surface.addr < addr || surface.addr as u64 + size as u64 > end {
                // part of one the GPU holds no drawing of (before_fill saw to the rest):
                // its image no longer matches memory there, the next use looks again
                if surface.overlaps(addr, bytes.len() as u32) && surface.dirty.is_none() {
                    self.surfaces[index].checked = false;
                }
                continue;
            }
            let offset = (surface.addr - addr) as usize;
            let filled = &bytes[offset..offset + size];
            let bpp = surface.kind.bytes() as usize;
            // a pattern that does not line up with the pixels leaves them
            // different from each other, and uploading handles that, what
            // the GPU drew is gone
            if !filled.iter().enumerate().take(12).all(|(i, &b)| b == filled[i % bpp]) {
                self.materialize_clears();
                let surface = &mut self.surfaces[index];
                // the image is not what memory holds, even when the fill left
                // memory as the shadow had it, which is the same in between
                surface.untwin();
                surface.halved = false;
                surface.shadow.clear();
                surface.pixel = None;
                surface.watch = None;
                surface.dirty = None;
                surface.guarded = None;
                surface.write_guarded = None;
                surface.cleared = None;
                surface.stale = None;
                surface.checked = false;
                continue;
            }
            let pixel = filled[..bpp].to_vec();
            let clear = PendingClear::new(surface.kind, &pixel);
            self.begin()?;
            self.end_rendering();
            // Resolve an old twin before its identity is invalidated below.
            self.materialize_clear(index, true);
            self.surfaces[index].halved = false;
            self.surfaces[index].pending_clear[0] = Some(clear);
            if immediate {
                self.materialize_clear(index, false);
            }
            self.uploads = true;
            let surface = &mut self.surfaces[index];
            // the pixel stands in for the bytes rather than a copy of them,
            // and is all of it in between too
            surface.untwin();
            surface.keep_pixel(&pixel);
            surface.dirty = None;
            surface.guarded = None;
            surface.write_guarded = None;
            surface.cleared = None;
            surface.stale = None;
            surface.checked = false;
            surface.replaced();
            self.filled_whole.push(index);
        }
        Ok(())
    }

    /// watches the memory of the surfaces the last fill covered whole, once
    /// it is written: memory holds what their shadows do, so the next draw
    /// into one need not compare them. dropped, the watch had it compare a
    /// whole cleared buffer with its pixel (Echoes' battle clears its buffers
    /// every frame, 0.3 ms a frame at 3x on the Duo).
    pub(crate) fn watch_filled<M: GpuMemory>(&mut self, memory: &mut M) {
        for index in std::mem::take(&mut self.filled_whole) {
            let surface = &self.surfaces[index];
            let (addr, size) = (surface.addr, surface.size());
            // nothing since the fill made it compare again
            if surface.stale.is_none() && (surface.pixel.is_some() || !surface.shadow.is_empty()) {
                self.surfaces[index].watch = memory.watch(addr, size);
            }
        }
    }

    /// makes sure guest memory holds what the GPU drew over a range, before
    /// something reads it.
    pub(crate) fn prepare_read<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32) -> Result<(), String> {
        if self.surfaces.iter().any(|s| s.dirty_overlaps(addr, len)) {
            let t = std::time::Instant::now();
            let done = self.sync(memory, addr, len);
            note_caller(Caller::Read, t);
            done?;
        }
        Ok(())
    }

    /// a fill is about to write a range, whatever the GPU drew over the part
    /// of a buffer it leaves alone has to come down first.
    pub(crate) fn before_fill<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32, width: u32) -> Result<(), String> {
        let end = addr as u64 + len as u64;
        // whole rows of tiles get cleared on the GPU, when the pattern lines
        // up with the pixels
        let cleared = |s: &Surface| s.kind.bytes().is_multiple_of(width) && rows_filled(s, addr, len).is_some();
        let partial: Vec<usize> = (0..self.surfaces.len())
            .filter(|&i| {
                let s = &self.surfaces[i];
                s.dirty_overlaps(addr, len) && (s.addr < addr || s.addr as u64 + s.size() as u64 > end) && !cleared(s)
            })
            .collect();
        // rather than coming down now, which waits for the GPU, what it
        // drew past the fill can come down when something needs it. Inazuma
        // Eleven GO clears a depth buffer over the start of another every
        // frame, which it clears whole before drawing into it again
        let written: Vec<usize> = partial.into_iter().filter(|&i| !self.surfaces[i].supersede(addr, len)).collect();
        if !written.is_empty() {
            let t = std::time::Instant::now();
            let done = self.write_back(memory, written);
            note_caller(Caller::Fill, t);
            done?;
        }
        Ok(())
    }

    /// copies the vertices the CPU shaded and placed into the batch, with
    /// the target's pixels as clip space and w kept for perspective, then
    /// the indices of the triangles, and says where both start.
    fn place(&mut self, vertices: &[Screen], indices: &[u32], (width, height): (f32, f32), depth_map: DepthMap) -> Result<(u64, u64), String> {
        let index_bytes = (indices.len() * 4) as u64;
        let index_offset = self.stage(index_bytes, 4)?;
        let staging = self.ring(index_offset, index_bytes);
        for (out, index) in staging.as_chunks_mut::<4>().0.iter_mut().zip(indices) {
            *out = index.to_le_bytes();
        }
        let vertex_bytes = (vertices.len() * VERTEX_SIZE) as u64;
        let vertex_offset = self.stage(vertex_bytes, 16)?;
        // a pixel whose center sits exactly on an edge goes to the triangle
        // on its right, or above it for a flat edge, on the PICA, and in
        // Vulkan to the one on its right or further down the image, so the
        // images run bottom up
        let staging = self.ring(vertex_offset, vertex_bytes);
        for (out, v) in staging.as_chunks_mut::<VERTEX_SIZE>().0.iter_mut().zip(vertices) {
            let w = 1.0 / v.inv_w;
            let x = v.x / width * 2.0 - 1.0;
            let y = v.y / height * 2.0 - 1.0;
            let depth = v.z * depth_map.scale + depth_map.offset;
            let (c, t, q, view) = (v.color_over_w, v.texcoords_over_w, v.quaternion_over_w, v.view_over_w);
            let values: [f32; 24] = [
                x * w,
                y * w,
                0.0,
                w,
                c[0] * w,
                c[1] * w,
                c[2] * w,
                c[3] * w,
                t[0][0] * w,
                t[0][1] * w,
                t[1][0] * w,
                t[1][1] * w,
                t[2][0] * w,
                t[2][1] * w,
                depth,
                0.0,
                q[0] * w,
                q[1] * w,
                q[2] * w,
                q[3] * w,
                view[0] * w,
                view[1] * w,
                view[2] * w,
                v.texcoord0_w_over_w * w,
            ];
            for (bytes, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                *bytes = value.to_le_bytes();
            }
        }
        Ok((vertex_offset, index_offset))
    }

    /// whether programs get translated, for comparing the two, and whether
    /// draws wait for that.
    #[cfg(test)]
    pub(super) fn set_translates(&mut self, translates: bool, waits: bool) {
        self.translates = translates;
        self.waits = waits;
    }

    /// whether it runs vertex shaders, or the CPU shades every draw.
    #[cfg(test)]
    pub(super) fn set_shades(&mut self, shades: bool) {
        self.shades = shades;
    }

    /// how much of the heap kept arrays take.
    #[cfg(test)]
    pub(super) fn heap_used(&self) -> u64 {
        self.heap_used
    }

    /// whether draws always go through the generic fragment shader.
    #[cfg(test)]
    pub(super) fn set_generic(&mut self, generic: bool) {
        self.generic = generic;
    }

    /// whether the device does logic ops, without which draws leave them out.
    #[cfg(test)]
    pub(super) fn logic_ops(&self) -> bool {
        self.logic_ops
    }

    /// the programs that run translated so far.
    #[cfg(test)]
    pub(super) fn translations(&self) -> usize {
        self.translated.values().filter(|translation| matches!(translation, Translation::Done(_))).count()
    }

    /// the pipelines made for translated programs so far.
    #[cfg(test)]
    pub(super) fn translated_pipelines(&self) -> usize {
        self.pipelines.keys().filter(|key| matches!(key.vertex, VertexStage::Translated(_))).count()
    }

    /// whether the GPU shades a draw of this program: once it is
    /// translated, or always when programs are interpreted rather than
    /// translated. until then, and for good when it cannot be translated or
    /// the driver turns its translation down, the CPU shades it, drivers
    /// such as Qualcomm's turning down the interpreter too. the first time
    /// the program is seen the compiler starts translating it.
    pub(crate) fn shades_program(&mut self, unit: &ShaderUnit, semantics: [u32; SEMANTICS]) -> bool {
        if !self.translates {
            return true;
        }
        self.collect();
        let key = (unit.fingerprint(), unit.entry_point, semantics);
        // development switch: ZAKURO_CPU_PROGRAMS (debug.zakuro.cpu_programs on Android), fingerprints'
        // leading hex digits, comma separated, whose programs the CPU shades
        static CPU_PROGRAMS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        let cpu = CPU_PROGRAMS.get_or_init(|| {
            std::env::var("ZAKURO_CPU_PROGRAMS").map_or_else(|_| Vec::new(), |list| list.split(',').map(|p| p.trim().to_uppercase()).filter(|p| !p.is_empty()).collect())
        });
        if !cpu.is_empty() && cpu.iter().any(|prefix| format!("{:016X}", key.0).starts_with(prefix.as_str())) {
            return false;
        }
        let translation = match self.last_translation {
            Some((last, translation)) if last == key => translation,
            _ => self.translation(unit, key),
        };
        self.last_translation = Some((key, translation));
        // until the translation's own pipeline for a draw is made, the draw
        // gives NOT_MADE_YET back and is shaded on the CPU
        matches!(translation, Translation::Done(_))
    }

    /// the stage a draw's program runs in, and whether it is still being
    /// translated. the first time it is seen the compiler starts translating
    /// it, and it is interpreted until that is done, and for good if it
    /// cannot be.
    fn vertex_stage(&mut self, shading: &Shading) -> (VertexStage, bool) {
        if !self.translates {
            return (VertexStage::Interpreted, false);
        }
        let unit = shading.unit;
        let key = (unit.fingerprint(), unit.entry_point, shading.semantics);
        let translation = match self.last_translation {
            Some((last, translation)) if last == key => translation,
            _ => self.translation(unit, key),
        };
        self.last_translation = Some((key, translation));
        match translation {
            Translation::Pending => (VertexStage::Interpreted, true),
            Translation::Failed => (VertexStage::Interpreted, false),
            Translation::Done(module) => (VertexStage::Translated(module), false),
        }
    }

    /// how far a program's translation got, the compiler starting on it the
    /// first time the program is seen.
    fn translation(&mut self, unit: &ShaderUnit, key: ProgramKey) -> Translation {
        if let Some(&translation) = self.translated.get(&key) {
            return translation;
        }
        match unit.prepared() {
            Some(program) => {
                // the words, to translate the program again off the device:
                // debug.zakuro.log=zakuro_gpu::program_words
                if log::log_enabled!(target: "zakuro_gpu::program_words", log::Level::Debug) {
                    let trimmed = |words: &[u32]| words[..words.iter().rposition(|&word| word != 0).map_or(0, |last| last + 1)].to_vec();
                    let (words, descriptors) = (trimmed(&unit.program[..]), trimmed(&unit.descriptors[..]));
                    for (part, chunk) in words.chunks(64).chain(descriptors.chunks(64)).enumerate() {
                        let hex: Vec<String> = chunk.iter().map(|word| format!("{word:08X}")).collect();
                        log::debug!(
                            target: "zakuro_gpu::program_words",
                            "program {:016X} from {} words {} descriptors {} part {part}: {}",
                            key.0,
                            key.1,
                            words.len(),
                            descriptors.len(),
                            hex.join(" ")
                        );
                    }
                }
                self.translated.insert(key, Translation::Pending);
                self.hand(Job::Translate(key, program));
            }
            None => {
                self.translated.insert(key, Translation::Failed);
                log::debug!(
                    target: "zakuro_gpu::programs",
                    "program {:016X} from {} stays interpreted, it was not prepared",
                    key.0,
                    key.1
                );
            }
        }
        self.translated[&key]
    }

    /// has the compiler do a job, or does it here, when waiting for it or
    /// when there is no compiler.
    fn hand(&mut self, job: Job) {
        let job = match self.waits {
            true => job,
            false => match self.compiler.send(job) {
                Some(job) => job,
                None => return,
            },
        };
        let made = work(job, &self.device, self.pipeline_cache, self.layout, self.fragment_modules(), self.dynamic, self.depth_format);
        self.take(made);
    }

    /// takes in what the compiler made since last time.
    fn collect(&mut self) {
        while self.compiler.outstanding > 0 {
            let Ok(made) = self.compiler.made.try_recv() else {
                break;
            };
            self.compiler.outstanding -= 1;
            self.take(made);
        }
    }

    fn take(&mut self, made: Made) {
        // a translation may have come in or gone back to the interpreter
        self.last_translation = None;
        if let Made::Compiled(key, _) = &made {
            self.compiler.compiled(key);
        }
        match made {
            Made::Translated(key, Ok((words, source))) => {
                let module = match self.modules.get(&source) {
                    Some(&module) => module,
                    None => {
                        let info = vk::ShaderModuleCreateInfo::default().code(&words);
                        // SAFETY: the words are SPIR-V naga made and validated
                        match unsafe { self.device.create_shader_module(&info, None) } {
                            Ok(module) => {
                                self.modules.insert(source, module);
                                module
                            }
                            Err(error) => {
                                log::warn!("could not create a translated program's module, {error}, shading it on the CPU");
                                self.translated.insert(key, Translation::Failed);
                                return;
                            }
                        }
                    }
                };
                self.translated.insert(key, Translation::Done(module));
                self.settled = self.batch;
            }
            // the compiler said why
            Made::Translated(key, Err(_)) => {
                self.translated.insert(key, Translation::Failed);
            }
            Made::Compiled(key, Ok(pipeline)) => match self.pipelines.entry(key) {
                Entry::Vacant(entry) => {
                    entry.insert(pipeline);
                    self.note_built(key);
                    if let VertexStage::Translated(_) = key.vertex {
                        self.settled = self.batch;
                    }
                }
                // a draw made it meanwhile
                // SAFETY: nothing recorded uses the one just made
                Entry::Occupied(_) => unsafe { self.device.destroy_pipeline(pipeline, None) },
            },
            Made::Compiled(key, Err(error)) => match key.vertex {
                // a translated program the driver turns down is shaded on
                // the CPU
                VertexStage::Translated(failed) => {
                    log::warn!("a translated vertex shader could not be used, {error}, shading it on the CPU");
                    for translation in self.translated.values_mut() {
                        if *translation == Translation::Done(failed) {
                            *translation = Translation::Failed;
                        }
                    }
                }
                // the generic fragment shader goes on drawing it
                _ => log::warn!("could not compile a pipeline, {error}, drawing through the generic one"),
            },
        }
    }

    /// copies what the vertex shader reads into the batch, and says where
    /// the program, the rest of what it reads, the inputs and the indices
    /// went.
    fn stage_shading<M: GpuMemory>(
        &mut self,
        memory: &mut M,
        shading: &Shading,
        depth_map: DepthMap,
    ) -> Result<ShadingStaged, String> {
        let unit = shading.unit;
        let fingerprint = unit.fingerprint();
        let program = match self.programs.get(&fingerprint) {
            Some(&offset) => offset,
            None => {
                let offset = self.stage(PROGRAM_BYTES, self.storage_alignment)?;
                // the program, then its descriptors, each a run as fast as
                // copying, a chain of the two goes a word at a time
                let (program, descriptors) = self.ring(offset, PROGRAM_BYTES).as_chunks_mut::<4>().0.split_at_mut(unit.program.len());
                for (out, word) in program.iter_mut().zip(unit.program.iter()) {
                    *out = word.to_le_bytes();
                }
                for (out, word) in descriptors.iter_mut().zip(unit.descriptors.iter()) {
                    *out = word.to_le_bytes();
                }
                self.programs.insert(fingerprint, offset);
                offset
            }
        };

        // only the input registers the program reads are worked out, the
        // others read zero. for each, the byte its attribute starts at in
        // the first vertex, the bytes from one vertex to the next, and
        // offset | type << 8 | count << 16, no count reading the default
        let read = unit.inputs_read();
        let mut reads = [0usize; INPUT_REGISTERS];
        let mut count = 0;
        for register in (0..INPUT_REGISTERS).filter(|r| read & (1 << r) != 0) {
            reads[count] = register;
            count += 1;
        }
        let registers = &reads[..count];
        let mut attributes = [[0u32; 4]; INPUT_REGISTERS];
        let mut defaults = [crate::shader::ZERO; INPUT_REGISTERS];
        let mut starts = [0u32; 12];
        // whether the arrays are read from the heap
        let mut kept = false;
        let native = self.vertex_input_state.is_some();
        let mut vertex_layout = VertexLayout { declared: read, ..VertexLayout::default() };
        let mut raw_binding_starts = [0u32; 12];
        let input_bytes = match shading.inputs {
            Inputs::Decoded(decoded) => {
                // the registers a vertex reads in turn, four floats each
                let stride = registers.len() as u32 * 16;
                let use_native = native && !registers.is_empty() && stride <= self.max_vertex_stride && stride <= self.max_vertex_offset;
                if use_native {
                    vertex_layout.binding_count = 1;
                    vertex_layout.strides[0] = stride;
                    raw_binding_starts[0] = 0;
                }
                for (slot, &register) in registers.iter().enumerate() {
                    let offset = slot as u32 * 16;
                    let native_count = if use_native {
                        vertex_layout.attrs[register] = (0, 3 * 4 + 4, offset);
                        4
                    } else {
                        0
                    };
                    attributes[register] = [0, stride, offset | 3 << 8 | 4 << 16, native_count];
                }
                ((decoded.len() * registers.len()).max(1) * 16) as u64
            }
            Inputs::Raw(raw) => {
                let bytes = match self.kept(memory, raw) {
                    Some(at) => {
                        (starts, kept) = (at, true);
                        HEAP_SIZE
                    }
                    None => {
                        // each array from a word on, and a word after the
                        // last, a value can run into the word after its own
                        let mut total = 0;
                        for (start, &(_, len)) in starts.iter_mut().zip(&raw.arrays) {
                            *start = total;
                            total += len.div_ceil(4) * 4;
                        }
                        total as u64 + 4
                    }
                };
                let mut array_to_binding = [u8::MAX; 12];
                for &register in registers {
                    defaults[register] = raw.defaults[register];
                    if let Some(field) = raw.fields[register] {
                        let format = field.offset | field.ty << 8 | field.count << 16;
                        let mut native_count = 0u32;
                        if native && (1..=4).contains(&field.count) && field.ty <= 3 {
                            let format_code = (field.ty * 4 + field.count) as u8;
                            let elem_align = match field.ty {
                                3 => 4u32,
                                2 => 2,
                                _ => 1,
                            };
                            let stride_ok = field.stride <= self.max_vertex_stride && field.stride.is_multiple_of(elem_align);
                            let offset_ok = field.offset <= self.max_vertex_offset && (starts[field.array] + field.offset).is_multiple_of(elem_align);
                            if self.vertex_formats[format_code as usize] != vk::Format::UNDEFINED && stride_ok && offset_ok {
                                let binding = if array_to_binding[field.array] != u8::MAX {
                                    array_to_binding[field.array]
                                } else {
                                    let b = vertex_layout.binding_count;
                                    array_to_binding[field.array] = b;
                                    vertex_layout.strides[b as usize] = field.stride;
                                    raw_binding_starts[b as usize] = starts[field.array];
                                    vertex_layout.binding_count = b + 1;
                                    b
                                };
                                if vertex_layout.strides[binding as usize] == field.stride {
                                    vertex_layout.attrs[register] = (binding, format_code, field.offset);
                                    native_count = field.count;
                                }
                            }
                        }
                        attributes[register] = [starts[field.array], field.stride, format, native_count];
                    }
                }
                bytes
            }
        };
        if native {
            let dummy_binding = vertex_layout.binding_count;
            for &register in registers {
                if attributes[register][3] == 0 {
                    vertex_layout.has_dummy = true;
                    vertex_layout.attrs[register] = (dummy_binding, 0, 0);
                }
            }
        }
        // the arrays go in as slices, a flattened iterator has no length to
        // reserve by and pushes a word at a time
        let mut block = std::mem::take(&mut self.shading);
        let words = &mut block.words;
        words.clear();
        words.extend(unit.float_uniforms.as_flattened().iter().map(|value| value.to_bits()));
        for [count, start, step, _] in unit.int_uniforms {
            words.extend([count as u32, start as u32, step as i8 as u32, 0]);
        }
        words.extend([unit.bool_uniforms as u32, unit.entry_point, 0, 0]);
        words.extend(shading.semantics);
        words.extend([depth_map.scale.to_bits(), depth_map.offset.to_bits(), 0, 0]);
        let (x, y, width, height) = shading.viewport;
        words.extend([x, y, width, height].map(f32::to_bits));
        words.extend_from_slice(attributes.as_flattened());
        words.extend(defaults.as_flattened().iter().map(|value| value.to_bits()));
        let uniforms = self.stage_block(&mut block, SHADING_SIZE, self.storage_alignment);
        self.shading = block;
        let uniforms = uniforms?;

        // indices from the guest's arrays have 8 or 16 bits, and draws
        // seldom have more vertices, so they mostly go in at half the size,
        // the ring being memory the CPU writes past its caches. vertices in
        // a row need none
        let count = shading.primitives.count();
        let index_type = match shading.primitives {
            Primitives::Triangles(indices) if indices.iter().fold(0, |all, &index| all | index) > 0xFFFF => {
                Some(vk::IndexType::UINT32)
            }
            Primitives::Raw { order: RawOrder::InARow(_), .. } => None,
            _ => Some(vk::IndexType::UINT16),
        };
        let index_size = match index_type {
            Some(vk::IndexType::UINT32) => 4,
            Some(_) => 2,
            None => 0,
        };
        // the draw in between reads the vertices its own draw staged just
        // before, only its uniforms differ
        let index_bytes = (count * index_size) as u64;
        if let Some((batch, inputs, indices, were_kept, prev_layout, prev_offsets)) = self.twinned_inputs.filter(|_| self.pass == Pass::Twin) {
            if batch == self.batch && inputs.1 == input_bytes && indices.1 == index_bytes && were_kept == kept && prev_layout == vertex_layout {
                let ranges = [(program, PROGRAM_BYTES), (uniforms, SHADING_SIZE), inputs, indices];
                return Ok(ShadingStaged { ranges, index_type, kept, vertex_layout: prev_layout, vertex_offsets: prev_offsets });
            }
        }

        let inputs = match kept {
            true => 0,
            false => self.stage(input_bytes, self.storage_alignment)?,
        };
        let mut vertex_offsets = [0u64; 12];
        for b in 0..vertex_layout.binding_count as usize {
            vertex_offsets[b] = inputs + raw_binding_starts[b] as u64;
        }
        match shading.inputs {
            _ if kept => {}
            Inputs::Decoded(decoded) => {
                let staging = self.ring(inputs, input_bytes);
                // the inner loop copies a register at a time, simple enough to
                // run at memory speed, a vertex can have thousands of them
                let mut out = staging.as_chunks_mut::<16>().0.iter_mut();
                for input in decoded {
                    for &register in registers {
                        let Some(slot) = out.next() else { break };
                        let [x, y, z, w] = input[register].map(f32::to_le_bytes);
                        *slot = [x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3], z[0], z[1], z[2], z[3], w[0], w[1], w[2], w[3]];
                    }
                }
            }
            Inputs::Raw(raw) => {
                for (&(addr, len), &start) in raw.arrays.iter().zip(&starts) {
                    let bytes = memory.slice(addr, len as usize).ok_or("a vertex array is not in one piece")?;
                    self.ring(inputs + start as u64, len as u64).copy_from_slice(bytes);
                }
            }
        }

        let indices = self.stage(index_bytes, 4)?;
        let staging = self.ring(indices, index_bytes);
        match shading.primitives {
            Primitives::Triangles(triangles) if index_size == 4 => {
                for (out, index) in staging.as_chunks_mut::<4>().0.iter_mut().zip(triangles) {
                    *out = index.to_le_bytes();
                }
            }
            Primitives::Triangles(triangles) => {
                for (out, &index) in staging.as_chunks_mut::<2>().0.iter_mut().zip(triangles) {
                    *out = (index as u16).to_le_bytes();
                }
            }
            // the guest's indices less the first, which none is below
            Primitives::Raw { order: RawOrder::Indexed { bytes, short: true, first }, .. } => {
                for (out, index) in staging.as_chunks_mut::<2>().0.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *out = u16::from_le_bytes(*index).wrapping_sub(first as u16).to_le_bytes();
                }
            }
            Primitives::Raw { order: RawOrder::Indexed { bytes, short: false, first }, .. } => {
                for (out, &index) in staging.as_chunks_mut::<2>().0.iter_mut().zip(bytes) {
                    *out = (index as u16).wrapping_sub(first as u16).to_le_bytes();
                }
            }
            Primitives::Raw { order: RawOrder::InARow(_), .. } => {}
        }
        if self.pass == Pass::Twinned {
            self.twinned_inputs = Some((self.batch, (inputs, input_bytes), (indices, index_bytes), kept, vertex_layout, vertex_offsets));
        }
        let ranges = [(program, PROGRAM_BYTES), (uniforms, SHADING_SIZE), (inputs, input_bytes), (indices, index_bytes)];
        Ok(ShadingStaged { ranges, index_type, kept, vertex_layout, vertex_offsets })
    }

    /// where the heap has each of a draw's arrays, none when one of them is
    /// new or something wrote over it since it was last seen, the draw then
    /// staging them all in the ring. an array seen twice the same goes to
    /// the heap, which later batches read it from while memory has nothing
    /// written over it, as most of a title's models are, and the ring takes
    /// those a title writes each frame.
    fn kept<M: GpuMemory>(&mut self, memory: &mut M, raw: &RawInputs) -> Option<[u32; 12]> {
        // development switch: ZAKURO_NO_HEAP (debug.zakuro.no_heap on Android) stages every array in the ring
        static NO_HEAP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *NO_HEAP.get_or_init(|| std::env::var_os("ZAKURO_NO_HEAP").is_some()) {
            return None;
        }
        let mut starts = [0u32; 12];
        let mut kept = true;
        for (start, &(addr, len)) in starts.iter_mut().zip(&raw.arrays) {
            let key = (addr as u64) << 32 | len as u64;
            match self.arrays.get_mut(&key) {
                Some(seen) if memory.unchanged(addr, len, seen.watch) => match seen.at {
                    Some(at) => *start = at,
                    None => {
                        // from a word on and with a word after it, as in
                        // the ring
                        let (at, room) = (self.heap_used, (len.div_ceil(4) * 4 + 4) as u64);
                        let bytes = memory.slice(addr, len as usize).filter(|_| at + room <= HEAP_SIZE);
                        let Some(bytes) = bytes else {
                            kept = false;
                            continue;
                        };
                        // SAFETY: the heap is mapped for its whole size and
                        // the range is inside it, past what any batch reads
                        unsafe { std::slice::from_raw_parts_mut(self.heap.mapped.add(at as usize), len as usize) }.copy_from_slice(bytes);
                        self.heap_used = at + room;
                        seen.at = Some(at as u32);
                        *start = at as u32;
                    }
                },
                _ => {
                    // new or written over, watched from now on
                    match memory.watch(addr, len) {
                        Some(watch) => {
                            self.arrays.insert(key, Seen { watch, at: None });
                        }
                        None => {
                            self.arrays.remove(&key);
                        }
                    }
                    kept = false;
                }
            }
        }
        kept.then_some(starts)
    }

    pub(super) fn draw<M: GpuMemory>(&mut self, memory: &mut M, draw: &Draw) -> Result<(), String> {
        let pass = self.pass;
        if pass == Pass::Twin && !self.twins {
            return Ok(());
        }
        if pass != Pass::Twin {
            self.twinned_inputs = None;
        }
        let [left, bottom, right, top] = draw.scissor;
        let (left, bottom) = (left.max(0), bottom.max(0));
        let (right, top) = (right.min(draw.width as i32), top.min(draw.height as i32));
        let empty = match draw.geometry {
            Geometry::Placed { indices, .. } => indices.is_empty(),
            Geometry::Shaded(shading) => shading.primitives.triangles() == 0,
        };
        if empty || right <= left || top <= bottom {
            return Ok(());
        }
        // blocks used again add nothing to the ring, so a batch can run on
        // past where it used to be handed over, which moves when that
        // happens but not what is drawn
        if self.used > RING_FLUSH {
            self.submit()?;
        }
        if self.arrays.len() > MOST_ARRAYS {
            self.arrays.retain(|_, seen| seen.at.is_some());
        }
        // the batches reading the heap finish before it starts over, which
        // takes far more frames than are in flight
        if self.heap_used > HEAP_FLUSH || self.arrays.len() > MOST_ARRAYS / 2 {
            self.submit()?;
            self.wait()?;
            self.heap_used = 0;
            self.arrays.clear();
        }
        self.begin()?;

        // the rows of memory the draw can touch, window rows run up from the
        // bottom of the buffer
        let rows = ((draw.height as i32 - top) as u32, (draw.height as i32 - bottom) as u32);
        // titles draw both screens into one buffer, the bottom one into the
        // start of the top one's memory. a taller buffer over the same memory
        // takes the draw, its first rows of memory are the window's top rows,
        // so the window goes up by the rows it lacks
        let height = self.taller(draw.target, Kind::Color(draw.format), draw.width, draw.height);
        let height = match draw.depth {
            Some((addr, bytes)) if self.taller(addr, Kind::Depth(bytes), draw.width, draw.height) != height => draw.height,
            _ => height,
        };
        let raise = (height - draw.height) as i32;
        // what the draw replaces, in a buffer of its own height alone, where
        // its rows are the window's. a draw only into the twins leaves the
        // buffers themselves as they were
        let replaces = if raise == 0 && pass != Pass::Twin { replaces(draw) } else { Replaces::default() };
        // a flush looking one of them up drops what the other had checked
        let (color, depth) = loop {
            let size = (draw.width, height);
            let color = self.surface_rows(memory, draw.target, size, Kind::Color(draw.format), true, Some(rows), replaces.color, true)?;
            let depth = match draw.depth {
                Some((addr, bytes)) => Some(self.surface_rows(memory, addr, size, Kind::Depth(bytes), true, Some(rows), replaces.depth, true)?),
                None => None,
            };
            if self.surfaces[color].checked && depth.is_none_or(|d| self.surfaces[d].checked) {
                break (color, depth);
            }
        };
        let (bottom, top) = (bottom + raise, top + raise);
        // buffers it samples are read whole, then its own go whole or halved (none is halved
        // with the setting off)
        if self.half_bottom {
            for drawn in draw.textures.iter().flatten().filter_map(|bound| bound.drawn) {
                if let Some((source, _)) = self.texture_source(&drawn) {
                    self.unhalve(source)?;
                }
            }
        }
        self.halve_for_draw(color, depth)?;

        // frame interpolation draws it into the twins of its buffers too, the
        // draw in between where it moved, as it is where its buffers or what
        // it reads have twins, which hold the picture in between
        let twinned = self.twins
            && match pass {
                Pass::Real => {
                    self.surfaces[color].twinned
                        || depth.is_some_and(|depth| self.surfaces[depth].twinned)
                        || draw.textures.iter().flatten().filter_map(|bound| bound.drawn).any(|drawn| self.reads_twin(&drawn))
                }
                Pass::Twinned | Pass::Twin => true,
            };
        if twinned {
            // what the buffers hold before the draw, the title's own goes
            // into them first
            let made = self.make_twin(color).and_then(|()| depth.map_or(Ok(()), |depth| self.make_twin(depth)));
            if let Err(error) = made {
                log::error!("the GPU could not draw the pictures in between, {error}");
                self.set_twins(false);
                if pass == Pass::Twin {
                    return Ok(());
                }
            }
        }
        let twinned = twinned && self.twins;
        // drawn here as the title made it, and into the twins here or in the
        // draw in between that follows
        let real = pass != Pass::Twin;
        let twin = twinned && pass != Pass::Twinned;

        self.draw_target = Some(color);
        let mut views = [self.blank.view; 3];
        let mut twin_views = [self.blank.view; 3];
        let mut samplers = [vk::Sampler::null(); 3];
        let mut enabled = 0;
        let mut direct = [false; 3];
        for (unit, bound) in draw.textures.iter().enumerate() {
            match bound {
                Some(bound) => {
                    let filtering = match bound.drawn {
                        Some(drawn) => {
                            match self.direct_source(&drawn, color) {
                                Some(source) => {
                                    // sampled where it was drawn, as the copy would have been taken
                                    // here; a fill still waiting clears it first
                                    if self.surfaces[source].pending_clear.iter().any(Option::is_some) {
                                        self.end_rendering();
                                        self.materialize_clear(source, false);
                                        self.materialize_clear(source, true);
                                        self.uploads = true;
                                    }
                                    views[unit] = self.surface_view(source, false);
                                    twin_views[unit] = self.surface_view(source, true);
                                    if twin && !self.surfaces[source].twinned && !self.twin_reads.contains(&source) {
                                        self.twin_reads.push(source);
                                    }
                                    direct[unit] = true;
                                    self.direct_samples += 1;
                                    if self.timing.is_some() {
                                        COPY_KINDS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    }
                                }
                                None => {
                                    if real {
                                        views[unit] = self.copy_texture(&drawn, bound, false)?;
                                    }
                                    if twin {
                                        twin_views[unit] = self.copy_texture(&drawn, bound, true)?;
                                    }
                                }
                            }
                            Filtering::of(bound)
                        }
                        None => {
                            let (view, picture) = self.texture(bound)?;
                            (views[unit], twin_views[unit]) = (view, view);
                            match picture {
                                Some(smallest) => Filtering::picture(bound, smallest),
                                None => Filtering::of(bound),
                            }
                        }
                    };
                    samplers[unit] = self.sampler(filtering)?;
                    enabled |= 1 << unit;
                }
                None => samplers[unit] = self.sampler(Filtering::OFF)?,
            }
        }
        let read = Read { light: draw.lighting.map_or(0, Lighting::tables_read), procedural: draw.proctex, fog: draw.fog };
        let tables = match draw.lighting.is_some() || draw.proctex || draw.fog {
            true => self.tables(draw.tables, draw.proctex_tables, draw.fog_table, read)?,
            false => 0,
        };

        let (width, height) = (draw.width as f32, draw.height as f32);
        let depth_map = draw.depth_map;
        self.collect();
        let (vertex_count, (vertex_offset, index_offset), shaded, (vertex, translating)) = match draw.geometry {
            Geometry::Placed { vertices, indices } => {
                let offsets = self.place(vertices, indices, (width, height), depth_map)?;
                (indices.len(), offsets, None, (VertexStage::Placed, false))
            }
            Geometry::Shaded(shading) => {
                let staged = self.stage_shading(memory, shading, depth_map)?;
                (shading.primitives.count(), (0, 0), Some(staged), self.vertex_stage(shading))
            }
        };
        let topology = match draw.geometry {
            Geometry::Shaded(shading) => shading.primitives.topology(),
            Geometry::Placed { .. } => vk::PrimitiveTopology::TRIANGLE_LIST,
        };


        let r = draw.registers;
        let mut block = std::mem::take(&mut self.uniforms);
        let words = &mut block.words;
        words.clear();
        for base in STAGE_REGISTERS {
            words.extend([r[base], r[base + 1], r[base + 2], r[base + 3], r[base + 4], 0, 0, 0]);
        }
        let texture_config = (r[REG_TEXTURE_CONFIG] & !7) | enabled;
        words.extend([r[REG_UPDATE_BUFFER], r[REG_BUFFER_COLOR], r[REG_ALPHA_TEST], texture_config]);
        // a texture drawn into a squeezed buffer is read at half its u, where the left half
        // holds it, 0 standing for 1
        let u_scales: [u32; 3] = std::array::from_fn(|unit| {
            let source = draw.textures[unit].as_ref().and_then(|bound| bound.drawn).and_then(|drawn| self.texture_source(&drawn));
            if source.is_some_and(|(i, _)| self.squeezed(i)) { 0.5f32.to_bits() } else { 0 }
        });
        for (unit, base) in TEXTURE_UNIT_BASES.into_iter().enumerate() {
            words.extend([r[base + 2], r[base], u_scales[unit], direct[unit] as u32]);
        }
        let depth_flags = depth_map.w_buffer as u32 | (shaded.is_some() as u32) << 1;
        // the depth map goes through the viewport where it fits, and what
        // the CPU placed carries its depth in its position, so the fragment
        // shader leaves depth alone and the GPU skips what is hidden before
        // shading it. a w-buffer is not linear on the screen, the fragment
        // shader works that out as before
        let mapped = (depth_map.offset, depth_map.offset - depth_map.scale);
        let (writes_depth, depth_range) = match draw.geometry {
            _ if depth_map.w_buffer => (true, (0.0, 1.0)),
            Geometry::Placed { .. } => (false, (0.0, 1.0)),
            Geometry::Shaded(_) if [mapped.0, mapped.1].iter().all(|d| (0.0..=1.0).contains(d)) => (false, mapped),
            Geometry::Shaded(_) => (true, (0.0, 1.0)),
        };
        words.extend([depth_flags, draw.lighting.is_some() as u32, depth_map.scale.to_bits(), depth_map.offset.to_bits()]);
        match draw.lighting {
            Some(lighting) => lighting.pack(words),
            None => words.resize(UNIFORM_WORDS - PROCTEX_WORDS - FOG_WORDS, 0),
        }
        let procedural = [
            proctex::REG_CONFIG,
            proctex::REG_CONFIG + 1,
            proctex::REG_CONFIG + 2,
            proctex::REG_CONFIG + 3,
            proctex::REG_CONFIG + 4,
            proctex::REG_CONFIG + 5,
        ];
        words.extend(procedural.map(|register| r[register]));
        words.extend([0, 0]);
        words.extend([r[fog::REG_COLOR], 0, 0, 0]);
        let uniform_offset = self.stage_block(&mut block, UNIFORM_SIZE, self.uniform_alignment);
        self.uniforms = block;
        let uniform_offset = uniform_offset?;

        // what the draw may change
        let color_mask = if r[REG_COLOR_BUFFER_WRITE] != 0 { (r[REG_DEPTH_COLOR_MASK] >> 8) & 0xF } else { 0 };
        let mask = r[REG_DEPTH_COLOR_MASK];
        let writable = r[REG_DEPTH_STENCIL_WRITE] != 0;
        let depth_test = mask & 1 != 0;
        let depth_write = writable && mask & (1 << 12) != 0;
        // the stencil's operations apply with its test's bit clear too, the
        // test then passing always, see Stencil::read
        let stencil_test = draw.depth.is_some_and(|(_, bytes)| bytes == 4) && super::Stencil::read(r, writable).is_some();
        let stencil_compare = match r[REG_STENCIL_TEST] & 1 {
            0 => r[REG_STENCIL_TEST] & !0x70 | 0x10,
            _ => r[REG_STENCIL_TEST],
        };
        // only the bits compile_pipeline reads, so draws that differ
        // elsewhere share a pipeline
        let blend = (r[REG_COLOR_OPERATION] & 0x100 != 0).then_some(r[REG_BLEND_FUNC] & 0xFFFF_0707);
        let mut logic_op = LogicOp::read(r);
        let mut color_mask = color_mask;
        if !self.logic_ops {
            // without logic ops, a draw that keeps the colors can still just
            // not write them
            if logic_op == Some(LogicOp::Noop) {
                color_mask = 0;
            }
            logic_op = None;
        }
        // only the bits the shader reads, so draws that differ elsewhere
        // share a pipeline
        let mut fragment = [0u32; FRAGMENT_CONSTANTS];
        for (i, base) in STAGE_REGISTERS.into_iter().enumerate() {
            fragment[i] = r[base] & 0x0FFF_0FFF;
            fragment[6 + i] = r[base + 1] & 0x0077_7FFF;
            fragment[12 + i] = r[base + 2] & 0x000F_000F;
            fragment[18 + i] = r[base + 4] & 0x0003_0003;
        }
        fragment[24] = r[REG_UPDATE_BUFFER] & 0xFF00;
        // experiments 512 (no texture sampling) and 1024 (no fragment lighting), for measuring
        let shading_experiment = crate::EXPERIMENT.load(std::sync::atomic::Ordering::Relaxed);
        fragment[25] = if shading_experiment & 512 != 0 { 0 } else { texture_config & 0x2707 };
        // lighting on, and its shape (B05), so the light loop and the lookups compile away.
        // experiment 131072 leaves the shape out (on alone, as before), for A/B measurements
        if let Some(lighting) = draw.lighting.filter(|_| shading_experiment & 1024 == 0) {
            (fragment[26], fragment[30]) = if shading_experiment & 131072 != 0 { (1, 0) } else { lighting.shape() };
        }
        // experiment 256: alpha-tested draws compiled without the test (no discard)
        let no_alpha_test = crate::EXPERIMENT.load(std::sync::atomic::Ordering::Relaxed) & 256 != 0;
        fragment[27] = if no_alpha_test { 0 } else { r[REG_ALPHA_TEST] & 0x71 };
        fragment[28] = depth_flags | ((writes_depth as u32) * WRITES_DEPTH);
        // what stands in for a translated program's pipeline, the
        // interpreter, has the program staged and bound all the same. what
        // is dynamic is set below rather than held by the pipeline
        let dynamic = self.dynamic;
        let key = PipelineKey {
            blend: blend.filter(|_| !dynamic.blend),
            logic_op: logic_op.filter(|_| !dynamic.logic_op),
            mask: if dynamic.blend { 0xF } else { color_mask },
            depth: depth.is_some(),
            vertex,
            fragment,
        };
        let (pipeline, translated) = self.pipeline_for(key, translating)?;

        self.mark(Work::Draw, false);
        if self.uploads {
            self.end_rendering();
            self.barrier();
            self.uploads = false;
        }
        if real && (self.twin_reads.contains(&color) || depth.is_some_and(|depth| self.twin_reads.contains(&depth))) {
            // a twin draw waiting samples this surface as it is now
            self.end_rendering();
        }
        if real {
            if self.rendering != Some((color, depth)) {
                self.end_rendering();
                self.barrier();
                self.begin_rendering(color, depth);
            }
            if color_mask != 0 {
                self.surfaces[color].drew(rows);
                self.surfaces[color].guard_writes(memory);
                self.overdrawn(color, rows, depth);
            }
            if let Some(depth) = depth {
                if depth_write || (stencil_test && writable) {
                    self.surfaces[depth].drew(rows);
                    self.overdrawn(depth, rows, Some(color));
                    // only depth, which titles read to tell what is in view.
                    // Super Mario 3D Land reads small color buffers back on
                    // loading a course and stalls on what the GPU drew there,
                    // it goes on with them as memory holds them
                    self.surfaces[depth].guard(memory);
                    self.surfaces[depth].guard_writes(memory);
                }
            }
        }
        if twin {
            if color_mask != 0 {
                self.surfaces[color].twin_changed();
            }
            if let Some(depth) = depth.filter(|_| depth_write || (stencil_test && writable)) {
                self.surfaces[depth].twin_changed();
            }
        }

        // a buffer upside down has the window's rows run from its top, a
        // viewport of negative height turning clip space over, and the
        // triangles that turns over cull as they would the right way up.
        // the CPU placed its vertices that way already
        let flip = super::upside_down(draw.registers) && matches!(draw.geometry, Geometry::Shaded(_));
        // where the PICA's viewport puts clip space, for what the GPU
        // shades, the whole target for what the CPU placed on it
        let (x, y, viewport_width, viewport_height) = match draw.geometry {
            Geometry::Shaded(shading) if flip => {
                let (x, y, width, viewport_height) = shading.viewport;
                (x, height - y, width, -viewport_height)
            }
            Geometry::Shaded(shading) => shading.viewport,
            Geometry::Placed { .. } => (0.0, 0.0, width, height),
        };
        let y = y + raise as f32;
        let cull = match draw.geometry {
            Geometry::Shaded(shading) if shading.cull == 1 && !flip => vk::CullModeFlags::FRONT,
            Geometry::Shaded(shading) if shading.cull != 0 && !flip => vk::CullModeFlags::BACK,
            Geometry::Shaded(shading) if shading.cull == 1 => vk::CullModeFlags::BACK,
            Geometry::Shaded(shading) if shading.cull != 0 => vk::CullModeFlags::FRONT,
            _ => vk::CullModeFlags::NONE,
        };
        let scale = self.surface_scale(color);
        let experiment = crate::EXPERIMENT.load(std::sync::atomic::Ordering::Relaxed);
        let skip = experiment != 0
            && ((experiment & 1 != 0 && r[REG_ALPHA_TEST] & 1 != 0)
                || (experiment & 4 != 0 && r[REG_COLOR_OPERATION] & 0x100 != 0)
                || (experiment & 8 != 0 && depth.is_some()));
        if let Some(timing) = self.timing.as_mut() {
            let (early, reads) = fragment_shortcuts(&fragment);
            let class = (fragment[27] & 1 != 0, fragment[26] != 0, early, reads, fragment[25] & 0x407);
            let sample: [u32; 18] = std::array::from_fn(|i| fragment[i]);
            timing.shortcuts.entry(class).or_insert((0, sample)).0 += 1;
            if let Some(lighting) = draw.lighting {
                *timing.lightings.entry(lighting.summary()).or_default() += 1;
            }
        }
        if let (Some(timing), Geometry::Placed { vertices, indices }) = (self.timing.as_mut(), draw.geometry) {
            let n = scale as f64;
            let area: f64 = indices
                .chunks_exact(3)
                .map(|t| {
                    let (a, b, c) = (&vertices[t[0] as usize], &vertices[t[1] as usize], &vertices[t[2] as usize]);
                    (((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)) as f64).abs() * 0.5
                })
                .sum::<f64>()
                * n
                * n;
            let class = (r[REG_ALPHA_TEST] & 1 != 0, blend.is_some(), fragment[25] & 0x407, fragment[26] != 0);
            let entry = timing.areas.entry(class).or_default();
            entry.0 += 1;
            entry.1 += (indices.len() / 3) as u64;
            entry.2 += area;
        }
        // a draw into a squeezed buffer goes into its left half, see squeezed
        let squeeze = if self.squeezed(color) { 2 } else { 1 };
        let recorded = Recorded {
            skip,
            color,
            depth,
            pipeline,
            viewport: vk::Viewport {
                x: x * scale as f32 / squeeze as f32,
                y: y * scale as f32,
                width: viewport_width * scale as f32 / squeeze as f32,
                height: viewport_height * scale as f32,
                min_depth: depth_range.0,
                max_depth: depth_range.1,
            },
            // experiments 4096 (every draw to one pixel) and 8192 (to its left half): what is
            // left without the fragments, and whether the time follows them
            scissor: match experiment & (4096 | 8192) {
                0 => vk::Rect2D {
                    offset: vk::Offset2D { x: left * scale as i32 / squeeze, y: bottom * scale as i32 },
                    extent: vk::Extent2D { width: (right - left) as u32 * scale / squeeze as u32, height: (top - bottom) as u32 * scale },
                },
                e if e & 4096 != 0 => vk::Rect2D { offset: vk::Offset2D { x: left * scale as i32, y: bottom * scale as i32 }, extent: vk::Extent2D { width: 1, height: 1 } },
                _ => vk::Rect2D {
                    offset: vk::Offset2D { x: left * scale as i32, y: bottom * scale as i32 },
                    extent: vk::Extent2D { width: ((right - left) as u32 * scale / 2).max(1), height: (top - bottom) as u32 * scale },
                },
            },
            cull,
            // with the test off the PICA still writes depth, which Vulkan
            // only does while testing
            depth_test: depth.is_some() && (depth_test || depth_write),
            depth_compare: if depth_test { COMPARES[((mask >> 4) & 7) as usize] } else { vk::CompareOp::ALWAYS },
            // experiment 64: alpha-tested draws keep their depth test but write no depth
            depth_write: depth.is_some() && depth_write && !(experiment & 64 != 0 && r[REG_ALPHA_TEST] & 1 != 0),
            stencil_test,
            stencil: (stencil_compare, r[REG_STENCIL_OP]),
            writable,
            blend_constants: r[REG_BLEND_COLOR].to_le_bytes().map(|c| c as f32 / 255.0),
            blend,
            color_mask,
            logic_op,
            views,
            samplers,
            uniforms: uniform_offset,
            tables,
            shaded,
            translated,
            placed: (vertex_offset, index_offset),
            count: vertex_count as u32,
            topology,
        };
        if real {
            self.record(&recorded);
        }
        if twin {
            self.twin_draws.push(Recorded { views: twin_views, ..recorded });
        }
        Ok(())
    }

    /// records a draw, inside the rendering into its buffers or their twins.
    fn record(&mut self, recorded: &Recorded) {
        let r = recorded;
        let image_infos: [[vk::DescriptorImageInfo; 1]; 3] = std::array::from_fn(|unit| {
            [vk::DescriptorImageInfo::default()
                .sampler(r.samplers[unit])
                .image_view(r.views[unit])
                .image_layout(vk::ImageLayout::GENERAL)]
        });
        let uniform_info = [vk::DescriptorBufferInfo::default().buffer(self.ring.buffer).offset(r.uniforms).range(UNIFORM_SIZE)];
        let tables_info = [vk::DescriptorBufferInfo::default().buffer(self.ring.buffer).offset(r.tables).range(TABLES_SIZE)];
        let vertex_infos = r.shaded.map(|staged| {
            let mut infos = staged
                .ranges
                .map(|(offset, range)| [vk::DescriptorBufferInfo::default().buffer(self.ring.buffer).offset(offset).range(range)]);
            // the inputs, the heap's or the ring's
            if staged.kept {
                infos[2][0] = infos[2][0].buffer(self.heap.buffer);
            }
            infos
        });
        // what each binding takes, the ones a draw the CPU placed lacks
        // left as they were
        let mut bound: [Option<[u64; 3]>; BINDINGS] = [None; BINDINGS];
        for (slot, (&view, &sampler)) in bound.iter_mut().zip(r.views.iter().zip(&r.samplers)) {
            *slot = Some([vk::Handle::as_raw(view), vk::Handle::as_raw(sampler), 0]);
        }
        bound[3] = Some([vk::Handle::as_raw(self.ring.buffer), r.uniforms, UNIFORM_SIZE]);
        bound[4] = Some([vk::Handle::as_raw(self.ring.buffer), r.tables, TABLES_SIZE]);
        if let Some(infos) = &vertex_infos {
            for (slot, [info]) in bound[5..].iter_mut().zip(&infos[..3]) {
                *slot = Some([vk::Handle::as_raw(info.buffer), info.offset, info.range]);
            }
        }
        // a set holds only what it was written, so without pushes a change writes every binding
        // the draw has, and forgets the ones it lacks
        if !self.pushes && bound.iter().zip(&self.pushed).any(|(key, pushed)| key.is_some() && key != pushed) {
            self.pushed = [None; BINDINGS];
        }
        let mut writes = [vk::WriteDescriptorSet::default(); BINDINGS];
        let mut count = 0;
        for (binding, (key, pushed)) in bound.into_iter().zip(self.pushed.iter_mut()).enumerate() {
            if key.is_none() || key == *pushed {
                continue;
            }
            *pushed = key;
            let write = vk::WriteDescriptorSet::default().dst_binding(binding as u32);
            writes[count] = match (binding, &vertex_infos) {
                (0..=2, _) => write.descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&image_infos[binding]),
                (3, _) => write.descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&uniform_info),
                (4, _) => write.descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&tables_info),
                (_, Some(infos)) => write.descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&infos[binding - 5]),
                (_, None) => unreachable!("bound only for a draw the GPU shades"),
            };
            count += 1;
        }
        let writes = &writes[..count];
        let commands = self.commands;
        let face = vk::StencilFaceFlags::FRONT_AND_BACK;
        let (test, op) = r.stencil;
        let stencil_op = |raw: u32| vk::StencilOp::from_raw((raw & 7) as i32);
        let v = r.viewport;
        let (offset, extent) = (r.scissor.offset, r.scissor.extent);
        let set = Set {
            pipeline: Some(r.pipeline),
            viewport: Some([v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits)),
            cull: Some(r.cull),
            topology: Some(r.topology),
            scissor: Some([offset.x, offset.y, extent.width as i32, extent.height as i32]),
            depth_test: Some(r.depth_test),
            depth_compare: Some(r.depth_compare),
            depth_write: Some(r.depth_write),
            stencil: Some((r.stencil_test, test, op, r.writable)),
            blend_constants: Some(r.blend_constants.map(f32::to_bits)),
            blend: Some((r.blend, r.color_mask)),
            logic_op: Some(r.logic_op),
            vertex_layout: if r.translated && self.vertex_input_state.is_some() {
                r.shaded.map(|s| s.vertex_layout)
            } else {
                None
            },
        };
        let last = std::mem::replace(&mut self.set, set);
        // SAFETY: recording inside rendering, with everything the draw
        // reads staged in the ring and every image in the general layout
        unsafe {
            let device = &self.device;
            if last.pipeline != set.pipeline {
                device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::GRAPHICS, r.pipeline);
            }
            if last.viewport != set.viewport {
                device.cmd_set_viewport(commands, 0, &[r.viewport]);
            }
            if last.cull != set.cull {
                device.cmd_set_cull_mode(commands, r.cull);
            }
            if last.topology != set.topology {
                device.cmd_set_primitive_topology(commands, r.topology);
            }
            if last.scissor != set.scissor {
                device.cmd_set_scissor(commands, 0, &[r.scissor]);
            }
            if last.depth_test != set.depth_test {
                device.cmd_set_depth_test_enable(commands, r.depth_test);
            }
            if last.depth_compare != set.depth_compare {
                device.cmd_set_depth_compare_op(commands, r.depth_compare);
            }
            if last.depth_write != set.depth_write {
                device.cmd_set_depth_write_enable(commands, r.depth_write);
            }
            if last.stencil != set.stencil {
                device.cmd_set_stencil_test_enable(commands, r.stencil_test);
                device.cmd_set_stencil_op(
                    commands,
                    face,
                    stencil_op(op),
                    stencil_op(op >> 8),
                    stencil_op(op >> 4),
                    COMPARES[((test >> 4) & 7) as usize],
                );
                device.cmd_set_stencil_compare_mask(commands, face, (test >> 24) & 0xFF);
                device.cmd_set_stencil_write_mask(commands, face, if r.writable { (test >> 8) & 0xFF } else { 0 });
                device.cmd_set_stencil_reference(commands, face, (test >> 16) & 0xFF);
            }
            if last.blend_constants != set.blend_constants {
                device.cmd_set_blend_constants(commands, &r.blend_constants);
            }
            if let Some(state) = &self.blend_state {
                if last.blend != set.blend {
                    state.cmd_set_color_blend_enable(commands, 0, &[r.blend.is_some().into()]);
                    state.cmd_set_color_blend_equation(commands, 0, &[blend_equation(r.blend.unwrap_or(0))]);
                    state.cmd_set_color_write_mask(commands, 0, &[vk::ColorComponentFlags::from_raw(r.color_mask)]);
                }
                if let Some(ops) = self.logic_op_state.as_ref().filter(|_| last.logic_op != set.logic_op) {
                    state.cmd_set_logic_op_enable(commands, r.logic_op.is_some());
                    ops.cmd_set_logic_op(commands, r.logic_op.map_or(vk::LogicOp::COPY, self::logic_op));
                }
            }
            if let (Some(vi), Some(layout)) = (&self.vertex_input_state, set.vertex_layout) {
                if last.vertex_layout != set.vertex_layout {
                    let mut bindings = [vk::VertexInputBindingDescription2EXT::default(); 13];
                    let b_count = layout.binding_count as usize;
                    for b in 0..b_count {
                        bindings[b] = vk::VertexInputBindingDescription2EXT::default()
                            .binding(b as u32)
                            .stride(layout.strides[b])
                            .input_rate(vk::VertexInputRate::VERTEX)
                            .divisor(1);
                    }
                    let total_bindings = if layout.has_dummy {
                        bindings[b_count] = vk::VertexInputBindingDescription2EXT::default()
                            .binding(b_count as u32)
                            .stride(0)
                            .input_rate(vk::VertexInputRate::VERTEX)
                            .divisor(1);
                        b_count + 1
                    } else {
                        b_count
                    };
                    let mut attrs = [vk::VertexInputAttributeDescription2EXT::default(); 16];
                    let mut a_count = 0;
                    for reg in 0..16usize {
                        if layout.declared & (1 << reg) != 0 {
                            let (binding, fmt_code, offset) = layout.attrs[reg];
                            attrs[a_count] = vk::VertexInputAttributeDescription2EXT::default()
                                .location(reg as u32)
                                .binding(binding as u32)
                                .format(self.vertex_formats[fmt_code as usize])
                                .offset(offset);
                            a_count += 1;
                        }
                    }
                    vi.cmd_set_vertex_input(commands, &bindings[..total_bindings], &attrs[..a_count]);
                }
            }
            if !writes.is_empty() {
                if let Err(error) = self.bind_descriptors(commands, vk::PipelineBindPoint::GRAPHICS, self.layout, writes) {
                    // drawn with another draw's descriptors would be wrong: left out, and the
                    // batch fails
                    self.unbound.get_or_insert(error);
                    return;
                }
            }
            let device = &self.device;
            self.draws += 1;
            if let Some(target) = self.timing.as_ref().and_then(|timing| timing.current_target) {
                if let Some(timing) = &mut self.timing {
                    timing.per_target.entry(target).or_default().2 += 1;
                    *timing.vertices.entry(target).or_default() += r.count as u64;
                }
            }
            match vertex_infos {
                _ if r.skip => {}
                Some(infos) => {
                    if let (true, Some(staged)) = (r.translated && self.vertex_input_state.is_some(), r.shaded) {
                        let layout = staged.vertex_layout;
                        let b_count = layout.binding_count as usize;
                        let total_bindings = b_count + usize::from(layout.has_dummy);
                        if total_bindings > 0 {
                            let source = if staged.kept { self.heap.buffer } else { self.ring.buffer };
                            let mut vb_buffers = [source; 13];
                            let mut vb_offsets = [0u64; 13];
                            vb_offsets[..b_count].copy_from_slice(&staged.vertex_offsets[..b_count]);
                            if layout.has_dummy {
                                vb_buffers[b_count] = self.ring.buffer;
                                vb_offsets[b_count] = 0;
                            }
                            device.cmd_bind_vertex_buffers(commands, 0, &vb_buffers[..total_bindings], &vb_offsets[..total_bindings]);
                        }
                    }
                    match r.shaded.and_then(|staged| staged.index_type) {
                        Some(index_type) => {
                            device.cmd_bind_index_buffer(commands, self.ring.buffer, infos[3][0].offset, index_type);
                            device.cmd_draw_indexed(commands, r.count, 1, 0, 0, 0);
                        }
                        None => device.cmd_draw(commands, r.count, 1, 0, 0),
                    }
                }
                None => {
                    device.cmd_bind_vertex_buffers(commands, 0, &[self.ring.buffer], &[r.placed.0]);
                    device.cmd_bind_index_buffer(commands, self.ring.buffer, r.placed.1, vk::IndexType::UINT32);
                    device.cmd_draw_indexed(commands, r.count, 1, 0, 0, 0);
                }
            }
        }
    }

    /// Record the original standalone clear, with ordering before and after it.
    /// Callers close rendering first. A clear can outlive the batch it was asked in (see
    /// submit), so this begins one when none is recording.
    fn materialize_clear(&mut self, index: usize, twin: bool) {
        if self.surfaces[index].pending_clear[usize::from(twin)].is_none() {
            return;
        }
        if let Err(error) = self.begin() {
            log::error!("the GPU could not clear a buffer, {error}");
            return;
        }
        let Some(clear) = self.surfaces[index].pending_clear[usize::from(twin)].take() else { return };
        count_clear(0, &self.surfaces[index], self.surface_scale(index));
        self.barrier();
        self.mark(Work::Fill, false);
        let s = &self.surfaces[index];
        let image = match (twin, &s.half) {
            (true, _) => s.twin.as_ref().expect("pending twin image").image,
            (false, Some(half)) if s.halved => half.image,
            (false, _) => s.image.image,
        };
        let aspect = match clear {
            PendingClear::Color(_) => vk::ImageAspectFlags::COLOR,
            PendingClear::Depth(_) => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        };
        let range = [vk::ImageSubresourceRange::default().aspect_mask(aspect).level_count(1).layer_count(1)];
        // SAFETY: recording outside rendering; this physical image is in GENERAL.
        unsafe {
            match clear {
                PendingClear::Color(value) => self.device.cmd_clear_color_image(self.commands, image, vk::ImageLayout::GENERAL, &value, &range),
                PendingClear::Depth(value) => self.device.cmd_clear_depth_stencil_image(self.commands, image, vk::ImageLayout::GENERAL, &value, &range),
            }
        }
        self.unfenced = true;
        self.uploads = true;
    }

    /// clears waiting on the surfaces (or twins) whose images are these, as materialize_clears does
    /// for all of them.
    fn materialize_clears_of(&mut self, images: &[vk::Image]) {
        let waiting: Vec<(usize, bool)> = self
            .surfaces
            .iter()
            .enumerate()
            .flat_map(|(i, s)| {
                let real = (s.pending_clear[0].is_some() && images.contains(&s.image.image)).then_some((i, false));
                let twin = (s.pending_clear[1].is_some() && s.twin.as_ref().is_some_and(|t| images.contains(&t.image))).then_some((i, true));
                [real, twin]
            })
            .flatten()
            .collect();
        if waiting.is_empty() {
            return;
        }
        self.end_rendering();
        for (index, twin) in waiting {
            self.materialize_clear(index, twin);
        }
    }

    fn materialize_clears(&mut self) {
        if !self.surfaces.iter().any(|s| s.pending_clear.iter().any(Option::is_some)) { return; }
        self.end_rendering();
        for index in 0..self.surfaces.len() {
            self.materialize_clear(index, false);
            self.materialize_clear(index, true);
        }
    }

    fn attachment_clear(&mut self, view: vk::ImageView, extent: vk::Extent2D) -> Option<PendingClear> {
        let (index, twin) = self.surfaces.iter().enumerate().find_map(|(i, s)| {
            if s.image.view == view || s.half.as_ref().is_some_and(|h| s.halved && h.view == view) { Some((i, false)) }
            else if s.twin.as_ref().is_some_and(|t| t.view == view) { Some((i, true)) }
            else { None }
        })?;
        let (s, scale) = (&self.surfaces[index], self.surface_scale(index));
        if extent.width != s.width * scale || extent.height != s.height * scale {
            self.materialize_clear(index, twin);
            self.barrier();
            return None;
        }
        let clear = self.surfaces[index].pending_clear[usize::from(twin)].take();
        if clear.is_some() {
            count_clear(1, &self.surfaces[index], scale);
        }
        clear
    }

    fn begin_rendering(&mut self, color: usize, depth: Option<usize>) {
        self.mark_pass(color, depth.is_some());
        // a halved color buffer has its depth buffer halved too, see halve_for_draw
        let view = |s: &Surface| match &s.half {
            Some(half) if s.halved => half.view,
            _ => s.image.view,
        };
        let views = (view(&self.surfaces[color]), depth.map(|d| view(&self.surfaces[d])));
        self.begin_rendering_into(color, views.0, views.1, self.surface_scale(color));
        self.rendering = Some((color, depth));
    }

    /// begins rendering into views the size of a color surface at a scale, its own
    /// image and its depth surface's, their twins, or their half-scale images.
    fn begin_rendering_into(&mut self, color: usize, color_view: vk::ImageView, depth_view: Option<vk::ImageView>, scale: u32) {
        self.renderings += 1;
        let surface = &self.surfaces[color];
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width: surface.width * scale, height: surface.height * scale },
        };
        let color_clear = self.attachment_clear(color_view, area.extent);
        let depth_clear = depth_view.and_then(|view| self.attachment_clear(view, area.extent));
        let attachment = |view: vk::ImageView, clear: Option<PendingClear>| {
            vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(if clear.is_some() { vk::AttachmentLoadOp::CLEAR } else { vk::AttachmentLoadOp::LOAD })
                .clear_value(clear.map_or_else(vk::ClearValue::default, PendingClear::value))
                .store_op(vk::AttachmentStoreOp::STORE)
        };
        let colors = [attachment(color_view, color_clear)];
        let drop_depth = crate::EXPERIMENT.load(std::sync::atomic::Ordering::Relaxed) & 2 != 0;
        let depth_attachment = depth_view.map(|view| {
            let info = attachment(view, depth_clear);
            if drop_depth { info.store_op(vk::AttachmentStoreOp::DONT_CARE) } else { info }
        });
        let mut info = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&colors);
        if let Some(depth_attachment) = &depth_attachment {
            info = info.depth_attachment(depth_attachment).stencil_attachment(depth_attachment);
        }
        // SAFETY: recording, outside rendering, with images in the general
        // layout
        self.unfenced = true;
        unsafe { self.device.cmd_begin_rendering(self.commands, &info) };
    }

    /// runs what the batch recorded and writes everything it drew back to
    /// guest memory.
    pub(crate) fn flush<M: GpuMemory>(&mut self, memory: &mut M) -> Result<(), String> {
        self.materialize_clears();
        let _timed = crate::timed(5);
        let dirty = (0..self.surfaces.len()).filter(|&i| self.surfaces[i].dirty.is_some()).collect();
        let t = std::time::Instant::now();
        let done = self.write_back(memory, dirty);
        note_caller(Caller::Flush, t);
        done?;
        self.submit()?;
        self.wait()
    }

    /// lets go of what the GPU drew that guest memory lacks, memory having
    /// been put back as a saved state had it. each buffer takes memory's
    /// bytes at its next use.
    pub(crate) fn forget(&mut self) {
        self.materialize_clears();
        // the heap starts over before the next draw
        self.arrays.clear();
        self.heap_used = HEAP_SIZE;
        for surface in &mut self.surfaces {
            surface.untwin();
            surface.halved = false;
            surface.shadow.clear();
            surface.pixel = None;
            surface.watch = None;
            surface.dirty = None;
            surface.guarded = None;
            surface.write_guarded = None;
            surface.cleared = None;
            surface.stale = None;
            surface.checked = false;
            surface.replaced();
        }
    }

    /// makes guest memory right over a range something other than a draw
    /// is about to read or write, what the GPU drew there comes down, and
    /// the next draw looks at the memory again.
    pub(crate) fn sync<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32) -> Result<(), String> {
        self.sync_where(memory, addr, len, |_| true)
    }

    /// the same over the depth buffers alone, for the CPU reading where a
    /// depth buffer was drawn. the color buffers there it reads as memory
    /// holds them, see draw, even over memory a depth buffer had before.
    pub(crate) fn sync_depth<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32) -> Result<(), String> {
        self.sync_where(memory, addr, len, |surface| matches!(surface.kind, Kind::Depth(_)))
    }

    fn sync_where<M: GpuMemory>(
        &mut self,
        memory: &mut M,
        addr: u32,
        len: u32,
        kept: impl Fn(&Surface) -> bool,
    ) -> Result<(), String> {
        let overlapping: Vec<usize> =
            (0..self.surfaces.len()).filter(|&i| kept(&self.surfaces[i]) && self.surfaces[i].overlaps(addr, len)).collect();
        let dirty: Vec<usize> = overlapping.iter().copied().filter(|&i| self.surfaces[i].dirty_overlaps(addr, len)).collect();
        self.log_write_back(format_args!("sync 0x{addr:08X}+0x{len:X}"), &dirty);
        let t = std::time::Instant::now();
        let done = self.write_back(memory, dirty);
        note_caller(Caller::Sync, t);
        done?;
        for i in overlapping {
            self.surfaces[i].checked = false;
        }
        Ok(())
    }

    /// records copying memory rows [from, from + rows) of one surface's scaled image into
    /// rows [to, to + rows) of another's, both tiled color surfaces of the same width and
    /// format. images hold rows bottom first, so memory row r is image row height - 1 - r.
    fn copy_rows(&mut self, source: usize, from: u32, target: usize, to: u32, rows: u32) {
        let width = self.surfaces[source].width;
        self.copy_rect(source, (0, from), target, (0, to), (width, rows));
    }

    /// records copying a rectangle of one surface's scaled image, `size` pixels at column
    /// and memory row `from`, to `to` in another's, both of the same kind, color or depth.
    fn copy_rect(&mut self, source: usize, from: (u32, u32), target: usize, to: (u32, u32), size: (u32, u32)) {
        self.materialize_clears();
        self.end_rendering();
        self.barrier();
        self.mark(Work::Rect, false);
        let scale = self.scale;
        // a squeezed surface's columns are half as many, see columns
        let (src_columns, dst_columns) = (self.columns(source), self.columns(target));
        let (src, dst) = (&self.surfaces[source], &self.surfaces[target]);
        let across = |x: u32, columns: u32, width: u32| (x * columns / width) as i32;
        let (src_x, dst_x) = (across(from.0, src_columns, src.width), across(to.0, dst_columns, dst.width));
        let (src_w, dst_w) = (across(size.0, src_columns, src.width), across(size.0, dst_columns, dst.width));
        let (src_y, dst_y) = (((src.height - from.1 - size.1) * scale) as i32, ((dst.height - to.1 - size.1) * scale) as i32);
        let rows = (size.1 * scale) as i32;
        let aspect = surface_image(src.kind, self.depth_format).2;
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
        // SAFETY: recording, outside rendering, between two images of the same format in the
        // general layout made for transfers, the rows inside both (callers check)
        unsafe {
            self.unfenced = true;
            if src_w == dst_w {
                let region = [vk::ImageCopy::default()
                    .src_subresource(layers)
                    .dst_subresource(layers)
                    .src_offset(vk::Offset3D { x: src_x, y: src_y, z: 0 })
                    .dst_offset(vk::Offset3D { x: dst_x, y: dst_y, z: 0 })
                    .extent(vk::Extent3D { width: src_w as u32, height: rows as u32, depth: 1 })];
                self.device.cmd_copy_image(self.commands, src.image.image, vk::ImageLayout::GENERAL, dst.image.image, vk::ImageLayout::GENERAL, &region);
            } else {
                // one squeezed and the other not, the columns stretched or halved
                let corners = |x: i32, y: i32, w: i32| [vk::Offset3D { x, y, z: 0 }, vk::Offset3D { x: x + w, y: y + rows, z: 1 }];
                let region = [vk::ImageBlit::default()
                    .src_subresource(layers)
                    .src_offsets(corners(src_x, src_y, src_w))
                    .dst_subresource(layers)
                    .dst_offsets(corners(dst_x, dst_y, dst_w))];
                self.device.cmd_blit_image(self.commands, src.image.image, vk::ImageLayout::GENERAL, dst.image.image, vk::ImageLayout::GENERAL, &region, vk::Filter::NEAREST);
            }
        }
        self.uploads = true;
    }

    /// B04 D1 (docs/design/b04-surface-containment.md): a read of `height` rows of a tiled
    /// color buffer at `addr` that starts before a surface the GPU drew into, which lies
    /// inside the range a whole row of tiles or more in, makes the surface for the whole
    /// range on the GPU: memory's rows where memory has them, the inner surface's scaled
    /// image over its own rows, and what the inner surface drew that memory lacks moves
    /// along. the inner surface is retired. true when it merged; false leaves everything
    /// as it was, for the usual path, which writes the inner surface back.
    fn merge_into_containing<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, width: u32, height: u32, kind: Kind) -> Result<bool, String> {
        if !matches!(kind, Kind::Color(_)) || width == 0 || height == 0 {
            return Ok(false);
        }
        let row = width * kind.bytes();
        let tile_row = row * 8;
        let compatible = |s: &Surface| !s.retired && s.kind == kind && s.tiled && s.width == width;
        // already one the range starts at or in
        if self.surfaces.iter().any(|s| compatible(s) && addr >= s.addr && (addr - s.addr).is_multiple_of(tile_row) && addr < s.addr + s.size()) {
            return Ok(false);
        }
        let end = addr as u64 + (height * row) as u64;
        let Some(inner) = (0..self.surfaces.len()).find(|&i| {
            let s = &self.surfaces[i];
            compatible(s) && s.addr > addr && (s.addr - addr).is_multiple_of(tile_row) && (s.addr as u64) < end && s.dirty.is_some()
        }) else {
            return Ok(false);
        };
        let k = (self.surfaces[inner].addr - addr) / row;
        let inner_height = self.surfaces[inner].height;
        let merged_height = height.max(k + inner_height);
        // what this does not carry over goes the usual way
        {
            let s = &self.surfaces[inner];
            if s.twinned || s.cleared.is_some() || s.stale.is_some() || s.guarded.is_some() {
                return Ok(false);
            }
        }
        let size = merged_height * row;
        // no other surface holds rows of the range memory lacks
        if (0..self.surfaces.len()).any(|i| i != inner && !self.surfaces[i].retired && self.surfaces[i].dirty_overlaps(addr, size)) {
            return Ok(false);
        }
        let mut bytes = vec![0u8; size as usize];
        memory.read(addr, &mut bytes);
        // the CPU wrote nothing under the inner surface since it last matched memory
        let (at, inner_size) = ((k * row) as usize, self.surfaces[inner].size() as usize);
        if !self.surfaces[inner].shadows(0..inner_size, &bytes[at..at + inner_size]) {
            return Ok(false);
        }
        self.begin()?;
        self.unhalve(inner)?;
        let merged = self.new_surface(addr, (width, merged_height), kind, true)?;
        self.upload(merged, &bytes)?;
        self.copy_rows(inner, 0, merged, k, inner_height);
        let (dirty, write_guarded) = {
            let s = &self.surfaces[inner];
            (s.dirty.map(|(a, b)| (a + k, b + k)), s.write_guarded.map(|(a, b)| (a + k, b + k)))
        };
        {
            let g = &mut self.surfaces[merged];
            g.keep(&bytes);
            g.checked = true;
            g.dirty = dirty;
            g.write_guarded = write_guarded;
            g.replaced();
        }
        // the inner surface's copy for the host is laid out for it alone
        let old = {
            let s = &mut self.surfaces[inner];
            s.dirty = None;
            s.write_guarded = None;
            s.checked = false;
            s.retired = true;
            s.capture.take()
        };
        if let Some(capture) = old {
            self.staged.push((capture.batch.max(self.batch), capture.buffer));
        }
        self.capture(merged)?;
        log::debug!(
            target: "zakuro_gpu::writeback",
            "merged 0x{:08X} {}x{} into 0x{addr:08X} {width}x{merged_height} at row {k} on the GPU",
            self.surfaces[inner].addr, width, inner_height
        );
        Ok(true)
    }

    /// rows another surface of the same kind and width drew over this one's memory and
    /// memory lacks, copied into this one on the GPU rather than written back and uploaded,
    /// a wait for the GPU and, for depth on a GPU that can't blit it, scaling on the CPU
    /// both ways. Echoes draws a 256x256 picture over the depth of its 256x400 battle
    /// scene, and the rows went back and forth between the two that way every frame. false
    /// where the write-back has to do it: a start not a whole number of tile rows from this
    /// one's, rows that would leave either surface's drawn rows in two spans, squeezed
    /// columns differing, twins, or a fill either holds that its image lacks.
    fn copy_held_rows(&mut self, other: usize, index: usize) -> bool {
        let (o, s) = (&self.surfaces[other], &self.surfaces[index]);
        let plain = |s: &Surface| s.tiled && !s.retired && !s.twinned && s.stale.is_none() && s.cleared.is_none();
        if o.kind != s.kind || o.width != s.width || !plain(o) || !plain(s) || self.columns(other) != self.columns(index) {
            return false;
        }
        let Some((first, last)) = o.dirty else { return false };
        let row = s.row_bytes() as i64;
        let offset = s.addr as i64 - o.addr as i64;
        if offset % (row * 8) != 0 {
            return false;
        }
        // this one's first row among the other's, and the other's drawn rows it holds
        let k = offset / row;
        let (from, to) = ((first as i64).max(k), (last as i64).min(k + s.height as i64));
        if from >= to {
            return false;
        }
        let rest = match (from == first as i64, to == last as i64) {
            (true, true) => None,
            (true, false) => Some((to as u32, last)),
            (false, true) => Some((first, from as u32)),
            (false, false) => return false,
        };
        let (start, end) = ((from - k) as u32, (to - k) as u32);
        if s.dirty.is_some_and(|(a, b)| b < start || end < a) {
            return false;
        }
        let (width, rows) = (o.width, (to - from) as u32);
        self.copy_rect(other, (0, from as u32), index, (0, start), (width, rows));
        self.surfaces[index].drew((start, end));
        self.surfaces[other].dirty = rest;
        log::debug!(
            target: "zakuro_gpu::writeback",
            "copied rows {from}..{to} of 0x{:08X} {}x{} into 0x{:08X} {}x{} on the GPU",
            self.surfaces[other].addr, width, self.surfaces[other].height,
            self.surfaces[index].addr, width, self.surfaces[index].height
        );
        true
    }

    /// how copy_retiled_tiles would move what another surface drew into this one, for two
    /// surfaces cut at different widths over the same memory: the tiles another drew, in the
    /// order this one's width puts them, rather than the CPU waiting for them to come down
    /// and go back up. a title that draws a blur chain into one buffer at 256, 128 and 64 wide
    /// reads each step as the same bytes in another tile order (Smash's Final Destination
    /// background). none for anything it cannot move whole: tiles that are not whole rows of
    /// either surface, or that leave the other's drawn rows in two pieces, which the CPU does.
    fn retile_plan(&self, other: usize, index: usize) -> Option<Retile> {
        let (o, s) = (&self.surfaces[other], &self.surfaces[index]);
        // this one's memory a fill wrote over (stale) is taken again before the tiles go in
        let plain_other = o.tiled && !o.retired && !o.twinned && o.stale.is_none() && o.cleared.is_none();
        let plain_index = s.tiled && !s.retired && !s.twinned && s.cleared.is_none();
        if o.kind != s.kind || !matches!(o.kind, Kind::Color(_)) || !plain_other || !plain_index || self.squeezed(other) || self.squeezed(index) {
            return None;
        }
        if !o.height.is_multiple_of(8) || !s.height.is_multiple_of(8) {
            return None;
        }
        let (first, last) = o.dirty?;
        let tile_bytes = 64 * o.kind.bytes() as i64;
        let offset = o.addr as i64 - s.addr as i64;
        if offset % tile_bytes != 0 {
            return None;
        }
        // other's tile t is this one's tile t + shift, both counted across their own widths
        let (across_o, across_s) = ((o.width / 8) as i64, (s.width / 8) as i64);
        let shift = offset / tile_bytes;
        let drawn = (first as i64 / 8 * across_o, last as i64 / 8 * across_o);
        let (from, to) = (drawn.0.max(-shift), drawn.1.min(across_s * (s.height as i64 / 8) - shift));
        if from >= to {
            return None;
        }
        let (start, end) = (from + shift, to + shift);
        // whole rows of tiles of both, for the rows each keeps as drawn to be rows
        if [(from, across_o), (to, across_o), (start, across_s), (end, across_s)].iter().any(|&(tile, across)| tile % across != 0) {
            return None;
        }
        let rest = match (from == drawn.0, to == drawn.1) {
            (true, true) => None,
            (true, false) => Some(((to / across_o * 8) as u32, last)),
            (false, true) => Some((first, (from / across_o * 8) as u32)),
            (false, false) => return None,
        };
        let rows = ((start / across_s * 8) as u32, (end / across_s * 8) as u32);
        if s.dirty.is_some_and(|(a, b)| b < rows.0 || rows.1 < a) {
            return None;
        }
        Some(Retile { from: from as u32, start: start as u32, tiles: (to - from) as u32, rows, rest })
    }

    /// copies what retile_plan finds on the GPU, false when there is no plan. called once memory
    /// has been taken again for this surface, which is what a fill's stale bytes wait for: the
    /// tiles come after, and are the newest there is.
    fn copy_retiled_tiles(&mut self, other: usize, index: usize) -> bool {
        let Some(plan) = self.retile_plan(other, index) else { return false };
        let (source, target) = (self.held_tiles(other), self.held_tiles(index));
        self.copy_tiles(source, target, &[(plan.from, plan.start, plan.tiles)]);
        self.surfaces[index].stale = None;
        self.surfaces[index].drew(plan.rows);
        self.surfaces[other].dirty = plan.rest;
        log::debug!(
            target: "zakuro_gpu::writeback",
            "copied tiles {}..{} of 0x{:08X} {}x{} into 0x{:08X} {}x{} on the GPU",
            plan.from, plan.from + plan.tiles,
            self.surfaces[other].addr, self.surfaces[other].width, self.surfaces[other].height,
            self.surfaces[index].addr, self.surfaces[index].width, self.surfaces[index].height
        );
        true
    }

    /// the buffers a title works on a tile at a time through the transfer engine, the fill
    /// engine and draws alike (enhancements::held), each an address, a length in bytes and
    /// a width. every transfer, copy and fill inside one moves whole tiles, so what reads it
    /// at another width finds the same tiles in another order: the GPU keeps it whole as one
    /// surface and moves tiles between images, at any scale, rather than the CPU waiting for
    /// it to come down for each step. Echoes' battle glow is one, halved, padded and halved
    /// twice more inside its buffer and read back at three widths every frame of a swirl.
    pub(crate) fn set_held(&mut self, regions: Vec<Held>) {
        self.held = regions;
    }

    /// the depth buffers, by address, that a title clears over memory a color buffer was shown
    /// from, see enhancements::dead_colors: looking one up drops what the GPU drew as color over
    /// its rows instead of writing it back.
    pub(crate) fn set_dead_colors(&mut self, depth_buffers: Vec<u32>) {
        self.dead_colors = depth_buffers;
    }

    /// the held buffer bytes [addr, addr + len) lie in, whole tiles from its start.
    fn held_at(&self, addr: u32, len: u32) -> Option<Held> {
        // twins would need every step twice; frame interpolation takes the usual way
        if crate::EXPERIMENT.load(Ordering::Relaxed) & HELD_OFF != 0 || self.twins || len == 0 {
            return None;
        }
        self.held.iter().copied().find(|&(base, size, _)| {
            addr >= base
                && (addr - base).is_multiple_of(HELD_TILE)
                && len.is_multiple_of(HELD_TILE)
                && (addr - base) as u64 + len as u64 <= size as u64
        })
    }

    /// the surface holding a held buffer, all of it, looked up as any other.
    fn held_surface<M: GpuMemory>(&mut self, memory: &mut M, (base, size, width): Held) -> Result<usize, String> {
        self.surface(memory, base, (width, size / (width * 4)), Kind::Color(ColorFormat::Rgba8), true)
    }

    /// the held surface, when one was made already.
    fn held_surface_made(&self, (base, size, width): Held) -> Option<usize> {
        let height = size / (width * 4);
        self.surfaces.iter().position(|s| {
            !s.retired && s.addr == base && s.width == width && s.height == height && s.kind == Kind::Color(ColorFormat::Rgba8) && s.tiled
        })
    }

    /// an image a held buffer is read or written through at another width, width by height
    /// pixels at the render scale, rows bottom first as a surface's, made once for each size.
    fn held_image(&mut self, (width, height): (u32, u32)) -> Result<(vk::Image, TransferView), String> {
        if let Some((_, image)) = self.held_images.iter().find(|(size, _)| *size == (width, height)) {
            return Ok((image.image, image.transfer_view()));
        }
        self.end_rendering();
        let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let image = self.image(width * self.scale, height * self.scale, COLOR_FORMAT, usage, vk::ImageAspectFlags::COLOR)?;
        let made = (image.image, image.transfer_view());
        self.held_images.push(((width, height), image));
        Ok(made)
    }

    /// records moving tiles between images of tiled RGBA8 buffers at the render scale, each
    /// image given with its buffer's width and height in pixels, rows bottom first, see
    /// tile_moves: (first tile read, first tile written, tiles) each. what is read and what
    /// is written within one image are apart (callers check).
    fn copy_tiles(&mut self, (from, from_width, from_height): (vk::Image, u32, u32), (to, to_width, to_height): (vk::Image, u32, u32), moves: &[(u32, u32, u32)]) {
        let n = self.scale;
        let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
        let offset = |(x, row): (u32, u32), height: u32| vk::Offset3D { x: (x * 8 * n) as i32, y: ((height - row * 8 - 8) * n) as i32, z: 0 };
        let regions: Vec<vk::ImageCopy> = moves
            .iter()
            .flat_map(|&(first, to_first, count)| tile_moves(first, from_width / 8, to_first, to_width / 8, count))
            .map(|(a, b, tiles)| {
                vk::ImageCopy::default()
                    .src_subresource(layers)
                    .dst_subresource(layers)
                    .src_offset(offset(a, from_height))
                    .dst_offset(offset(b, to_height))
                    .extent(vk::Extent3D { width: tiles * 8 * n, height: 8 * n, depth: 1 })
            })
            .collect();
        if regions.is_empty() {
            return;
        }
        self.end_rendering();
        self.barrier();
        self.mark(Work::Copy, false);
        // SAFETY: recording, outside rendering, between color images of the same format in
        // the general layout made for transfers, the tiles inside both and those read apart
        // from those written
        unsafe {
            self.unfenced = true;
            self.device.cmd_copy_image(self.commands, from, vk::ImageLayout::GENERAL, to, vk::ImageLayout::GENERAL, &regions);
        }
        self.uploads = true;
    }

    /// the held surface's image, width and height, for copy_tiles.
    fn held_tiles(&self, index: usize) -> (vk::Image, u32, u32) {
        let s = &self.surfaces[index];
        (s.image.image, s.width, s.height)
    }

    /// rows of tiles of a held surface the GPU changed: what it drew, for the CPU to get
    /// before it reads or writes them, and the other surfaces over them to look again.
    fn held_changed<M: GpuMemory>(&mut self, memory: &mut M, index: usize, rows: (u32, u32)) {
        self.surfaces[index].drew(rows);
        self.surfaces[index].guard_writes(memory);
        self.overdrawn(index, rows, None);
    }

    /// a texture copy inside a held buffer, lines of whole tiles of it into others of it,
    /// done on the GPU. false for anything else, and for lines read that others write,
    /// which the CPU does in order. a line of 0 is one run of size bytes.
    pub(crate) fn held_copy<M: GpuMemory>(&mut self, memory: &mut M, input: u32, output: u32, size: u32, (line, input_skip, output_skip): (u32, u32, u32)) -> Result<bool, String> {
        // no line, or one longer than the copy, is one run of it
        let (line, input_skip, output_skip) = if line == 0 || line >= size { (size, 0, 0) } else { (line, input_skip, output_skip) };
        if size == 0 || !size.is_multiple_of(line) || ![line, input_skip, output_skip].iter().all(|n| n.is_multiple_of(HELD_TILE)) {
            return Ok(false);
        }
        let lines = size / line;
        let span = |skip: u32| lines * line + (lines - 1) * skip;
        let Some(held) = self.held_at(input, span(input_skip)) else { return Ok(false) };
        if self.held_at(output, span(output_skip)) != Some(held) {
            return Ok(false);
        }
        let (base, _, width) = held;
        let tiles = line / HELD_TILE;
        let moves: Vec<(u32, u32, u32)> = (0..lines)
            .map(|i| ((input - base + i * (line + input_skip)) / HELD_TILE, (output - base + i * (line + output_skip)) / HELD_TILE, tiles))
            .collect();
        let apart = moves.iter().all(|&(_, to, _)| moves.iter().all(|&(from, ..)| from + tiles <= to || to + tiles <= from));
        if !apart {
            return Ok(false);
        }
        self.begin()?;
        let index = self.held_surface(memory, held)?;
        let image = self.held_tiles(index);
        self.copy_tiles(image, image, &moves);
        let across = width / 8;
        let first = moves.iter().map(|&(_, to, _)| to).min().unwrap_or(0);
        let last = moves.iter().map(|&(_, to, _)| to + tiles).max().unwrap_or(0);
        self.held_changed(memory, index, tile_rows(first, last - first, across));
        log::debug!(target: "zakuro_gpu::writeback", "held copy 0x{input:08X} -> 0x{output:08X}, {lines} line(s) of {tiles} tile(s), on the GPU");
        Ok(true)
    }

    /// a fill of whole tiles of a held buffer with one RGBA8 pixel, cleared on the GPU, the
    /// surface's shadow holding what memory will once the fill writes it. called before the
    /// fill writes memory. false for anything else.
    pub(crate) fn held_fill<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, len: u32, pixel: &[u8]) -> Result<bool, String> {
        if pixel.len() != 4 {
            return Ok(false);
        }
        let Some(held) = self.held_at(addr, len) else { return Ok(false) };
        let (base, _, width) = held;
        self.begin()?;
        let index = self.held_surface(memory, held)?;
        let (first, count, across) = ((addr - base) / HELD_TILE, len / HELD_TILE, width / 8);
        let rects: Vec<(u32, u32, u32, u32)> =
            tile_moves(first, across, first, across, count).into_iter().map(|((x, row), _, tiles)| (x * 8, row * 8, tiles * 8, 8)).collect();
        self.end_rendering();
        self.barrier();
        self.mark(Work::Clear, false);
        let view = self.surface_view(index, false);
        self.clear_rects_of(index, view, &rects, pixel);
        self.uploads = true;
        let start = (addr - base) as usize;
        let surface = &mut self.surfaces[index];
        surface.keep_rows(start..start + len as usize, pixel);
        // the image and memory alike hold the pixel there, what was drawn around it stays
        surface.replaced();
        self.overdrawn(index, tile_rows(first, count, across), None);
        log::debug!(target: "zakuro_gpu::writeback", "held fill 0x{addr:08X}+0x{len:X} on the GPU");
        Ok(true)
    }

    /// a texture inside a held buffer read at another width than the buffer's, which a draw
    /// gets from the held surface's tiles: the buffer and the surface, when one was made.
    fn held_texture(&self, texture: &DrawnTexture) -> Option<(Held, usize)> {
        if texture.format != ColorFormat::Rgba8 || !texture.width.is_multiple_of(8) || !texture.height.is_multiple_of(8) {
            return None;
        }
        let held = self.held_at(texture.addr, texture.width * texture.height * 4)?;
        // at its own width it is rows of the surface, the usual way
        if texture.width == held.2 {
            return None;
        }
        Some((held, self.held_surface_made(held)?))
    }

    /// B04 D1 for a draw's texture: rows of a buffer the texture starts before, see
    /// merge_into_containing. called before holds() decides where the texture comes from.
    pub(crate) fn merge_for_texture<M: GpuMemory>(&mut self, memory: &mut M, texture: &DrawnTexture) {
        // read at another width out of a buffer the GPU keeps whole, the surface holding it
        // matches memory first, as a lookup has it
        if let Some((held, _)) = self.held_texture(texture) {
            if let Err(error) = self.begin().and_then(|()| self.held_surface(memory, held)) {
                log::error!("the GPU could not look up a buffer it keeps, {error}");
            }
            return;
        }
        // tiles of a buffer the GPU drew at another width (a blur chain's steps sample what the
        // last one drew as an image of its own size): taking the range as a surface of the
        // texture's width copies them on the GPU, where reading them as memory has the whole
        // buffer come down first, also when a surface of that width is there, left
        // empty by a fill, that holds none of them
        let kind = Kind::Color(texture.format);
        let bytes = texture.width * texture.height * kind.bytes();
        if !self.holds(texture) && self.surfaces.iter().any(|s| !s.retired && s.kind == kind && s.tiled && s.width != texture.width && s.dirty_overlaps(texture.addr, bytes)) {
            if let Err(error) = self.begin().and_then(|()| self.surface(memory, texture.addr, (texture.width, texture.height), kind, true)) {
                log::error!("the GPU could not take a texture's tiles from a buffer of another width, {error}");
            }
            return;
        }
        if self.texture_source(texture).is_some() {
            return;
        }
        if let Err(error) = self.merge_into_containing(memory, texture.addr, texture.width, texture.height, Kind::Color(texture.format)) {
            log::error!("the GPU could not merge a buffer into a texture, {error}");
        }
    }

    /// B04 D2: an identity copy of `size` bytes, whole rows of tiles, from a tiled color
    /// surface the GPU holds into rows of another one that contains the output range, on
    /// the GPU. false when no held surface contains the output, for the usual path.
    fn copy_into_containing<M: GpuMemory>(&mut self, memory: &mut M, input: u32, output: u32, size: u32, format: ColorFormat, width: u32) -> Result<bool, String> {
        self.materialize_clears();
        let kind = Kind::Color(format);
        let row = width * kind.bytes();
        if row == 0 || !size.is_multiple_of(row * 8) {
            return Ok(false);
        }
        let rows = size / row;
        let inside = |s: &Surface, at: u32| -> Option<u32> {
            let offset = at.checked_sub(s.addr).filter(|offset| offset.is_multiple_of(row * 8))?;
            let first = offset / row;
            (first + rows <= s.height).then_some(first)
        };
        let find = |surfaces: &[Surface], at: u32| {
            (0..surfaces.len())
                .filter(|&i| !surfaces[i].retired && surfaces[i].kind == kind && surfaces[i].tiled && surfaces[i].width == width)
                .filter_map(|i| Some((i, inside(&surfaces[i], at)?)))
                .max_by_key(|&(i, first)| newest(&surfaces[i], (first, first + rows)))
        };
        let Some((target, to)) = find(&self.surfaces, output) else { return Ok(false) };
        let Some((source, from)) = find(&self.surfaces, input) else { return Ok(false) };
        // a copy within one surface, or over rows it reads, the CPU does in order
        if source == target || (input < output + size && output < input + size) {
            return Ok(false);
        }
        self.begin()?;
        // both match memory over the rows used, as the transfer path makes them
        loop {
            let (sa, sw, sh) = { let s = &self.surfaces[source]; (s.addr, s.width, s.height) };
            let (ta, tw, th) = { let t = &self.surfaces[target]; (t.addr, t.width, t.height) };
            let source_again = self.surface_rows(memory, sa, (sw, sh), kind, true, Some((from, from + rows)), false, false)?;
            let target_again = self.surface_rows(memory, ta, (tw, th), kind, true, Some((to, to + rows)), false, false)?;
            if source_again != source || target_again != target {
                return Ok(false);
            }
            if self.surfaces[source].checked && self.surfaces[target].checked {
                break;
            }
        }
        self.copy_rows(source, from, target, to, rows);
        self.surfaces[target].drew((to, to + rows));
        self.surfaces[target].guard_writes(memory);
        self.overdrawn(target, (to, to + rows), Some(source));
        // the copy for the host rides in this batch, wait_for submits it if the CPU asks first
        self.capture(target)?;
        Ok(true)
    }

    /// B04 D3: a texture copy whose input lines are a run of whole tiles of one row of
    /// tiles each, skipping the rest of the row (input line + skip = the row of tiles of a
    /// tiled color surface the GPU holds), into a dense output, is the rectangle of those
    /// tiles copied into a tiled buffer as wide as a line, on the GPU at the render scale.
    /// an output skipping as much as the input (output_skip = skip) is a buffer as wide as
    /// the input's, the rectangle copied into its first columns and the rest left as they
    /// are: Echoes copies its battle scene's 240 shown columns of 256 into a buffer of its
    /// own each frame of a swirl, for the next frame to draw over. false for anything
    /// else, for the CPU.
    pub(crate) fn strided_texture_copy<M: GpuMemory>(
        &mut self,
        memory: &mut M,
        input: u32,
        output: u32,
        size: u32,
        (line, skip, output_skip): (u32, u32, u32),
    ) -> Result<bool, String> {
        self.materialize_clears();
        if line == 0 || skip == 0 || !size.is_multiple_of(line) || (output_skip != 0 && output_skip != skip) {
            return Ok(false);
        }
        let lines = size / line;
        // the bytes either side spans
        if input < output + lines * (line + output_skip) && output < input + lines * (line + skip) {
            return Ok(false);
        }
        let found = (0..self.surfaces.len()).find_map(|i| {
            let s = &self.surfaces[i];
            let Kind::Color(format) = s.kind else { return None };
            if s.retired || !s.tiled || input < s.addr {
                return None;
            }
            let bpp = format.bytes_per_pixel() as u32;
            let (tile, tile_row) = (64 * bpp, s.width * 8 * bpp);
            if line + skip != tile_row || !line.is_multiple_of(tile) {
                return None;
            }
            let offset = input - s.addr;
            let across = offset % tile_row;
            if !across.is_multiple_of(tile) {
                return None;
            }
            let (x, y, width, height) = (across / tile * 8, offset / tile_row * 8, line / (8 * bpp), lines * 8);
            (x + width <= s.width && y + height <= s.height).then_some((i, format, x, y, width, height))
        });
        let Some((source, format, x, y, width, height)) = found else { return Ok(false) };
        let kind = Kind::Color(format);
        let (sa, sw, sh) = {
            let s = &self.surfaces[source];
            (s.addr, s.width, s.height)
        };
        // laid out as the input, the output buffer is the input's width: one inside the
        // input's own buffer would be a second surface over its memory, which the CPU has
        // to sort out
        if output_skip != 0 && (output as u64) < sa as u64 + self.surfaces[source].size() as u64 && sa < output + lines * (line + output_skip) {
            return Ok(false);
        }
        self.begin()?;
        let target = loop {
            let source_again = self.surface_rows(memory, sa, (sw, sh), kind, true, Some((y, y + height)), false, false)?;
            let target = self.surface(memory, output, (if output_skip == 0 { width } else { sw }, height), kind, true)?;
            if source_again != source || target == source {
                return Ok(false);
            }
            if self.surfaces[source].checked && self.surfaces[target].checked {
                break target;
            }
        };
        // the picture in between would need copying too, which the CPU path takes care of
        if self.surfaces[source].twinned || self.surfaces[target].twinned {
            return Ok(false);
        }
        self.copy_rect(source, (x, y), target, (0, 0), (width, height));
        self.surfaces[target].changed();
        self.surfaces[target].guard_writes(memory);
        self.overdrawn(target, (0, height), Some(source));
        self.capture(target)?;
        Ok(true)
    }

    /// a contiguous texture copy out of a color buffer the GPU holds, done on
    /// the GPU as the identity display transfer it amounts to (same format and
    /// tiling, no scaling or flip), so the copy keeps the render scale rather
    /// than coming down to the host at the console's resolution and back up.
    /// titles copy what they drew into a texture this way, Fire Emblem
    /// Awakening for its depth of field. false when no held buffer lines up
    /// with the copy, for the CPU to do.
    pub(crate) fn texture_copy<M: GpuMemory>(&mut self, memory: &mut M, input: u32, output: u32, size: u32) -> Result<bool, String> {
        self.materialize_clears();
        // the buffers the copy could be reading whole rows of tiles out of
        let mut candidates: Vec<(ColorFormat, u32)> = self
            .surfaces
            .iter()
            .filter(|s| !s.retired && s.tiled && s.overlaps(input, size))
            .filter_map(|s| match s.kind {
                Kind::Color(format) => Some((format, s.width)),
                Kind::Depth(_) => None,
            })
            .filter(|&(format, width)| {
                let tile_row = width * 8 * format.bytes_per_pixel() as u32;
                tile_row != 0 && size.is_multiple_of(tile_row)
            })
            .collect();
        candidates.dedup();
        for (format, width) in candidates {
            // into a surface already holding the output's rows (B04 D2)
            if self.copy_into_containing(memory, input, output, size, format, width)? {
                return Ok(true);
            }
            let height = size / (width * format.bytes_per_pixel() as u32);
            let transfer = Transfer {
                input,
                output,
                input_width: width,
                input_height: height,
                output_width: width,
                output_height: height,
                copy: (width, height),
                scale: (1, 1),
                flip: false,
                input_linear: false,
                output_tiled: true,
                input_format: format,
                output_format: format,
                keep_alpha: false,
            };
            if self.display_transfer(memory, &transfer)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// a display transfer out of a buffer the GPU holds, one it drew or an
    /// earlier transfer wrote, done on the GPU, false when the input is
    /// anything else, for the CPU to do. the output stays on the GPU, and a
    /// copy of it heads for the host in the same batch, which goes to the
    /// GPU right away without waiting for it.
    pub(crate) fn display_transfer<M: GpuMemory>(&mut self, memory: &mut M, transfer: &Transfer) -> Result<bool, String> {
        // what it reads or writes is cleared as it records (dispatch_transfer, capture,
        // upload), the rest's fills keep waiting
        let t = transfer;
        let input_kind = Kind::Color(t.input_format);
        let output_kind = Kind::Color(t.output_format);
        let output_size = (t.output_width, t.output_height);
        // a tiled output of part of a tile goes to the CPU, which leaves out
        // the pixels the layout puts past its end, as draws do
        let whole = t.output_width.is_multiple_of(8) && t.output_height.is_multiple_of(8);
        // flipped, an input shorter than the output fills the output's last
        // rows, which the CPU puts where they go
        let short = t.flip && t.copy.1 < t.output_height;
        if t.copy.0 == 0 || t.copy.1 == 0 || (t.output_tiled && !whole) || short {
            return Ok(false);
        }
        let tiled = !t.input_linear;
        let rows = t.copy.1 * t.scale.1;
        // into or out of a buffer the GPU keeps whole, see set_held
        let held_input = if tiled { self.held_at(t.input, t.input_width * rows * input_kind.bytes()) } else { None };
        let held_output = if t.output_tiled { self.held_at(t.output, t.output_width * t.output_height * output_kind.bytes()) } else { None };
        if held_input.is_some() || held_output.is_some() {
            return self.held_transfer(memory, t, held_input, held_output);
        }
        let Some((addr, input_size, row)) = self.transfer_input(memory, t)? else {
            return Ok(false);
        };
        // rows read where the output goes, the CPU does in order. the rest
        // of the input's buffer can be under the output, Monster Hunter 3
        // Ultimate puts the bottom screen right before the rows it reads, and
        // the output drawn over them is the overdrawn below
        let row_bytes = (input_size.0 * input_kind.bytes()) as u64;
        let read_start = addr as u64 + row as u64 * row_bytes;
        let read_end = read_start + rows as u64 * row_bytes;
        let output_end = t.output as u64 + (t.output_width * t.output_height * output_kind.bytes()) as u64;
        if read_start < output_end && (t.output as u64) < read_end {
            return Ok(false);
        }
        self.begin()?;
        // a flush looking one of them up drops what the other had checked
        let (source, target) = loop {
            // the rows it reads, what is drawn over the rest stays on the GPU, at half the
            // scale where the bottom screen was drawn so
            // (a twin of the picture in between reads the whole image, see surface_transfer_view)
            let source = self.surface_rows(memory, addr, input_size, input_kind, tiled, Some((row, row + rows)), false, !self.twins)?;
            let target = self.surface(memory, t.output, output_size, output_kind, t.output_tiled)?;
            if self.surfaces[source].checked && self.surfaces[target].checked {
                break (source, target);
            }
        };
        // a halved picture going 1:1 over the whole of a screen's buffer stays at half the scale
        // there, for a presenter that samples it as it is (see upright_screen); upright copies
        // and anything else write the whole-scale image
        let output_halves = self.surfaces[source].halved
            && self.samples_screens()
            && !self.twins
            && !t.output_tiled
            && t.scale == (1, 1)
            && t.copy == output_size
            && (self.surfaces[target].width, self.surfaces[target].height) == output_size;
        // drawn scaled, every size and row is that many times more, and the
        // pixels averaged stay as many; between two halved images at half the scale
        let n = if output_halves { self.scale / 2 } else { self.scale } as i32;
        let constants: [i32; TRANSFER_CONSTANTS] = [
            t.copy.0 as i32 * n,
            t.copy.1 as i32 * n,
            // a flip turns the rows read over, not the whole input
            rows as i32 * n,
            t.output_height as i32 * n,
            t.scale.0 as i32,
            t.scale.1 as i32,
            t.flip as i32,
            format_index(t.input_format),
            // RGBA8's quantizing keeps everything, alpha too
            if t.keep_alpha { format_index(ColorFormat::Rgba8) } else { format_index(t.output_format) },
            row as i32 * n,
            input_size.1 as i32 * n,
            i32::from(self.surfaces[source].halved && !output_halves),
        ];
        // and in between, from the input's twin into the output's, which
        // holds what the output did before
        let twinned = self.twins && (self.surfaces[source].twinned || self.surfaces[target].twinned);
        let twinned = twinned
            && match self.make_twin(target) {
                Ok(()) => true,
                Err(error) => {
                    log::error!("the GPU could not transfer the picture in between, {error}");
                    self.set_twins(false);
                    false
                }
            };
        // the transfer shader works in whole scaled pixels; a squeezed buffer on either side
        // goes through memory, its blits taking care of the columns
        if self.squeezed(source) || self.squeezed(target) {
            return Ok(false);
        }
        if output_halves {
            self.make_half(target)?;
            // the transfer writes all of it, what was waiting to clear it is gone with it
            self.surfaces[target].pending_clear[0] = None;
        } else {
            self.unhalve(target)?;
        }
        let from = match &self.surfaces[source] {
            Surface { half: Some(half), halved: true, .. } => half.transfer_view(),
            s => s.image.transfer_view(),
        };
        let to = match &self.surfaces[target] {
            Surface { half: Some(half), .. } if output_halves => half.transfer_view(),
            s => s.image.transfer_view(),
        };
        let views = (from, to);
        let size = (t.copy.0 * n as u32, t.copy.1 * n as u32);
        count_transfer(0, size);
        self.dispatch_transfer(views, constants, size)?;
        self.surfaces[target].halved = output_halves;
        if twinned {
            count_transfer(1, size);
            self.dispatch_transfer((self.surface_transfer_view(source, true), self.surface_transfer_view(target, true)), constants, size)?;
            self.surfaces[target].twin_changed();
        }
        self.surfaces[target].changed();
        self.surfaces[target].guard_writes(memory);
        self.overdrawn(target, (0, self.surfaces[target].height), None);
        self.capture(target)?;
        // turned upright for showing at any scale, at the console's own too
        // that beats the CPU waiting for the GPU and decoding the buffer. screens show
        // linear buffers alone (see screen), a tiled one in between needs none
        if !t.output_tiled && (!self.direct || self.batch - self.surfaces[target].asked <= UNSHOWN_BATCHES) {
            self.capture_screen(target)?;
        }
        if twinned && self.direct {
            self.upright_image(target, true)?;
        }
        // a screen's picture goes to the GPU at once; a tiled buffer in between (a blur
        // chain's steps) rides in this batch, which wait_for submits if the CPU asks first,
        // as each batch more takes one of the few in flight
        if !t.output_tiled {
            self.submit()?;
        }
        Ok(true)
    }

    /// the surface a display transfer reads, by its address and size, and the row the input
    /// starts at, when the GPU holds one. the input can start some rows into a buffer the GPU
    /// holds, titles draw both screens into one, a tiled buffer a row of tiles at a time.
    fn transfer_input<M: GpuMemory>(&mut self, memory: &mut M, t: &Transfer) -> Result<Option<TransferInput>, String> {
        let input_kind = Kind::Color(t.input_format);
        let tiled = !t.input_linear;
        let rows = t.copy.1 * t.scale.1;
        let step = if tiled { 8 } else { 1 };
        let step_bytes = step * t.input_width * input_kind.bytes();
        let row_in = |s: &Surface| {
            let offset = t.input.checked_sub(s.addr).filter(|offset| offset % step_bytes == 0)? / step_bytes * step;
            (offset + rows <= s.height).then_some(offset)
        };
        let search = |surfaces: &[Surface]| {
            surfaces
                .iter()
                .filter(|s| !s.retired && s.kind == input_kind && s.tiled == tiled && s.width == t.input_width)
                .filter_map(|s| Some((s, row_in(s)?)))
                .max_by_key(|&(s, row)| newest(s, (row, row + rows)))
                .map(|(s, row)| (s.addr, (s.width, s.height), row))
        };
        let found = search(&self.surfaces);
        // an input that starts before a buffer the GPU drew, around it (B04 D1)
        if found.is_none() && tiled && self.merge_into_containing(memory, t.input, t.input_width, rows, input_kind)? {
            return Ok(search(&self.surfaces));
        }
        Ok(found)
    }

    /// a display transfer into or out of a buffer the GPU keeps whole (see set_held), on
    /// the GPU: rows of the held surface where the buffer's width is read or written, else
    /// its tiles laid out at the transfer's width in an image of their own, the output's
    /// put back among the surface's tiles once all of the input was read, as the CPU reads
    /// all of it first. false for what this does not do, for the usual way.
    fn held_transfer<M: GpuMemory>(&mut self, memory: &mut M, t: &Transfer, held_input: Option<Held>, held_output: Option<Held>) -> Result<bool, String> {
        let rows = t.copy.1 * t.scale.1;
        let rgba = ColorFormat::Rgba8;
        if t.flip || !t.output_tiled {
            return Ok(false);
        }
        let found = match held_input {
            Some(_) => None,
            None => match self.transfer_input(memory, t)? {
                Some(found) => Some(found),
                None => return Ok(false),
            },
        };
        self.begin()?;
        // a flush looking one of them up drops what the other had checked
        let (source, target) = loop {
            let source = match (held_input, found) {
                (Some(held), _) => self.held_surface(memory, held)?,
                (None, Some((addr, size, row))) => self.surface_rows(memory, addr, size, Kind::Color(t.input_format), true, Some((row, row + rows)), false, false)?,
                (None, None) => return Ok(false),
            };
            let target = match held_output {
                Some(held) => self.held_surface(memory, held)?,
                None => self.surface(memory, t.output, (t.output_width, t.output_height), Kind::Color(t.output_format), true)?,
            };
            if self.surfaces[source].checked && self.surfaces[target].checked {
                break (source, target);
            }
        };
        if [source, target].iter().any(|&i| self.squeezed(i) || self.surfaces[i].twinned) {
            return Ok(false);
        }
        let tile_row = |width: u32| width * 4 * 8;
        // the input: rows of the surface, or its tiles at the input's width
        let (from, from_row, from_height) = match (held_input, found) {
            (Some((base, _, width)), _) if t.input_width == width && (t.input - base).is_multiple_of(tile_row(width)) => {
                (self.surfaces[source].image.transfer_view(), (t.input - base) / (width * 4), self.surfaces[source].height)
            }
            (Some((base, ..)), _) => {
                if t.input_format != rgba || !t.input_width.is_multiple_of(8) || !rows.is_multiple_of(8) {
                    return Ok(false);
                }
                let (image, view) = self.held_image((t.input_width, rows))?;
                let held = self.held_tiles(source);
                self.copy_tiles(held, (image, t.input_width, rows), &[((t.input - base) / HELD_TILE, 0, t.input_width * rows / 64)]);
                (view, 0, rows)
            }
            (None, Some((_, (_, height), row))) => (self.surfaces[source].image.transfer_view(), row, height),
            (None, None) => return Ok(false),
        };
        // the output: rows of the surface, or an image of its own put back after
        let mut through = None;
        let (to, to_height) = match held_output {
            Some((base, _, width)) if t.output_width == width && (t.output - base).is_multiple_of(tile_row(width)) => {
                let first = (t.output - base) / (width * 4);
                // the same rows read and written, the CPU does in order
                if source == target && held_input.is_some() && from_row < first + t.output_height && first < from_row + rows {
                    return Ok(false);
                }
                (self.surfaces[target].image.transfer_view(), self.surfaces[target].height - first)
            }
            Some((base, ..)) => {
                let size = (t.output_width, t.output_height);
                if t.output_format != rgba || (held_input.is_some() && size == (t.input_width, rows)) {
                    return Ok(false);
                }
                let (image, view) = self.held_image(size)?;
                let (first, tiles) = ((t.output - base) / HELD_TILE, size.0 * size.1 / 64);
                // what the transfer leaves of the output, the buffer holds
                if t.copy != size {
                    let held = self.held_tiles(target);
                    self.copy_tiles(held, (image, size.0, size.1), &[(first, 0, tiles)]);
                }
                through = Some((image, first, tiles));
                (view, size.1)
            }
            None => (self.surfaces[target].image.transfer_view(), t.output_height),
        };
        let n = self.scale as i32;
        let constants: [i32; TRANSFER_CONSTANTS] = [
            t.copy.0 as i32 * n,
            t.copy.1 as i32 * n,
            rows as i32 * n,
            to_height as i32 * n,
            t.scale.0 as i32,
            t.scale.1 as i32,
            0,
            format_index(t.input_format),
            // RGBA8's quantizing keeps everything, alpha too
            if t.keep_alpha { format_index(ColorFormat::Rgba8) } else { format_index(t.output_format) },
            from_row as i32 * n,
            from_height as i32 * n,
            0,
        ];
        self.dispatch_transfer((from, to), constants, (t.copy.0 * self.scale, t.copy.1 * self.scale))?;
        if let Some((image, first, tiles)) = through {
            let held = self.held_tiles(target);
            self.copy_tiles((image, t.output_width, t.output_height), held, &[(0, first, tiles)]);
        }
        match held_output {
            Some((base, _, width)) => {
                let tiles = t.output_width * t.output_height / 64;
                self.held_changed(memory, target, tile_rows((t.output - base) / HELD_TILE, tiles, width / 8));
            }
            None => {
                self.surfaces[target].changed();
                self.surfaces[target].guard_writes(memory);
                self.overdrawn(target, (0, self.surfaces[target].height), None);
                self.capture(target)?;
            }
        }
        log::debug!(
            target: "zakuro_gpu::writeback",
            "held transfer 0x{:08X} {}x{rows} -> 0x{:08X} {}x{} on the GPU",
            t.input, t.input_width, t.output, t.output_width, t.output_height
        );
        Ok(true)
    }

    /// records the transfer shader going over size pixels, from one image
    /// to another, as the constants say.
    fn dispatch_transfer(&mut self, views: (TransferView, TransferView), constants: [i32; TRANSFER_CONSTANTS], size: (u32, u32)) -> Result<(), String> {
        // Experiment bit 22 forces compute transfers for on-device A/B measurements.
        let compute = crate::EXPERIMENT.load(Ordering::Relaxed) & (1 << 22) != 0;
        self.dispatch_transfer_path(views, constants, size, compute)
    }

    fn dispatch_transfer_path(&mut self, (source, target): (TransferView, TransferView), constants: [i32; TRANSFER_CONSTANTS], size: (u32, u32), compute: bool) -> Result<(), String> {
        self.materialize_clears_of(&[source.image, target.image]);
        if !compute && source.image != target.image
            && source.usage.contains(vk::ImageUsageFlags::SAMPLED)
            && target.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        {
            return self.draw_transfer(source.view, target.view, constants, size);
        }
        let (source, target) = (source.view, target.view);
        self.mark(Work::Transfer, false);
        let (layout, pipeline) = self.transfer_pipeline()?;
        self.end_rendering();
        self.barrier();
        let infos = [source, target].map(|view| [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)]);
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&infos[0]),
            vk::WriteDescriptorSet::default()
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&infos[1]),
        ];
        let mut bytes = [0u8; TRANSFER_CONSTANTS * 4];
        for (bytes, constant) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(constants) {
            *bytes = constant.to_le_bytes();
        }
        // SAFETY: recording, outside rendering, on images in the general
        // layout made for storage
        unsafe {
            self.device.cmd_bind_pipeline(self.commands, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.bind_descriptors(self.commands, vk::PipelineBindPoint::COMPUTE, layout, &writes)?;
            compute_pushed(&mut self.pushed);
            self.device.cmd_push_constants(self.commands, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            self.unfenced = true;
            self.device.cmd_dispatch(self.commands, size.0.div_ceil(TRANSFER_GROUP.0), size.1.div_ceil(TRANSFER_GROUP.1), 1);
        }
        Ok(())
    }

    fn draw_transfer(&mut self, source: vk::ImageView, target: vk::ImageView, constants: [i32; TRANSFER_CONSTANTS], size: (u32, u32)) -> Result<(), String> {
        self.mark(Work::Transfer, false);
        let (layout, pipeline) = self.fragment_transfer_pipeline()?;
        let sampler = self.sampler(Filtering {
            magnify: false, minify: false, between: false,
            s: Wrap::Repeat, t: Wrap::Repeat, levels: (0, 0), bias: 0,
        })?;
        self.end_rendering();
        self.barrier();
        let rect = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: constants[3] - size.1 as i32 },
            extent: vk::Extent2D { width: size.0, height: size.1 },
        };
        let viewport = vk::Viewport {
            x: 0.0, y: rect.offset.y as f32, width: size.0 as f32, height: size.1 as f32,
            min_depth: 0.0, max_depth: 1.0,
        };
        let attachments = [vk::RenderingAttachmentInfo::default().image_view(target)
            .image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE)];
        let rendering = vk::RenderingInfo::default().render_area(rect).layer_count(1).color_attachments(&attachments);
        let infos = [vk::DescriptorImageInfo::default().sampler(sampler).image_view(source).image_layout(vk::ImageLayout::GENERAL)];
        let writes = [vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&infos)];
        let mut bytes = [0u8; TRANSFER_CONSTANTS * 4];
        for (bytes, constant) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(constants) {
            *bytes = constant.to_le_bytes();
        }
        // bound before rendering begins, so a failed set allocation leaves no rendering open
        self.bind_descriptors(self.commands, vk::PipelineBindPoint::GRAPHICS, layout, &writes)?;
        // SAFETY: recording with distinct sampled/color-attachment images in GENERAL,
        // and a render area restricted to the target rows covered by the transfer.
        unsafe {
            self.device.cmd_begin_rendering(self.commands, &rendering);
            self.device.cmd_bind_pipeline(self.commands, vk::PipelineBindPoint::GRAPHICS, pipeline);
            self.device.cmd_push_constants(self.commands, layout, vk::ShaderStageFlags::FRAGMENT, 0, &bytes);
            self.device.cmd_set_viewport(self.commands, 0, &[viewport]);
            self.device.cmd_set_scissor(self.commands, 0, &[rect]);
            self.device.cmd_draw(self.commands, 3, 1, 0, 0);
            self.device.cmd_end_rendering(self.commands);
        }
        self.unfenced = true;
        self.renderings += 1;
        // The transfer replaced the graphics pipeline and pushed set. Its static state
        // also invalidates dynamic state used by record(), including viewport/scissor.
        self.set = Set::default();
        compute_pushed(&mut self.pushed);
        Ok(())
    }

    /// the surface a texture is rows of, and the row it starts at, when
    /// they line up the way the PICA lays both out.
    /// a color buffer in its own format, or a depth buffer whose samples
    /// are as wide as the texture's pixels, d24s8 read as rgba8 or d24 as
    /// rgb8. a texture can reach past a color buffer's last row, as a
    /// texture's sides are powers of two and the buffer drawn into it need
    /// not be, Inazuma Eleven GO reads 800 rows drawn as 1024, one holding
    /// all of it goes first.
    /// the surface a draw can sample a texture straight from rather than from a copy: the whole
    /// of an RGBA8 color buffer the GPU drew, not the one the draw draws into. the copy's flip is
    /// left to the shader (units[unit].z), its quantization is none in RGBA8, and record order
    /// already has the draw read the surface where the copy would have been made. experiment
    /// 16777216 (1 << 24) always copies, for measuring.
    fn direct_source(&self, texture: &DrawnTexture, color: usize) -> Option<usize> {
        if self.copies_only || crate::EXPERIMENT.load(std::sync::atomic::Ordering::Relaxed) & (1 << 24) != 0 || texture.format != ColorFormat::Rgba8 {
            return None;
        }
        let (source, row) = self.texture_source(texture)?;
        let s = &self.surfaces[source];
        (s.kind == Kind::Color(ColorFormat::Rgba8) && row == 0 && texture.height == s.height && source != color).then_some(source)
    }

    fn texture_source(&self, texture: &DrawnTexture) -> Option<(usize, u32)> {
        let depth = match texture.format {
            ColorFormat::Rgba8 => Some(Kind::Depth(4)),
            ColorFormat::Rgb8 => Some(Kind::Depth(3)),
            _ => None,
        };
        let kinds = [Some(Kind::Color(texture.format)), depth];
        let tile_rows = 8 * texture.width * Kind::Color(texture.format).bytes();
        (0..self.surfaces.len())
            .filter_map(|i| {
                let s = &self.surfaces[i];
                if s.retired || !(kinds.contains(&Some(s.kind)) && s.tiled && s.width == texture.width) {
                    return None;
                }
                let row = texture.addr.checked_sub(s.addr).filter(|offset| offset % tile_rows == 0)? / tile_rows * 8;
                let past = row + texture.height > s.height;
                (row < s.height && (!past || matches!(s.kind, Kind::Color(_)))).then_some((i, row))
            })
            .max_by_key(|&(i, row)| (row + texture.height <= self.surfaces[i].height, newest(&self.surfaces[i], (row, row + texture.height))))
    }

    /// whether the surface a texture is rows of holds all of its rows.
    pub(crate) fn covers(&self, texture: &DrawnTexture) -> bool {
        self.held_texture(texture).is_some()
            || self.texture_source(texture).is_some_and(|(index, row)| row + texture.height <= self.surfaces[index].height)
    }

    /// whether a texture is rows of a surface the GPU drew and guest memory
    /// has not got back, which draw then copies on the GPU. rows a fill
    /// cleared of it hold what memory held then, when memory may have
    /// changed there since, or another surface drew over them, the texture
    /// comes from memory once what was drawn is written back.
    pub(crate) fn holds(&self, texture: &DrawnTexture) -> bool {
        // read at another width out of a buffer the GPU keeps whole, see set_held
        if self.held_texture(texture).is_some() {
            return true;
        }
        let Some((index, row)) = self.texture_source(texture) else { return false };
        let surface = &self.surfaces[index];
        let changed = surface.cleared.is_some_and(|(from, to)| {
            let (from, to) = (from.max(row), to.min(row + texture.height));
            let at = surface.addr + from * surface.row_bytes();
            from < to
                && (!surface.checked
                    || (0..self.surfaces.len()).any(|i| i != index && self.surfaces[i].dirty_overlaps(at, (to - from) * surface.row_bytes())))
        });
        // nor where a fill wrote over what it drew
        let row_bytes = surface.row_bytes();
        let stale = surface.stale.is_some_and(|(from, to)| from < (row + texture.height) * row_bytes && row * row_bytes < to);
        surface.dirty.is_some() && !changed && !stale
    }

    /// whether a texture is rows of a color surface guest memory got back
    /// and has not changed since, which draw then copies on the GPU as it
    /// does one memory lacks, at the scale it was drawn. a game that reads
    /// its frame as a texture narrower than it was drawn, which writes the
    /// frame back, then draws the frame over itself as a texture its own
    /// width, would otherwise have the console's resolution in memory take
    /// the place of the scaled frame.
    pub(crate) fn holds_unchanged<M: GpuMemory>(&self, memory: &mut M, texture: &DrawnTexture) -> bool {
        let Some((index, row)) = self.texture_source(texture) else { return false };
        let surface = &self.surfaces[index];
        if !matches!(surface.kind, Kind::Color(_)) || surface.dirty.is_some() || surface.stale.is_some() {
            return false;
        }
        let row_bytes = surface.row_bytes();
        let rows = (surface.height - row).min(texture.height);
        let (at, len) = (surface.addr + row * row_bytes, rows * row_bytes);
        // memory behind another surface drawn over it says nothing of this one
        if (0..self.surfaces.len()).any(|i| i != index && self.surfaces[i].dirty_overlaps(at, len)) {
            return false;
        }
        let range = (row * row_bytes) as usize..((row + rows) * row_bytes) as usize;
        if let Some(now) = memory.slice(at, len as usize) {
            return surface.shadows(range, now);
        }
        let mut now = vec![0u8; len as usize];
        memory.read(at, &mut now);
        surface.shadows(range, &now)
    }

    /// the image of a texture copied from the surface it is part of, copied
    /// again whenever the surface changed. a texture reaching past the
    /// surface's last row has the rows past it as memory holds them. a twin
    /// one is copied from the surface's twin, when it has one.
    fn copy_texture(&mut self, texture: &DrawnTexture, bound: &BoundTexture, twin: bool) -> Result<vk::ImageView, String> {
        if let Some((held, source)) = self.held_texture(texture) {
            return self.copy_held_texture(texture, held, source);
        }
        self.mark(Work::Copy, false);
        let (source, row) = self.texture_source(texture).ok_or("the buffer a texture was drawn into is gone")?;
        let twin = twin && self.surfaces[source].twinned;
        let generation = match twin {
            true => self.surfaces[source].twin_generation,
            false => self.surfaces[source].generation,
        };
        let rows = (self.surfaces[source].height - row).min(texture.height);
        let memory = if rows < texture.height {
            if bound.texels.len() != (texture.width * texture.height) as usize {
                return Err("a texture reaching past the buffer drawn into it came without its texels".to_owned());
            }
            Some(bound.texels.clone())
        } else {
            None
        };
        let batch = self.batch;
        if let Some(copy) = self.copies(twin).get_mut(texture) {
            let same_memory = match (&copy.memory, &memory) {
                (Some(kept), Some(now)) => Arc::ptr_eq(kept, now),
                (kept, now) => kept.is_none() && now.is_none(),
            };
            if copy.surface == source && copy.generation == generation && same_memory {
                copy.used = batch;
                return Ok(copy.image.view);
            }
        }
        // what the copy reads: a fill still waiting to clear the surface clears it first
        self.end_rendering();
        self.materialize_clear(source, twin);
        if self.timing.is_some() {
            // which copies a draw could sample straight from the surface: the whole of an RGBA8
            // buffer, not the draw's own target (2), the draw's own (1), part or other formats (0)
            let s = &self.surfaces[source];
            let whole = row == 0 && memory.is_none() && rows == s.height && texture.format == ColorFormat::Rgba8 && s.kind == Kind::Color(ColorFormat::Rgba8);
            let kind = if !whole { 0 } else if self.draw_target == Some(source) { 1 } else { 2 };
            COPY_KINDS[kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if !self.copies(twin).contains_key(texture) {
            MADE[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT;
            self.end_rendering();
            let image = self.image(texture.width * self.scale, texture.height * self.scale, COLOR_FORMAT, usage, vk::ImageAspectFlags::COLOR)?;
            self.copies(twin).insert(*texture, Copied { image, surface: source, generation, memory: None, used: batch });
        }
        let (view, image) = (self.copies(twin)[texture].image.view, self.copies(twin)[texture].image.image);
        if memory.is_some() {
            // the rows past the surface as memory has them, scaled up, the
            // copy's rows run as memory's do
            self.texture(bound)?;
            let key = Arc::as_ptr(&bound.texels) as *const u8 as usize;
            let from = self.textures.get(&key).ok_or("a texture reaching past the buffer drawn into it was not uploaded")?.image.image;
            self.end_rendering();
            self.barrier();
            let n = self.scale;
            // into the left half of a squeezed surface's copy, as the rows drawn are
            let across = if self.squeezed(source) { 2 } else { 1 };
            let rect = |n: u32| {
                let (width, top, bottom) = ((texture.width * n / if n > 1 { across } else { 1 }) as i32, (rows * n) as i32, (texture.height * n) as i32);
                [vk::Offset3D { x: 0, y: top, z: 0 }, vk::Offset3D { x: width, y: bottom, z: 1 }]
            };
            let layers = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
            let region = [vk::ImageBlit::default().src_subresource(layers).src_offsets(rect(1)).dst_subresource(layers).dst_offsets(rect(n))];
            // SAFETY: recording, outside rendering, between two color images
            // in the general layout made for transfers, both their size
            unsafe {
                self.unfenced = true;
                self.device.cmd_blit_image(
                    self.commands,
                    from,
                    vk::ImageLayout::GENERAL,
                    image,
                    vk::ImageLayout::GENERAL,
                    &region,
                    vk::Filter::NEAREST,
                )
            };
        }
        if let Kind::Depth(bytes) = self.surfaces[source].kind {
            self.copy_depth(source, row, bytes, view, texture, twin)?;
        } else {
            // the texture's rows run top first, the surface's bottom first,
            // so the copy flips them, and its pixels round to the format as
            // memory would have them
            let format = format_index(texture.format);
            let n = self.scale;
            let (width, height) = ((texture.width * n) as i32, (rows * n) as i32);
            let (row, source_height) = ((row * n) as i32, (self.surfaces[source].height * n) as i32);
            let constants = [width, height, height, height, 1, 1, 1, format, format, row, source_height, 0];
            let from = self.surface_transfer_view(source, twin);
            let target = self.copies(twin)[texture].image.transfer_view();
            count_transfer(2 + usize::from(twin), (texture.width * n, rows * n));
            if format == 0 {
                count_transfer(4, (texture.width * n, rows * n));
            }
            self.dispatch_transfer((from, target), constants, (texture.width * n, rows * n))?;
        }
        self.uploads = true;
        if let Some(copy) = self.copies(twin).get_mut(texture) {
            copy.surface = source;
            copy.generation = generation;
            copy.memory = memory;
            copy.used = batch;
        }
        Ok(view)
    }

    /// the image of a texture read at another width out of a buffer the GPU keeps whole (see
    /// set_held): the held surface's tiles laid out at the texture's width, then turned top
    /// first as copy_texture turns a surface's rows, copied again whenever the surface
    /// changed. Echoes' glow draws read what the draw before drew over the same bytes.
    fn copy_held_texture(&mut self, texture: &DrawnTexture, (base, ..): Held, source: usize) -> Result<vk::ImageView, String> {
        self.unhalve(source)?;
        self.mark(Work::Copy, false);
        let generation = self.surfaces[source].generation;
        let batch = self.batch;
        if let Some(copy) = self.copies.get_mut(texture) {
            if copy.surface == source && copy.generation == generation && copy.memory.is_none() {
                copy.used = batch;
                return Ok(copy.image.view);
            }
        }
        if !self.copies.contains_key(texture) {
            let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST;
            self.end_rendering();
            let image = self.image(texture.width * self.scale, texture.height * self.scale, COLOR_FORMAT, usage, vk::ImageAspectFlags::COLOR)?;
            self.copies.insert(*texture, Copied { image, surface: source, generation, memory: None, used: batch });
        }
        let view = self.copies[texture].image.view;
        let (image, laid_out) = self.held_image((texture.width, texture.height))?;
        let held = self.held_tiles(source);
        self.copy_tiles(held, (image, texture.width, texture.height), &[((texture.addr - base) / HELD_TILE, 0, texture.width * texture.height / 64)]);
        let n = self.scale;
        let format = format_index(texture.format);
        let (width, height) = ((texture.width * n) as i32, (texture.height * n) as i32);
        let constants = [width, height, height, height, 1, 1, 1, format, format, 0, height, 0];
        let copy = self.copies[texture].image.transfer_view();
        self.dispatch_transfer((laid_out, copy), constants, (texture.width * n, texture.height * n))?;
        self.uploads = true;
        if let Some(copy) = self.copies.get_mut(texture) {
            copy.surface = source;
            copy.generation = generation;
            copy.memory = None;
            copy.used = batch;
        }
        Ok(view)
    }

    /// whether the next draw pushes every binding again, whatever the last one pushed.
    #[cfg(test)]
    pub(crate) fn pushes_all(&self) -> bool {
        self.recording && self.pushed.iter().all(Option::is_none)
    }

    /// the textures copied from surfaces, or from their twins.
    fn copies(&mut self, twin: bool) -> &mut QuickMap<DrawnTexture, Copied> {
        match twin {
            true => &mut self.twin_copies,
            false => &mut self.copies,
        }
    }

    fn surface_transfer_view(&self, index: usize, twin: bool) -> TransferView {
        let surface = &self.surfaces[index];
        match &surface.twin {
            Some(image) if twin && surface.twinned => image.transfer_view(),
            _ => surface.image.transfer_view(),
        }
    }

    /// a surface's image, or its twin's.
    fn surface_view(&self, index: usize, twin: bool) -> vk::ImageView {
        let surface = &self.surfaces[index];
        match &surface.twin {
            Some(image) if twin && surface.twinned => image.view,
            _ => surface.image.view,
        }
    }

    /// records a texture read out of a depth surface, its depth and stencil
    /// read straight from the image, or its twin, and made into the colors
    /// their bytes read as.
    #[allow(clippy::too_many_arguments)]
    fn copy_depth(&mut self, source: usize, row: u32, bytes: u32, view: vk::ImageView, texture: &DrawnTexture, twin: bool) -> Result<(), String> {
        self.end_rendering();
        self.materialize_clear(source, false);
        self.materialize_clear(source, true);
        let n = self.scale;
        let height = self.surfaces[source].height * n;
        // made before the barrier, so that its first use doesn't record it in between
        self.depth_pipeline()?;
        self.end_rendering();
        self.barrier();
        let surface = &self.surfaces[source];
        let image = match &surface.twin {
            Some(image) if twin && surface.twinned => image,
            _ => &surface.image,
        };
        let aspects = image.aspect_views.ok_or("a depth surface's image without views of its depth and stencil")?;
        let size = (texture.width * n, texture.height * n);
        let constants = [size.0 as i32, size.1 as i32, height as i32, (row * n) as i32, (bytes == 4) as i32];
        self.dispatch_depth(aspects, view, size, constants)
    }

    /// records depth.comp making a texture of size into the view target from
    /// a depth image's views of its depth and stencil, with its push constants.
    fn dispatch_depth(&mut self, [depth, stencil]: [vk::ImageView; 2], target: vk::ImageView, (width, height): (u32, u32), constants: [i32; 5]) -> Result<(), String> {
        let (layout, pipeline) = self.depth_pipeline()?;
        let read = |view| [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)];
        let (depths, stencils, target) = (read(depth), read(stencil), read(target));
        let writes = [
            vk::WriteDescriptorSet::default().dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&depths),
            vk::WriteDescriptorSet::default().dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&stencils),
            vk::WriteDescriptorSet::default().dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&target),
        ];
        let constants: Vec<u8> = constants.iter().flat_map(|c| c.to_le_bytes()).collect();
        // SAFETY: recording, outside rendering, after a barrier, reading a
        // depth image in the general layout through views of its aspects
        unsafe {
            self.device.cmd_bind_pipeline(self.commands, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.bind_descriptors(self.commands, vk::PipelineBindPoint::COMPUTE, layout, &writes)?;
            compute_pushed(&mut self.pushed);
            self.device.cmd_push_constants(self.commands, layout, vk::ShaderStageFlags::COMPUTE, 0, &constants);
            self.unfenced = true;
            self.device.cmd_dispatch(self.commands, width.div_ceil(8), height.div_ceil(8), 1);
        }
        Ok(())
    }

    /// records a copy of a surface for the host to read later.
    fn capture(&mut self, index: usize) -> Result<(), String> {
        self.end_rendering();
        self.materialize_clear(index, false);
        {
            let s = &mut self.surfaces[index];
            let watched = s.capture.as_ref().is_some_and(|capture| capture.watched);
            if let Some(capture) = &s.capture {
                if capture.read || watched {
                    s.captures_unread = 0;
                } else if capture.batch != 0 {
                    s.captures_unread = s.captures_unread.saturating_add(1);
                }
            }
            if !watched && s.captures_unread >= UNREAD_CAPTURES {
                // what it held went stale as the surface changed, see Surface::replaced
                s.uncaptured = true;
                return Ok(());
            }
        }
        // the CPU's copy comes down from the whole-scale image
        self.unhalve(index)?;
        self.mark(Work::Capture, false);
        let (width, height) = (self.surfaces[index].width, self.surfaces[index].height);
        let size = (width * height * 4) as u64;
        if self.surfaces[index].capture.is_none() {
            let buffer = self.buffer(size, vk::BufferUsageFlags::TRANSFER_DST, true)?;
            self.surfaces[index].capture = Some(Capture { buffer, batch: 0, current: false, watched: false, pictures: VecDeque::new(), read: false });
        }
        self.end_rendering();
        self.barrier();
        if self.scale > 1 {
            self.blit(index, false);
            self.barrier();
        }
        let batch = self.batch;
        let surface = &mut self.surfaces[index];
        let source = surface.native.as_ref().unwrap_or(&surface.image).image;
        let Some(capture) = surface.capture.as_mut() else { unreachable!("made above") };
        capture.read = false;
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(vk::Extent3D { width, height, depth: 1 })];
        let to_host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        // SAFETY: recording, outside rendering, into a buffer the size of
        // the image, which the host reads only once this batch is done
        unsafe {
            self.unfenced = true;
            self.device.cmd_copy_image_to_buffer(self.commands, source, vk::ImageLayout::GENERAL, capture.buffer.buffer, &region);
            self.device.cmd_pipeline_barrier2(self.commands, &vk::DependencyInfo::default().memory_barriers(&to_host));
        }
        capture.batch = batch;
        capture.current = true;
        Ok(())
    }

    /// records a copy of a scaled surface turned upright, for showing it.
    fn capture_screen(&mut self, index: usize) -> Result<(), String> {
        self.end_rendering();
        self.materialize_clear(index, false);
        self.materialize_clear(index, true);
        if self.direct {
            return self.upright_image(index, false);
        }
        self.mark(Work::Capture, false);
        // a row of the surface is a column of the screen
        let (width, height) = (self.surfaces[index].height * self.scale, self.surfaces[index].width * self.scale);
        let size = (width * height * 4) as u64;
        if self.surfaces[index].screen.is_none() {
            let buffer = self.buffer(size, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
            self.surfaces[index].screen = Some(Capture { buffer, batch: 0, current: false, watched: false, pictures: VecDeque::new(), read: false });
        }
        let (layout, pipeline) = self.upright_pipeline()?;
        self.end_rendering();
        self.barrier();
        let batch = self.batch;
        let surface = &self.surfaces[index];
        let Some(screen) = surface.screen.as_ref() else { unreachable!("made above") };
        let source = [vk::DescriptorImageInfo::default().image_view(surface.image.view).image_layout(vk::ImageLayout::GENERAL)];
        let pixels = [vk::DescriptorBufferInfo::default().buffer(screen.buffer.buffer).offset(0).range(size)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&source),
            vk::WriteDescriptorSet::default()
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&pixels),
        ];
        let constants: Vec<u8> = [width as i32, height as i32].iter().flat_map(|c| c.to_le_bytes()).collect();
        let to_host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        // SAFETY: recording, outside rendering, from an image in the general
        // layout into a buffer the size of the screen, which the host reads
        // only once this batch is done
        unsafe {
            self.device.cmd_bind_pipeline(self.commands, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.bind_descriptors(self.commands, vk::PipelineBindPoint::COMPUTE, layout, &writes)?;
            compute_pushed(&mut self.pushed);
            self.device.cmd_push_constants(self.commands, layout, vk::ShaderStageFlags::COMPUTE, 0, &constants);
            self.unfenced = true;
            self.device.cmd_dispatch(self.commands, width.div_ceil(8), height.div_ceil(8), 1);
            self.device.cmd_pipeline_barrier2(self.commands, &vk::DependencyInfo::default().memory_barriers(&to_host));
        }
        let Some(screen) = self.surfaces[index].screen.as_mut() else { unreachable!("made above") };
        screen.batch = batch;
        screen.current = true;
        Ok(())
    }

    /// records a surface turned upright into the image a presenter sharing
    /// the device draws it from, or its twin into the twin's. the batch's
    /// first barrier waits for the presents submitted before, which may
    /// still read the image.
    fn upright_image(&mut self, index: usize, twin: bool) -> Result<(), String> {
        if self.samples_screens() {
            let batch = self.batch;
            let surface = &mut self.surfaces[index];
            let shot = Some(Shot { batch, generation: shot_generation(surface, twin), twin: twin && surface.twinned });
            match twin {
                true => surface.twin_shot = shot,
                false => surface.shot = shot,
            }
            return Ok(());
        }
        self.record_upright(index, twin)
    }

    /// whether a presenter sharing the device draws screens straight from their surfaces (see
    /// Shot), rather than from upright copies: frame generation copies the upright pictures.
    fn samples_screens(&self) -> bool {
        self.direct
            && crate::EXPERIMENT.load(std::sync::atomic::Ordering::Relaxed) & (1 << 21) == 0
            && !crate::backend::renderer_options().is_some_and(|options| options.frame_generation)
    }

    /// the surface's picture that Shot left, while nothing changed it since.
    fn shot(&self, index: usize, twin: bool, batch: u64) -> bool {
        let surface = &self.surfaces[index];
        let shot = if twin { surface.twin_shot } else { surface.shot };
        shot.is_some_and(|shot| {
            shot.batch == batch && shot.twin == (twin && surface.twinned) && shot.generation == shot_generation(surface, twin)
        })
    }

    /// records a surface turned upright into its upright image, see upright_image.
    fn record_upright(&mut self, index: usize, twin: bool) -> Result<(), String> {
        // upright copies are at the whole scale
        self.unhalve(index)?;
        self.materialize_clears();
        self.mark(Work::Upright, false);
        // a row of the surface is a column of the screen
        let (width, height) = (self.surfaces[index].height * self.scale, self.surfaces[index].width * self.scale);
        let made = match twin {
            true => self.surfaces[index].twin_upright.is_some(),
            false => self.surfaces[index].upright.is_some(),
        };
        if !made {
            let mut usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
            if crate::backend::renderer_options().is_some_and(|options| options.frame_generation) {
                usage |= vk::ImageUsageFlags::TRANSFER_SRC;
            }
            self.end_rendering();
            let image = self.image(width, height, COLOR_FORMAT, usage, vk::ImageAspectFlags::COLOR)?;
            let upright = Some(Upright { image, batch: 0, current: false });
            match twin {
                true => self.surfaces[index].twin_upright = upright,
                false => self.surfaces[index].upright = upright,
            }
        }
        let (layout, pipeline) = self.upright_image_pipeline()?;
        self.end_rendering();
        self.barrier();
        let batch = self.batch;
        let from = self.surface_view(index, twin);
        let surface = &mut self.surfaces[index];
        let upright = match twin {
            true => surface.twin_upright.as_mut(),
            false => surface.upright.as_mut(),
        };
        let Some(upright) = upright else { unreachable!("made above") };
        upright.batch = batch;
        upright.current = true;
        let source = [vk::DescriptorImageInfo::default().image_view(from).image_layout(vk::ImageLayout::GENERAL)];
        let target = [vk::DescriptorImageInfo::default().image_view(upright.image.view).image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&source),
            vk::WriteDescriptorSet::default()
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&target),
        ];
        let constants: Vec<u8> = [width as i32, height as i32].iter().flat_map(|c| c.to_le_bytes()).collect();
        // SAFETY: recording, outside rendering, between two images in the
        // general layout, the presenter reads the target only in a later
        // submission, behind a barrier of its own
        unsafe {
            self.device.cmd_bind_pipeline(self.commands, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.bind_descriptors(self.commands, vk::PipelineBindPoint::COMPUTE, layout, &writes)?;
            compute_pushed(&mut self.pushed);
            self.device.cmd_push_constants(self.commands, layout, vk::ShaderStageFlags::COMPUTE, 0, &constants);
            self.unfenced = true;
            self.device.cmd_dispatch(self.commands, width.div_ceil(8), height.div_ceil(8), 1);
        }
        Ok(())
    }

    /// lays a light bloom over the color buffer the GPU holds at addr, size bytes of it, and
    /// brightens and saturates it, in place, see tone.comp: a title's 3D scene, where it would
    /// have laid its glow over it. false when the GPU holds no such buffer.
    pub(crate) fn tone<M: GpuMemory>(&mut self, memory: &mut M, addr: u32, size: u32, tone: &crate::ToneCopy) -> Result<bool, String> {
        self.materialize_clears();
        let kind = Kind::Color(ColorFormat::Rgba8);
        let found = self.surfaces.iter().position(|s| !s.retired && s.tiled && s.addr == addr && s.size() == size && s.kind == kind);
        let Some(index) = found else { return Ok(false) };
        let (width, height) = (self.surfaces[index].width, self.surfaces[index].height);
        self.begin()?;
        if self.surface(memory, addr, (width, height), kind, true)? != index {
            return Ok(false);
        }
        let (layout, pipeline) = self.tone_pipeline()?;
        self.mark(Work::Tone, false);
        self.end_rendering();
        // the bloom's images, a quarter of the scene at 1x whatever the scale, so the bloom
        // costs the same at any scale
        let small = (width.div_ceil(4), height.div_ceil(4));
        let views = (self.tone_image(small, 0)?, self.tone_image(small, 1)?);
        let size = (width * self.scale, height * self.scale);
        let infos = [self.surfaces[index].image.view, views.0, views.1].map(|view| [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)]);
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(binding, info)| vk::WriteDescriptorSet::default().dst_binding(binding as u32).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(info))
            .collect();
        // without a bloom only the last stage, the tone, runs
        let stages = if tone.bloom > 0.0 { 0..4 } else { 3..4 };
        for stage in stages {
            let mut bytes = Vec::with_capacity(44);
            for value in [size.0, size.1, small.0, small.1, stage] {
                bytes.extend((value as i32).to_le_bytes());
            }
            for value in [tone.lift, tone.gain, tone.contrast, tone.saturation, tone.bloom, tone.threshold] {
                bytes.extend(value.to_le_bytes());
            }
            // stage 0 runs a group of 8 by 8 for each pixel of the glow image
            let groups = match stage {
                0 => (small.0 * 8, small.1 * 8),
                3 => size,
                _ => small,
            };
            self.barrier();
            // SAFETY: recording, outside rendering, on images in the general layout made for
            // storage, each stage after a barrier on what the last wrote
            unsafe {
                self.device.cmd_bind_pipeline(self.commands, vk::PipelineBindPoint::COMPUTE, pipeline);
                self.bind_descriptors(self.commands, vk::PipelineBindPoint::COMPUTE, layout, &writes)?;
                compute_pushed(&mut self.pushed);
                self.device.cmd_push_constants(self.commands, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                self.unfenced = true;
                self.device.cmd_dispatch(self.commands, groups.0.div_ceil(8), groups.1.div_ceil(8), 1);
            }
        }
        self.surfaces[index].changed();
        self.surfaces[index].guard_writes(memory);
        self.overdrawn(index, (0, height), None);
        Ok(true)
    }

    /// the view of the tone's image which (0 the glow, 1 the spread) of the size given, made
    /// the first time and kept, see tone_images.
    fn tone_image(&mut self, size: (u32, u32), which: usize) -> Result<vk::ImageView, String> {
        if let Some((_, _, image)) = self.tone_images.iter().find(|(made, kind, _)| (*made, *kind) == (size, which)) {
            return Ok(image.view);
        }
        let image = self.image(size.0, size.1, vk::Format::R16G16B16A16_SFLOAT, vk::ImageUsageFlags::STORAGE, vk::ImageAspectFlags::COLOR)?;
        let view = image.view;
        self.tone_images.push((size, which, image));
        Ok(view)
    }

    /// whether screens are shown straight from images on the GPU.
    pub(crate) fn direct(&self) -> bool {
        self.direct
    }

    /// the image a screen's picture, or the picture in between, is upright
    /// in, read back, and its width. it waits for the GPU.
    pub(crate) fn upright_pixels(&mut self, screen: ScreenRef, twin: bool) -> Result<(Vec<u8>, u32), String> {
        self.materialize_clears();
        let (row_pixels, rows) = screen.size;
        let index = self.surfaces.iter().position(|s| !s.retired && s.addr == screen.addr && s.width == row_pixels && s.height == rows).ok_or("no surface")?;
        if self.samples_screens() {
            // no upright copy was made, the surface still holds the picture
            if !self.shot(index, twin, screen.batch) {
                return Err("the picture is gone".into());
            }
            self.begin()?;
            self.record_upright(index, twin)?;
            let surface = &mut self.surfaces[index];
            let made = if twin { surface.twin_upright.as_mut() } else { surface.upright.as_mut() };
            if let Some(upright) = made {
                upright.batch = screen.batch;
            }
        }
        let upright = match twin {
            true => self.surfaces[index].twin_upright.as_ref().filter(|upright| upright.batch == screen.batch),
            false => self.surfaces[index].upright.as_ref(),
        };
        let image = upright.ok_or("nothing upright")?.image.image;
        let (width, height) = (rows * self.scale, row_pixels * self.scale);
        let buffer = self.buffer(u64::from(width * height * 4), vk::BufferUsageFlags::TRANSFER_DST, true)?;
        self.begin()?;
        self.end_rendering();
        self.unfenced = true;
        self.barrier();
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(vk::Extent3D { width, height, depth: 1 });
        let to_host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        // SAFETY: recording, outside rendering, into a buffer the image fits
        unsafe {
            self.device.cmd_copy_image_to_buffer(self.commands, image, vk::ImageLayout::GENERAL, buffer.buffer, &[region]);
            self.device.cmd_pipeline_barrier2(self.commands, &vk::DependencyInfo::default().memory_barriers(&to_host));
        }
        self.submit()?;
        self.wait()?;
        // SAFETY: the GPU is done with the buffer, which is mapped and goes
        // right after
        unsafe {
            if buffer.incoherent {
                let range = [vk::MappedMemoryRange::default().memory(buffer.memory).offset(0).size(vk::WHOLE_SIZE)];
                self.device.invalidate_mapped_memory_ranges(&range).map_err(vk_error("invalidate memory"))?;
            }
            let pixels = std::slice::from_raw_parts(buffer.mapped, (width * height * 4) as usize).to_vec();
            self.device.destroy_buffer(buffer.buffer, None);
            self.device.free_memory(buffer.memory, None);
            Ok((pixels, width))
        }
    }

    /// the image a screen's picture is upright in, for a presenter sharing
    /// the device, and where the screen's pixels lie in it. none once a later
    /// picture took its image. the batch that drew it goes to the GPU first,
    /// so it runs before whatever the presenter submits next.
    pub(crate) fn screen_image(&mut self, screen: ScreenRef) -> Result<Option<crate::GpuScreen>, String> {
        self.upright_screen(screen, false)
    }

    /// a screen's picture or the picture in between, upright RGBA the way
    /// the screen shows it, and the scale it is at, read back from the GPU,
    /// which it waits for.
    pub(crate) fn upright_picture(&mut self, screen: ScreenRef, between: bool) -> Option<Picture> {
        let (pixels, _) = self.upright_pixels(screen, between).ok()?;
        Some((crop(Arc::new(pixels), screen, self.scale), self.scale))
    }

    /// the image the picture in between a screen's picture and the one
    /// before is upright in, as screen_image has the screen's own, none
    /// when the transfer that left it left none.
    pub(crate) fn between_image(&mut self, screen: ScreenRef) -> Result<Option<crate::GpuScreen>, String> {
        self.upright_screen(screen, true)
    }

    fn upright_screen(&mut self, screen: ScreenRef, twin: bool) -> Result<Option<crate::GpuScreen>, String> {
        if !self.direct {
            return Ok(None);
        }
        let (row_pixels, rows) = screen.size;
        let found = self.surfaces.iter().position(|s| {
            !s.retired && s.addr == screen.addr && s.width == row_pixels && s.height == rows && s.kind == Kind::Color(screen.format) && !s.tiled
        });
        let Some(index) = found else { return Ok(None) };
        // the presenter reads the surface in a submission of its own: a fill waiting on it
        // goes to the GPU first, the other surfaces' keep waiting
        if self.surfaces[index].pending_clear.iter().any(Option::is_some) {
            self.end_rendering();
            self.materialize_clear(index, false);
            self.materialize_clear(index, true);
            self.submit()?;
        }
        let (first, count) = screen.rows;
        if self.samples_screens() {
            // a screen's buffer a halved picture went to is shown from its half-scale image
            let scale = self.surface_scale(index);
            let rect = [first * scale, (row_pixels - screen.columns) * scale, count * scale, screen.columns * scale];
            if !self.shot(index, twin, screen.batch) {
                return Ok(None);
            }
            let s = &self.surfaces[index];
            let (view, image) = match (&s.twin, &s.half) {
                (Some(twin_image), _) if twin && s.twinned => (twin_image.view, twin_image.image),
                (_, Some(half)) if s.halved => (half.view, half.image),
                _ => (s.image.view, s.image.image),
            };
            if screen.batch >= self.batch {
                self.submit()?;
            }
            // the surface has a row per column of the screen, rows bottom first and each running up
            // the screen, as upright.comp reads it: the upright picture's (x, y) is the surface's
            // (height - y, width - x), here in pixels of the surface, which the presenter's
            // transposed texture coordinates (1 - v, 1 - u) land on
            let (width, height) = ((row_pixels * scale) as f32, (rows * scale) as f32);
            let (left, right) = ((first * scale) as f32, ((first + count) * scale) as f32);
            let (top, bottom) = (((row_pixels - screen.columns) * scale) as f32, (row_pixels * scale) as f32);
            let (x0, x1) = (width - bottom, width - top);
            let (y0, y1) = (height - right, height - left);
            return Ok(Some(crate::GpuScreen {
                view,
                image,
                rect,
                batch: screen.batch,
                area: [x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height],
                bounds: [(x0 + 0.5) / width, (y0 + 0.5) / height, (x1 - 0.5) / width, (y1 - 0.5) / height],
                transposed: true,
            }));
        }
        // upright copies are at the whole scale, see record_upright
        let scale = self.scale;
        let rect = [first * scale, (row_pixels - screen.columns) * scale, count * scale, screen.columns * scale];
        let upright = match twin {
            true => self.surfaces[index].twin_upright.as_ref(),
            false => self.surfaces[index].upright.as_ref(),
        };
        let Some(upright) = upright.filter(|upright| upright.batch == screen.batch) else {
            return Ok(None);
        };
        let (view, image) = (upright.image.view, upright.image.image);
        if screen.batch >= self.batch {
            self.submit()?;
        }
        // the rows of the surface the screen shows are columns of the upright
        // picture, the pixels of each run down it from the bottom of a row
        let (width, height) = ((rows * scale) as f32, (row_pixels * scale) as f32);
        let (left, right) = ((first * scale) as f32, ((first + count) * scale) as f32);
        let (top, bottom) = (((row_pixels - screen.columns) * scale) as f32, (row_pixels * scale) as f32);
        Ok(Some(crate::GpuScreen {
            view,
            image,
            rect,
            batch: screen.batch,
            area: [left / width, top / height, (right - left) / width, (bottom - top) / height],
            bounds: [(left + 0.5) / width, (top + 0.5) / height, (right - 0.5) / width, (bottom - 0.5) / height],
            transposed: false,
        }))
    }

    /// the newest picture a display transfer left in a buffer for a screen,
    /// while guest memory still holds what the transfer wrote there, or the
    /// GPU has not written it back yet. from now on each picture it gets is
    /// kept as its batch finishes.
    pub(crate) fn screen(&mut self, addr: u32, (width, height): (u32, u32), stride: u32, format: ColorFormat, guest: &[u8]) -> Option<ScreenRef> {
        // the buffer the screen is rows of, maybe some rows into it
        let row_bytes = stride * Kind::Color(format).bytes();
        let found = self.surfaces.iter().position(|s| {
            !s.retired
                && s.kind == Kind::Color(format)
                && !s.tiled
                && s.width == stride
                && stride >= width
                && addr >= s.addr
                && (addr - s.addr).is_multiple_of(row_bytes)
                && (addr - s.addr) / row_bytes + height <= s.height
        })?;
        let batch = self.batch;
        let sampling = self.samples_screens();
        let s = &mut self.surfaces[found];
        s.asked = batch;
        let first = (addr - s.addr) / row_bytes;
        let shown = (first * row_bytes) as usize..((first + height) * row_bytes) as usize;
        if s.dirty.is_none() && !s.shadows(shown, guest) {
            return None;
        }
        let (surface, size) = (s.addr, (s.width, s.height));
        let batch = match &mut s.upright {
            // the picture the surface holds while nothing changed it, see Shot
            _ if sampling => s.shot.filter(|shot| shot.generation == s.generation).map(|shot| shot.batch)?,
            Some(upright) => upright.current.then_some(upright.batch)?,
            None => {
                let screen = s.screen.as_mut().filter(|screen| screen.current)?;
                screen.watched = true;
                screen.batch
            }
        };
        Some(ScreenRef { addr: surface, size, format, batch, rows: (first, height), columns: width })
    }

    /// a screen's picture upright, RGBA the way the screen shows it, and the
    /// scale it is at, waiting for the GPU to finish it when it has not yet.
    /// none once a later picture took its buffer.
    pub(crate) fn picture(&mut self, screen: ScreenRef) -> Result<Option<Picture>, String> {
        self.materialize_clears();
        // a presenter sharing the device has the pictures, the host none
        if self.direct {
            return Ok(None);
        }
        let (width, height) = screen.size;
        let find = |surfaces: &[Surface]| {
            surfaces.iter().position(|s| {
                s.addr == screen.addr && s.width == width && s.height == height && s.kind == Kind::Color(screen.format) && !s.tiled
            })
        };
        let picture = |surfaces: &[Surface], index: usize| {
            let capture = surfaces[index].screen.as_ref()?;
            capture.pictures.iter().find(|(batch, _)| *batch == screen.batch).map(|(_, image)| image.clone())
        };
        let Some(index) = find(&self.surfaces) else { return Ok(None) };
        let scale = self.scale;
        let crop = |image: Arc<Vec<u8>>| Some((crop(image, screen, scale), scale));
        if let Some(image) = picture(&self.surfaces, index) {
            return Ok(crop(image));
        }
        // the buffer holds it until a later picture is drawn over it
        if self.surfaces[index].screen.as_ref().is_none_or(|capture| capture.batch != screen.batch) {
            return Ok(None);
        }
        let t = std::time::Instant::now();
        let done = self.wait_for(screen.batch);
        note_caller(Caller::Picture, t);
        done?;
        if let Some(image) = picture(&self.surfaces, index) {
            return Ok(crop(image));
        }
        // its batch finished before a screen showed the surface
        self.read_picture(index)?;
        Ok(picture(&self.surfaces, index).and_then(crop))
    }

    /// reads the picture a finished batch left in a surface's screen buffer.
    fn read_picture(&mut self, index: usize) -> Result<(), String> {
        self.materialize_clears();
        let Some(capture) = self.surfaces[index].screen.as_mut() else { return Ok(()) };
        let buffer = &capture.buffer;
        if buffer.incoherent {
            let range = [vk::MappedMemoryRange::default().memory(buffer.memory).offset(0).size(vk::WHOLE_SIZE)];
            // SAFETY: the memory is mapped and the GPU is done with it
            unsafe { self.device.invalidate_mapped_memory_ranges(&range) }.map_err(vk_error("invalidate memory"))?;
        }
        // SAFETY: the batch that filled the buffer is done, and nothing
        // writes it again before this returns
        let data = unsafe { std::slice::from_raw_parts(buffer.mapped, buffer.size as usize) };
        capture.pictures.push_back((capture.batch, Arc::new(data.to_vec())));
        while capture.pictures.len() > 2 {
            capture.pictures.pop_front();
        }
        Ok(())
    }

    /// Dynamic-rendering transfer pipeline, created only when a fragment transfer is used.
    fn fragment_transfer_pipeline(&mut self) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
        if let Some(pass) = &self.fragment_transfer {
            return Ok((pass.layout, pass.pipeline));
        }
        // SAFETY: device object creation with create infos alive for each call. On
        // failure all objects created here are released; modules are no longer needed
        // once the pipeline is compiled (the fragment module follows Compute's lifetime).
        unsafe {
            let module = |spirv: &[u8]| -> Result<vk::ShaderModule, String> {
                let words = ash::util::read_spv(&mut Cursor::new(spirv)).map_err(|e| e.to_string())?;
                self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                    .map_err(vk_error("create a transfer shader"))
            };
            let vertex = module(include_bytes!("../../shaders/transfer.vert.spv"))?;
            let mut shader = vk::ShaderModule::null();
            let mut set_layout = vk::DescriptorSetLayout::null();
            let mut layout = vk::PipelineLayout::null();
            let result = (|| -> Result<vk::Pipeline, String> {
                shader = module(include_bytes!("../../shaders/transfer.frag.spv"))?;
                let bindings = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_count(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).stage_flags(vk::ShaderStageFlags::FRAGMENT)];
                set_layout = self.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default()
                    .flags(set_layout_flags(self.pushes)).bindings(&bindings), None)
                    .map_err(vk_error("create transfer descriptors"))?;
                let sets = [set_layout];
                let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::FRAGMENT).size(TRANSFER_CONSTANTS as u32 * 4)];
                layout = self.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sets).push_constant_ranges(&ranges), None).map_err(vk_error("create transfer layout"))?;
                let stages = [
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vertex).name(c"main"),
                    vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(shader).name(c"main"),
                ];
                let input = vk::PipelineVertexInputStateCreateInfo::default();
                let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
                let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
                let raster = vk::PipelineRasterizationStateCreateInfo::default().polygon_mode(vk::PolygonMode::FILL)
                    .cull_mode(vk::CullModeFlags::NONE).line_width(1.0);
                let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
                let attachments = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
                let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
                let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
                let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
                let formats = [COLOR_FORMAT];
                let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
                let info = vk::GraphicsPipelineCreateInfo::default().stages(&stages).vertex_input_state(&input)
                    .input_assembly_state(&assembly).viewport_state(&viewport).rasterization_state(&raster)
                    .multisample_state(&samples).color_blend_state(&blend).dynamic_state(&dynamic)
                    .layout(layout).push_next(&mut rendering);
                self.device.create_graphics_pipelines(self.pipeline_cache, &[info], None).map(|pipelines| pipelines[0])
                    .map_err(|(pipelines, error)| {
                        for pipeline in pipelines { self.device.destroy_pipeline(pipeline, None); }
                        format!("could not create transfer pipeline, {error}")
                    })
            })();
            self.device.destroy_shader_module(vertex, None);
            match result {
                Ok(pipeline) => {
                    self.fragment_transfer = Some(Compute { shader, set_layout, layout, pipeline });
                    Ok((layout, pipeline))
                }
                Err(error) => {
                    self.device.destroy_pipeline_layout(layout, None);
                    self.device.destroy_descriptor_set_layout(set_layout, None);
                    self.device.destroy_shader_module(shader, None);
                    Err(error)
                }
            }
        }
    }

    /// the pipeline display transfers run on, made the first time.
    fn transfer_pipeline(&mut self) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
        if self.transfer.is_none() {
            let images = [vk::DescriptorType::STORAGE_IMAGE; 2];
            self.transfer = Some(self.compute(TRANSFER_SPIRV, &images, TRANSFER_CONSTANTS as u32 * 4)?);
        }
        let transfer = self.transfer.as_ref().expect("made above");
        Ok((transfer.layout, transfer.pipeline))
    }

    /// the pipeline screens are turned upright into an image with, for a
    /// presenter sharing the device, made the first time.
    fn upright_image_pipeline(&mut self) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
        if self.upright_image.is_none() {
            let bindings = [vk::DescriptorType::STORAGE_IMAGE; 2];
            self.upright_image = Some(self.compute(UPRIGHT_IMAGE_SPIRV, &bindings, 2 * 4)?);
        }
        let upright = self.upright_image.as_ref().expect("made above");
        Ok((upright.layout, upright.pipeline))
    }

    /// the pipeline scaled screens are turned upright with, made the first
    /// time.
    fn upright_pipeline(&mut self) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
        if self.upright.is_none() {
            let bindings = [vk::DescriptorType::STORAGE_IMAGE, vk::DescriptorType::STORAGE_BUFFER];
            self.upright = Some(self.compute(UPRIGHT_SPIRV, &bindings, 2 * 4)?);
        }
        let upright = self.upright.as_ref().expect("made above");
        Ok((upright.layout, upright.pipeline))
    }

    /// the pipeline the bloom and brightening run on, see tone, made the
    /// first time.
    fn tone_pipeline(&mut self) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
        if self.tone.is_none() {
            self.tone = Some(self.compute(TONE_SPIRV, &[vk::DescriptorType::STORAGE_IMAGE; 3], 11 * 4)?);
        }
        let tone = self.tone.as_ref().expect("made above");
        Ok((tone.layout, tone.pipeline))
    }

    /// makes the pipelines of the transfers, the upright screens, depth
    /// reads and tone, which are otherwise made on first use, and says how
    /// many there are.
    pub(crate) fn make_fixed_pipelines(&mut self) -> Result<usize, String> {
        let made = [
            self.transfer_pipeline()?,
            self.fragment_transfer_pipeline()?,
            self.upright_pipeline()?,
            self.upright_image_pipeline()?,
            self.depth_pipeline()?,
            self.tone_pipeline()?,
        ];
        Ok(made.len())
    }

    /// whether this run writes the kept pipelines, see lock_kept.
    pub(crate) fn saves_pipelines(&self) -> bool {
        self.saves_pipelines && self.kept_pipelines.is_some()
    }

    /// the pipelines queued and not made yet, after waiting up to wait for
    /// one to come in.
    pub(crate) fn pipelines_left(&mut self, wait: std::time::Duration) -> usize {
        if self.compiler.outstanding > 0 {
            if let Ok(made) = self.compiler.made.recv_timeout(wait) {
                self.compiler.outstanding -= 1;
                self.take(made);
            }
        }
        self.collect();
        self.compiler.outstanding
    }

    /// the pipeline textures are read out of depth buffers with, made the
    /// first time.
    fn depth_pipeline(&mut self) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
        if self.depth.is_none() {
            let bindings = [vk::DescriptorType::SAMPLED_IMAGE, vk::DescriptorType::SAMPLED_IMAGE, vk::DescriptorType::STORAGE_IMAGE];
            self.depth = Some(self.compute(DEPTH_SPIRV, &bindings, 5 * 4)?);
        }
        let depth = self.depth.as_ref().expect("made above");
        Ok((depth.layout, depth.pipeline))
    }

    /// a compute pipeline running spirv, with a pushed descriptor per
    /// binding and push constants of push bytes.
    fn compute(&self, spirv: &[u8], bindings: &[vk::DescriptorType], push: u32) -> Result<Compute, String> {
        // SAFETY: plain object creation on our device, with create infos
        // that live as long as each call
        unsafe {
            let words = ash::util::read_spv(&mut Cursor::new(spirv)).map_err(|e| e.to_string())?;
            let shader = self
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(vk_error("create a shader module"))?;
            let bindings: Vec<_> = bindings
                .iter()
                .enumerate()
                .map(|(binding, &kind)| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(binding as u32)
                        .descriptor_type(kind)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let set_layout = self
                .device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().flags(set_layout_flags(self.pushes)).bindings(&bindings),
                    None,
                )
                .map_err(vk_error("create a descriptor set layout"))?;
            let set_layouts = [set_layout];
            let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(push)];
            let layout = self
                .device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&ranges),
                    None,
                )
                .map_err(vk_error("create a pipeline layout"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(shader)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
            let pipeline = self
                .device
                .create_compute_pipelines(self.pipeline_cache, &[info], None)
                .map_err(|(_, error)| format!("could not create a pipeline, {error}"))?[0];
            Ok(Compute { shader, set_layout, layout, pipeline })
        }
    }

    /// hands the batch being recorded to the GPU without waiting for it.
    /// recording goes on in another command buffer, once the GPU is done
    /// with the batch that used it last.
    fn submit(&mut self) -> Result<(), String> {
        // a fill waits for the next rendering into its buffer across batches: everything that
        // reads or writes the image some other way clears it first. what a screen may show
        // straight from the GPU, read in a submission of the presenter's, is cleared now.
        let shown: Vec<vk::Image> = self
            .surfaces
            .iter()
            .filter(|s| s.pending_clear.iter().any(Option::is_some))
            .filter(|s| s.screen.is_some() || s.upright.is_some() || s.twin_upright.is_some() || s.shot.is_some() || s.twin_shot.is_some())
            .flat_map(|s| [Some(s.image.image), s.twin.as_ref().map(|t| t.image)])
            .flatten()
            .collect();
        if !shown.is_empty() {
            self.materialize_clears_of(&shown);
        }
        let _timed = crate::timed(4);
        if !self.recording {
            return Ok(());
        }
        self.end_rendering();
        if let Some(error) = self.unbound.take() {
            return Err(error);
        }
        self.mark(Work::Other, true);
        if let Some(&pool) = self.timing.as_ref().and_then(|timing| timing.statistics.as_ref()?.get(&self.commands)) {
            // SAFETY: begun when the batch began, outside rendering
            unsafe { self.device.cmd_end_query(self.commands, pool, 0) };
        }
        self.retire_finished()?;
        if self.free.is_empty() {
            let t = std::time::Instant::now();
            let done = self.block(Wait::Room);
            note_caller(Caller::Room, t);
            done?;
        }
        // SAFETY: the command buffer is recording and gets submitted once
        let submitted = unsafe {
            self.device.end_command_buffer(self.commands).map_err(vk_error("end a command buffer")).and_then(|()| {
                let buffers = [self.commands];
                let submit = [vk::SubmitInfo::default().command_buffers(&buffers)];
                self.device.queue_submit(self.queue, &submit, self.fence).map_err(vk_error("submit"))
            })
        };
        // the buffer records no more either way: a barrier recorded into it
        // after a failed end or submit, a lost device's, crashes the driver
        self.recording = false;
        submitted?;
        let next = self.free.pop().expect("a frame was freed above");
        let submitted = Frame {
            commands: std::mem::replace(&mut self.commands, next.commands),
            fence: std::mem::replace(&mut self.fence, next.fence),
            ring: std::mem::replace(&mut self.ring, next.ring),
            sets: std::mem::replace(&mut self.sets, next.sets),
            pending: Some(self.batch),
        };
        self.in_flight.push_back(submitted);
        for surface in &mut self.surfaces {
            surface.checked = false;
        }
        self.used = 0;
        self.tables = None;
        self.copied_tables.clear();
        self.programs.clear();
        self.uniforms.at = None;
        self.shading.at = None;
        self.batch += 1;

        // textures nobody drew with for a while go, long after the GPU
        // last used them
        let batch = self.batch;
        let stale: Vec<usize> = self.textures.iter().filter(|(_, t)| batch - t.used > 600).map(|(&k, _)| k).collect();
        for key in stale {
            if let Some(texture) = self.textures.remove(&key) {
                self.destroy_image(&texture.image);
            }
        }
        // HD movie images and staging go once no movie has been drawn for a while
        if self.movie_images.iter().all(|held| batch - held.used > MOVIE_IDLE) && self.movie_staging.iter().all(|(_, used)| batch - used > MOVIE_IDLE) {
            for held in std::mem::take(&mut self.movie_images) {
                self.destroy_image(&held.image);
            }
            for (buffer, _) in std::mem::take(&mut self.movie_staging) {
                self.destroy_buffer(&buffer);
            }
        }
        for twin in [false, true] {
            let stale: Vec<DrawnTexture> = self.copies(twin).iter().filter(|(_, c)| batch - c.used > 600).map(|(&k, _)| k).collect();
            for key in stale {
                if let Some(copy) = self.copies(twin).remove(&key) {
                    self.destroy_image(&copy.image);
                }
            }
        }
        self.let_go_of_pictures();
        Ok(())
    }

    /// whether the pictures take most of the room they may, in bytes or in
    /// how many there are.
    fn crowded(&self) -> bool {
        self.replaced_bytes > self.replaced_budget / 8 * 7 || self.replaced.len() > self.replaced_most / 8 * 7
    }

    /// pictures read for textures no longer drawn go rather than wait in
    /// memory to be uploaded. uploaded ones stay, unless they take most of
    /// the room they may, when those unused for a second or so go, the
    /// longest unused first, none a batch in flight may still read.
    fn let_go_of_pictures(&mut self) {
        let batch = self.batch;
        self.waiting.retain(|_, (material, asked)| {
            let wanted = batch - *asked <= WAITING_IDLE;
            if !wanted {
                material.release();
            }
            wanted
        });
        // copies done for textures no longer drawn, their buffers are free
        let idle: Vec<u64> = self.copying.iter().filter(|(_, copy)| batch - copy.used > WAITING_IDLE && copy.done.load(Ordering::Acquire)).map(|(&hash, _)| hash).collect();
        for hash in idle {
            if let Some(copy) = self.copying.remove(&hash) {
                self.keep_staging(copy.staging);
            }
        }
        if !self.crowded() {
            return;
        }
        let mut idle: Vec<(u64, u64)> = self
            .replaced
            .iter()
            .filter(|(_, replaced)| batch - replaced.used > REPLACED_IDLE)
            .map(|(&hash, replaced)| (replaced.used, hash))
            .collect();
        idle.sort_unstable();
        for (_, hash) in idle {
            if self.replaced_bytes <= self.replaced_budget / 4 * 3 && self.replaced.len() <= self.replaced_most / 4 * 3 {
                break;
            }
            if let Some(replaced) = self.replaced.remove(&hash) {
                self.destroy_image(&replaced.image);
                self.replaced_bytes -= replaced.bytes;
            }
        }
    }

    /// waits for the GPU to finish everything handed to it.
    fn wait(&mut self) -> Result<(), String> {
        while !self.in_flight.is_empty() {
            self.block(Wait::Done)?;
        }
        Ok(())
    }

    /// waits for a batch, handing it to the GPU first if it is the one
    /// being recorded.
    fn wait_for(&mut self, batch: u64) -> Result<(), String> {
        if batch == self.batch {
            self.submit()?;
        }
        while self.in_flight.front().is_some_and(|frame| frame.pending.is_some_and(|pending| pending <= batch)) {
            self.block(Wait::Done)?;
        }
        Ok(())
    }

    /// retires the oldest batch in flight, timing the wait for it when the
    /// GPU's times are being measured.
    fn block(&mut self, why: Wait) -> Result<(), String> {
        let start = self.timing.is_some().then(std::time::Instant::now);
        self.retire_oldest()?;
        if let (Some(start), Some(timing)) = (start, self.timing.as_mut()) {
            let waited = &mut timing.waited[why as usize];
            waited.0 += start.elapsed().as_secs_f64() * 1e3;
            waited.1 += 1;
        }
        Ok(())
    }

    /// frees the batches the GPU already finished, oldest first.
    fn retire_finished(&mut self) -> Result<(), String> {
        while let Some(frame) = self.in_flight.front() {
            // SAFETY: a fence of ours, submitted with its batch
            let done = unsafe { self.device.get_fence_status(frame.fence) }.map_err(vk_error("ask the GPU"))?;
            if !done {
                break;
            }
            self.retire_oldest()?;
        }
        Ok(())
    }

    /// binds the descriptors the writes describe for the dispatches or draws recorded next:
    /// pushed, or written into a new set of the batch's where pushes are off. a set gets only
    /// what the writes hold, so draws then write every binding they use.
    fn bind_descriptors(
        &mut self,
        commands: vk::CommandBuffer,
        point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        writes: &[vk::WriteDescriptorSet],
    ) -> Result<(), String> {
        if self.pushes {
            // SAFETY: recording, the writes match the layout's pushed set
            unsafe { self.push.cmd_push_descriptor_set(commands, point, layout, 0, writes) };
            return Ok(());
        }
        let set_layout = if layout == self.layout {
            self.set_layout
        } else {
            [&self.transfer, &self.fragment_transfer, &self.depth, &self.upright, &self.upright_image, &self.tone]
                .into_iter()
                .flatten()
                .find(|compute| compute.layout == layout)
                .map(|compute| compute.set_layout)
                .ok_or("descriptors for a pipeline layout that isn't ours")?
        };
        let set = self.sets.allocate(&self.device, set_layout)?;
        let mut into = [vk::WriteDescriptorSet::default(); BINDINGS];
        assert!(writes.len() <= BINDINGS, "{} descriptor writes, at most {BINDINGS}", writes.len());
        for (into, write) in into.iter_mut().zip(writes) {
            *into = write.dst_set(set);
        }
        // SAFETY: a new set of this batch, recording, the writes match its layout
        unsafe {
            self.device.update_descriptor_sets(&into[..writes.len()], &[]);
            self.device.cmd_bind_descriptor_sets(commands, point, layout, 0, &[set], &[]);
        }
        Ok(())
    }

    /// waits for the oldest batch in flight and frees what it used.
    fn retire_oldest(&mut self) -> Result<(), String> {
        let Some(mut frame) = self.in_flight.pop_front() else { return Ok(()) };
        // SAFETY: the fence belongs to the batch, and the command buffer is
        // reset only once the GPU is done with it
        unsafe {
            let start = std::time::Instant::now();
            let waited = self.device.wait_for_fences(&[frame.fence], true, u64::MAX);
            note_wait(&FENCE_WAITS, start);
            waited.map_err(vk_error("wait for the GPU"))?;
            self.device.reset_fences(&[frame.fence]).map_err(vk_error("reset a fence"))?;
            self.device
                .reset_command_buffer(frame.commands, vk::CommandBufferResetFlags::empty())
                .map_err(vk_error("reset a command buffer"))?;
        }
        frame.sets.reset(&self.device)?;
        let batch = frame.pending.take();
        self.add_times(frame.commands)?;
        self.free.push(frame);
        // the buffers pictures were uploaded from in it
        if let Some(batch) = batch {
            let (done, waiting) = std::mem::take(&mut self.staged).into_iter().partition(|&(staged, _)| staged <= batch);
            self.staged = waiting;
            for (_, buffer) in done {
                self.keep_staging(buffer);
            }
        }
        // pictures for screens are read out before a later batch can draw
        // over them
        for index in 0..self.surfaces.len() {
            let finished = self.surfaces[index].screen.as_ref().is_some_and(|capture| capture.watched && Some(capture.batch) == batch);
            if finished {
                self.read_picture(index)?;
            }
        }
        Ok(())
    }

    /// writes the given surfaces back to guest memory, from their captures
    /// when those still hold them, else running the batch and reading them
    /// back.
    /// at debug level for zakuro_gpu::writeback, the surfaces a write-back is about to bring down
    /// and what asked for it
    fn log_write_back(&self, why: std::fmt::Arguments, dirty: &[usize]) {
        if dirty.is_empty() || !log::log_enabled!(target: "zakuro_gpu::writeback", log::Level::Debug) {
            return;
        }
        let what: Vec<String> = dirty
            .iter()
            .map(|&i| {
                let s = &self.surfaces[i];
                format!("0x{:08X} {}x{} {:?}{}", s.addr, s.width, s.height, s.kind, if s.tiled { "" } else { " linear" })
            })
            .collect();
        log::debug!(target: "zakuro_gpu::writeback", "{why} writes back {}", what.join(", "));
    }

    fn write_back<M: GpuMemory>(&mut self, memory: &mut M, dirty: Vec<usize>) -> Result<(), String> {
        // only what is read back needs its clear on the GPU first: the other buffers' clears
        // keep waiting for the passes that begin with them (LOAD_OP_CLEAR), as memory holds
        // the fills already
        for &index in &dirty {
            self.unhalve(index)?;
            if self.surfaces[index].pending_clear.iter().any(Option::is_some) {
                self.end_rendering();
                self.materialize_clear(index, false);
                self.materialize_clear(index, true);
            }
        }
        let start = std::time::Instant::now();
        let result = self.write_back_inner(memory, dirty);
        note_wait(&READBACKS, start);
        result
    }

    fn write_back_inner<M: GpuMemory>(&mut self, memory: &mut M, dirty: Vec<usize>) -> Result<(), String> {
        self.mark(Work::Download, false);
        let (captured, others): (Vec<usize>, Vec<usize>) =
            dirty.into_iter().partition(|&i| self.surfaces[i].captured().is_some());
        for &i in &others {
            // the CPU does read it after all
            let s = &mut self.surfaces[i];
            s.uncaptured = false;
            s.captures_unread = 0;
        }
        if !others.is_empty() {
            self.run(memory, others)?;
        }
        for i in captured {
            // running the others may have finished it already
            let Some(capture) = self.surfaces[i].captured() else { continue };
            let batch = capture.batch;
            self.wait_for(batch)?;
            let Some(capture) = self.surfaces[i].captured() else { continue };
            let buffer = &capture.buffer;
            let buffer_size = buffer.size;
            let _ = buffer_size;
            if buffer.incoherent {
                let range = [vk::MappedMemoryRange::default().memory(buffer.memory).offset(0).size(vk::WHOLE_SIZE)];
                // SAFETY: the memory is mapped and the GPU is done with it
                unsafe { self.device.invalidate_mapped_memory_ranges(&range) }.map_err(vk_error("invalidate memory"))?;
            }
            // SAFETY: the batch that filled the buffer is done, and nothing
            // writes it again before this returns
            let data = unsafe { std::slice::from_raw_parts(buffer.mapped, buffer.size as usize) };
            self.store(memory, i, data);
            if let Some(capture) = self.surfaces[i].capture.as_mut() {
                capture.read = true;
            }
        }
        Ok(())
    }

    /// runs what the batch recorded, then reads the given surfaces back and
    /// writes them to guest memory.
    fn run<M: GpuMemory>(&mut self, memory: &mut M, dirty: Vec<usize>) -> Result<(), String> {
        self.materialize_clears();
        self.begin()?;
        self.end_rendering();

        // room for every surface to write back, colors as RGBA, depth as a
        // word and stencil as a byte per sample. one with no image at the
        // console's resolution, a depth buffer on a GPU that can't blit them,
        // comes back at its scaled size and is scaled down here
        let scale = self.scale;
        let factor = move |s: &Surface| if scale > 1 && s.native.is_none() && matches!(s.kind, Kind::Depth(_)) { scale } else { 1 };
        // the columns each comes back with, its scaled image's left half where it is squeezed
        let columns: Vec<u32> = (0..self.surfaces.len()).map(|i| if factor(&self.surfaces[i]) > 1 { self.columns(i) } else { self.surfaces[i].width }).collect();
        let sizes: Vec<u64> = (0..self.surfaces.len())
            .map(|i| {
                let s = &self.surfaces[i];
                let pixels = (columns[i] * s.height * factor(s)) as u64;
                match s.kind {
                    Kind::Color(_) => pixels * 4,
                    Kind::Depth(_) => pixels * 5,
                }
            })
            .collect();
        let size_of = |i: usize| sizes[i];
        let total: u64 = dirty.iter().map(|&i| size_of(i)).sum();
        if total > self.readback.as_ref().map_or(0, |b| b.size) {
            if let Some(old) = self.readback.take() {
                // SAFETY: the old buffer was last used by a batch already
                // waited for
                unsafe {
                    self.device.destroy_buffer(old.buffer, None);
                    self.device.free_memory(old.memory, None);
                }
            }
            self.readback = Some(self.buffer(total.next_power_of_two(), vk::BufferUsageFlags::TRANSFER_DST, true)?);
        }

        let mut offsets = Vec::with_capacity(dirty.len());
        self.barrier();
        if self.scale > 1 {
            for &i in &dirty {
                self.blit(i, false);
            }
            self.barrier();
        }
        let readback = self.readback.as_ref().map_or(vk::Buffer::null(), |b| b.buffer);
        let mut offset = 0;
        for &i in &dirty {
            let s = &self.surfaces[i];
            let n = factor(s);
            let extent = vk::Extent3D { width: columns[i], height: s.height * n, depth: 1 };
            let region = |at: u64, aspect: vk::ImageAspectFlags| {
                vk::BufferImageCopy::default()
                    .buffer_offset(at)
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
                    .image_extent(extent)
            };
            let pixels = (columns[i] * s.height * n) as u64;
            let regions: Vec<_> = match s.kind {
                Kind::Color(_) => vec![region(offset, vk::ImageAspectFlags::COLOR)],
                Kind::Depth(_) => vec![
                    region(offset, vk::ImageAspectFlags::DEPTH),
                    region(offset + pixels * 4, vk::ImageAspectFlags::STENCIL),
                ],
            };
            let image = s.native.as_ref().unwrap_or(&s.image).image;
            // SAFETY: recording, outside rendering, into a buffer big enough
            // for every region
            self.unfenced = true;
            unsafe { self.device.cmd_copy_image_to_buffer(self.commands, image, vk::ImageLayout::GENERAL, readback, &regions) };
            offsets.push(offset);
            offset += size_of(i);
        }
        let to_host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        // SAFETY: recording
        unsafe { self.device.cmd_pipeline_barrier2(self.commands, &vk::DependencyInfo::default().memory_barriers(&to_host)) };

        self.submit()?;
        self.wait()?;
        let Some(readback) = self.readback.as_ref() else { return Ok(()) };
        if readback.incoherent {
            let range = [vk::MappedMemoryRange::default().memory(readback.memory).offset(0).size(vk::WHOLE_SIZE)];
            // SAFETY: the memory is mapped and the GPU is done with it
            unsafe { self.device.invalidate_mapped_memory_ranges(&range) }.map_err(vk_error("invalidate memory"))?;
        }
        let mapped = readback.mapped;
        for (&i, &offset) in dirty.iter().zip(&offsets) {
            // SAFETY: the GPU finished writing the buffer, and the range was
            // sized for this surface
            let data = unsafe { std::slice::from_raw_parts(mapped.add(offset as usize), size_of(i) as usize) };
            match factor(&self.surfaces[i]) {
                1 => self.store(memory, i, data),
                n => {
                    let (width, height) = (self.surfaces[i].width, self.surfaces[i].height);
                    let data = scale_down_depth(data, width, height, columns[i], n);
                    self.store(memory, i, &data);
                }
            }
        }
        Ok(())
    }

    /// writes what the GPU read back of a surface to guest memory.
    fn store<M: GpuMemory>(&mut self, memory: &mut M, index: usize, data: &[u8]) {
        // the drawing goes over some rows of a shadow a pixel stood in for
        self.surfaces[index].shadow();
        let s = &self.surfaces[index];
        let (width, height, kind, tiled) = (s.width, s.height, s.kind, s.tiled);
        let pixels = (width * height) as usize;
        // only the rows drawn, the others can be another buffer's by now
        let (first, last) = s.dirty.unwrap_or((0, height));
        let mut bytes = vec![0u8; pixels * kind.bytes() as usize];
        match kind {
            Kind::Color(format) => {
                let bpp = format.bytes_per_pixel();
                for y in first..last {
                    for x in 0..width {
                        let at = (((height - 1 - y) * width + x) * 4) as usize;
                        let rgba = [data[at], data[at + 1], data[at + 2], data[at + 3]];
                        let out = pixel_offset(tiled, x, y, width, bpp as u32);
                        format.encode(rgba, &mut bytes[out..out + bpp]);
                    }
                }
            }
            Kind::Depth(sample) => {
                let (depths, stencils) = data.split_at(pixels * 4);
                let floats = self.depth_format == FLOAT_DEPTH_FORMAT;
                for y in first..last {
                    for x in 0..width {
                        let i = ((height - 1 - y) * width + x) as usize;
                        let word = u32::from_le_bytes(depths[i * 4..i * 4 + 4].try_into().unwrap());
                        let d24 = if floats { d24_from_float(f32::from_bits(word)) } else { word & 0xFF_FFFF };
                        let out = morton_offset(x, y, width, sample) as usize;
                        match sample {
                            2 => {
                                let d16 = ((d24 as u64 * 0xFFFF + 0x7F_FFFF) / 0xFF_FFFF) as u16;
                                bytes[out..out + 2].copy_from_slice(&d16.to_le_bytes());
                            }
                            3 => bytes[out..out + 3].copy_from_slice(&d24.to_le_bytes()[..3]),
                            _ => {
                                let word = d24 | (stencils[i] as u32) << 24;
                                bytes[out..out + 4].copy_from_slice(&word.to_le_bytes());
                            }
                        }
                    }
                }
            }
        }
        let row = s.row_bytes() as usize;
        let addr = s.addr;
        let rows = first as usize * row..last as usize * row;
        let drawn = bytes[rows.clone()].to_vec();
        // what was written over the buffer since the image last matched it
        // came after the drawing and stays, the console's GPU had put its
        // pixels in memory first. the CPU's writes and the files services
        // read have them written back first, see guard_writes, this keeps
        // what anything else wrote, but for bytes it left as they were
        if s.shadow.len() == bytes.len() {
            let mut now = vec![0u8; rows.len()];
            memory.read(addr + rows.start as u32, &mut now);
            for ((out, &held), &was) in bytes[rows.clone()].iter_mut().zip(&now).zip(&s.shadow[rows.clone()]) {
                if held != was {
                    *out = held;
                }
            }
        }
        // and the bytes a fill wrote over since are memory's whatever they hold
        if let Some((from, to)) = s.stale {
            let (from, to) = ((from as usize).max(rows.start), (to as usize).min(rows.end));
            if from < to {
                let mut now = vec![0u8; to - from];
                memory.read(addr + from as u32, &mut now);
                bytes[from..to].copy_from_slice(&now);
            }
        }
        memory.write(addr + rows.start as u32, &bytes[rows.clone()]);
        let surface = &mut self.surfaces[index];
        if surface.shadow.len() == bytes.len() {
            // the image still matches what memory held where it did before,
            // and the rows written hold what it drew, what memory kept
            // instead shows as a change the next time it is looked up
            surface.shadow[rows].copy_from_slice(&drawn);
        } else {
            // what memory holds now, the rows drawn and the others as they were
            memory.read(addr, &mut bytes);
            surface.shadow = bytes;
        }
        surface.dirty = None;
        surface.guarded = None;
        surface.write_guarded = None;
        surface.cleared = None;
        // where a fill wrote, the image is behind memory, which it takes
        // again before it is used, whatever the shadow came to hold
        if surface.stale.take().is_some() {
            surface.shadow.clear();
            surface.pixel = None;
            surface.watch = None;
            surface.checked = false;
        }
    }
}

/// the range of memory to guard for the rows drawn, which joins the rows
/// guarded before, none when they all were.
fn widen(guarded: &mut Option<(u32, u32)>, dirty: Option<(u32, u32)>, addr: u32, row: u32) -> Option<(u32, u32)> {
    let (start, end) = dirty?;
    if guarded.is_some_and(|(from, to)| from <= start && end <= to) {
        return None;
    }
    // all of it, which overlaps what was guarded before and joins it
    let (start, end) = guarded.map_or((start, end), |(from, to)| (from.min(start), to.max(end)));
    *guarded = Some((start, end));
    Some((addr + start * row, (end - start) * row))
}

/// a color format as the transfer shader numbers it, the register's value.
pub(crate) fn format_index(format: ColorFormat) -> i32 {
    match format {
        ColorFormat::Rgba8 => 0,
        ColorFormat::Rgb8 => 1,
        ColorFormat::Rgb565 => 2,
        ColorFormat::Rgb5A1 => 3,
        ColorFormat::Rgba4 => 4,
    }
}

impl Drop for Hardware {
    fn drop(&mut self) {
        // the compiler first, it uses the cache, the layout and the modules
        let unclaimed = self.compiler.finish();
        // SAFETY: waits for the GPU before anything it uses goes
        unsafe {
            let _ = self.device.device_wait_idle();
            // threads still copying write into staging buffers
            for copy in self.copying.values() {
                while !copy.done.load(Ordering::Acquire) {
                    thread::yield_now();
                }
                self.destroy_buffer(&copy.staging);
            }
            for buffer in &self.spare {
                self.destroy_buffer(buffer);
            }
            if let Some(path) = self.kept_pipelines.as_ref().filter(|_| self.saves_pipelines) {
                save_pipeline_cache(&self.device, self.pipeline_cache, path);
                if let Some(keys) = self.compiler.queue.0.lock().unwrap_or_else(PoisonError::into_inner).keys.take().filter(|keys| !keys.is_empty()) {
                    save_keys(&keys_path(path), &keys, self.dynamic);
                }
            }
            self.device.destroy_pipeline_cache(self.pipeline_cache, None);
            for texture in self.textures.values() {
                self.destroy_image(&texture.image);
            }
            for copy in self.copies.values().chain(self.twin_copies.values()) {
                self.destroy_image(&copy.image);
            }
            for replaced in self.replaced.values() {
                self.destroy_image(&replaced.image);
            }
            for held in &self.movie_images {
                self.destroy_image(&held.image);
            }
            for (_, image) in &self.held_images {
                self.destroy_image(image);
            }
            for (_, _, image) in &self.tone_images {
                self.destroy_image(image);
            }
            for (buffer, _) in &self.movie_staging {
                self.destroy_buffer(buffer);
            }
            for (_, buffer) in &self.staged {
                self.destroy_buffer(buffer);
            }
            for surface in &self.surfaces {
                self.destroy_image(&surface.image);
                let uprights = [&surface.upright, &surface.twin_upright].into_iter().flatten().map(|upright| &upright.image);
                for image in [&surface.native, &surface.twin, &surface.half].into_iter().flatten().chain(uprights) {
                    self.destroy_image(image);
                }
            }
            self.destroy_image(&self.blank);
            for block in self.image_pool.borrow().iter() {
                self.device.free_memory(block.memory, None);
            }
            let captures = self.surfaces.iter().flat_map(|s| [&s.capture, &s.screen]).filter_map(|c| c.as_ref().map(|c| &c.buffer));
            let rings = self.free.iter().chain(&self.in_flight).map(|frame| &frame.ring);
            let buffers = [Some(&self.ring), Some(&self.heap), self.readback.as_ref()].into_iter().flatten().chain(rings);
            for buffer in buffers.chain(captures) {
                self.device.destroy_buffer(buffer.buffer, None);
                self.device.free_memory(buffer.memory, None);
            }
            for compute in [&self.transfer, &self.fragment_transfer, &self.depth, &self.upright, &self.upright_image, &self.tone].into_iter().flatten() {
                self.device.destroy_pipeline(compute.pipeline, None);
                self.device.destroy_pipeline_layout(compute.layout, None);
                self.device.destroy_descriptor_set_layout(compute.set_layout, None);
                self.device.destroy_shader_module(compute.shader, None);
            }
            for &pipeline in self.pipelines.values().chain(&unclaimed) {
                self.device.destroy_pipeline(pipeline, None);
            }
            for &sampler in self.samplers.values() {
                self.device.destroy_sampler(sampler, None);
            }
            self.device.destroy_shader_module(self.vertex_shader, None);
            self.device.destroy_shader_module(self.fragment_shader, None);
            self.device.destroy_shader_module(self.depth_fragment_shader, None);
            self.device.destroy_shader_module(self.shade_shader, None);
            for &module in self.modules.values() {
                self.device.destroy_shader_module(module, None);
            }
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_fence(self.fence, None);
            self.sets.destroy(&self.device);
            for frame in self.free.iter().chain(&self.in_flight) {
                self.device.destroy_fence(frame.fence, None);
                frame.sets.destroy(&self.device);
            }
            self.device.destroy_command_pool(self.pool, None);
            // the device goes with the last of the presenter and this
        }
    }
}

// SAFETY: the mapped pointers belong to buffers only this value uses, and
// Vulkan handles may move between threads
unsafe impl Send for Hardware {}

/// the part of a buffer's upright picture a screen shows. a row of the
/// buffer is a column of the picture, and a row's first pixels are the
/// bottom of the screen, a longer row reaches past its top.
fn crop(image: Arc<Vec<u8>>, screen: ScreenRef, scale: u32) -> Arc<Vec<u8>> {
    let (row_pixels, rows) = screen.size;
    let (first, count) = screen.rows;
    if first == 0 && count == rows && screen.columns == row_pixels {
        return image;
    }
    let width = (rows * scale) as usize;
    let (left, right) = ((first * scale) as usize, ((first + count) * scale) as usize);
    let (top, bottom) = (((row_pixels - screen.columns) * scale) as usize, (row_pixels * scale) as usize);
    let mut out = Vec::with_capacity((right - left) * (bottom - top) * 4);
    for y in top..bottom {
        out.extend_from_slice(&image[(y * width + left) * 4..(y * width + right) * 4]);
    }
    Arc::new(out)
}

/// the Vulkan logic op for one of the PICA's.
fn logic_op(op: LogicOp) -> vk::LogicOp {
    match op {
        LogicOp::Clear => vk::LogicOp::CLEAR,
        LogicOp::And => vk::LogicOp::AND,
        LogicOp::AndReverse => vk::LogicOp::AND_REVERSE,
        LogicOp::Copy => vk::LogicOp::COPY,
        LogicOp::Set => vk::LogicOp::SET,
        LogicOp::CopyInverted => vk::LogicOp::COPY_INVERTED,
        LogicOp::Noop => vk::LogicOp::NO_OP,
        LogicOp::Invert => vk::LogicOp::INVERT,
        LogicOp::Nand => vk::LogicOp::NAND,
        LogicOp::Or => vk::LogicOp::OR,
        LogicOp::Nor => vk::LogicOp::NOR,
        LogicOp::Xor => vk::LogicOp::XOR,
        LogicOp::Equivalent => vk::LogicOp::EQUIVALENT,
        LogicOp::AndInverted => vk::LogicOp::AND_INVERTED,
        LogicOp::OrReverse => vk::LogicOp::OR_REVERSE,
        LogicOp::OrInverted => vk::LogicOp::OR_INVERTED,
    }
}

/// texels, rows of width, at n times their size each way, each the square
/// of them that a nearest blit up makes of it.
fn scale_up<T: Copy>(texels: &[T], width: u32, height: u32, columns: u32, n: u32) -> Vec<T> {
    let (width, height, columns, n) = (width as usize, height as usize, columns as usize, n as usize);
    let mut scaled = Vec::with_capacity(columns * height * n);
    for row in texels.chunks(width).take(height) {
        let start = scaled.len();
        // each column the texel it falls in, n of them a texel at the full scale
        scaled.extend((0..columns).map(|x| row[x * width / columns]));
        for _ in 1..n {
            scaled.extend_from_within(start..start + columns);
        }
    }
    scaled
}

/// a depth buffer read back at n times its size, its words then its
/// stencil bytes, at its own size, each pixel the one a nearest blit down
/// takes, the one at the middle of the square it was scaled to. at an even
/// n the middle falls between two texels, where GPUs' blits pick either
/// one as their rounding goes, and this takes the one the spec's floor does.
fn scale_down_depth(data: &[u8], width: u32, height: u32, columns: u32, n: u32) -> Vec<u8> {
    let (width, height, n) = (width as usize, height as usize, n as usize);
    let scaled = columns as usize;
    let (words, stencil) = data.split_at(scaled * height * n * 4);
    let mut out = vec![0u8; width * height * 5];
    let (out_words, out_stencil) = out.split_at_mut(width * height * 4);
    for y in 0..height {
        for x in 0..width {
            // the middle of the columns it was scaled to, x * n + n / 2 at the full scale
            let from = (y * n + n / 2) * scaled + (2 * x + 1) * scaled / (2 * width);
            let to = y * width + x;
            out_words[to * 4..to * 4 + 4].copy_from_slice(&words[from * 4..from * 4 + 4]);
            out_stencil[to] = stencil[from];
        }
    }
    out
}

/// the float FLOAT_DEPTH_FORMAT holds a 24-bit depth as, the one nearest
/// what it stands for, which clearing a depth buffer to it gives in either
/// format. d24_from_float gives the 24 bits back.
fn float_depth(d24: u32) -> f32 {
    d24 as f32 / 16_777_215.0
}

/// the 24-bit depth nearest a float one, a half going up, as depth.comp
/// works it out too, and as DEPTH_FORMAT would hold what was drawn, give or
/// take how the GPU rounds halves.
fn d24_from_float(depth: f32) -> u32 {
    (depth as f64 * 16_777_215.0 + 0.5).floor().clamp(0.0, 16_777_215.0) as u32
}

/// whether the renderer can draw on a GPU, Vulkan 1.3, depth clamping and a
/// depth format, see depth_format. Push descriptors are not needed: where the
/// GPU lacks them (Arm's Mali) descriptors are written into sets, see pushes_descriptors.
fn renders_on(instance: &ash::Instance, device: vk::PhysicalDevice) -> bool {
    // SAFETY: queries on a GPU of the instance
    let (properties, features) =
        unsafe { (instance.get_physical_device_properties(device), instance.get_physical_device_features(device)) };
    properties.api_version >= vk::API_VERSION_1_3 && features.depth_clamp == vk::TRUE && depth_format(instance, device).is_some()
}

/// whether the GPU has VK_KHR_push_descriptor, which render_device then enables.
fn has_push_descriptor(instance: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    // SAFETY: a query on a GPU of the instance
    let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    extensions.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::khr::push_descriptor::NAME))
}

/// the format a GPU draws depth buffers into, DEPTH_FORMAT, the console's
/// 24 bits, or where it can't, FLOAT_DEPTH_FORMAT. Vulkan has every GPU do
/// one of the two, AMD's and Apple's only the floats. ZAKURO_FLOAT_DEPTH set has the
/// floats wherever the GPU does them, to tell the two apart.
fn depth_format(instance: &ash::Instance, device: vk::PhysicalDevice) -> Option<vk::Format> {
    let draws_into = |format| {
        // SAFETY: a query on a GPU of the instance
        let features = unsafe { instance.get_physical_device_format_properties(device, format) }.optimal_tiling_features;
        // sampled too, for copy_depth
        features.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE)
    };
    let mut formats = [DEPTH_FORMAT, FLOAT_DEPTH_FORMAT];
    if crate::backend::renderer_options().map_or_else(|| std::env::var_os("ZAKURO_FLOAT_DEPTH").is_some(), |options| options.float_depth) {
        formats.reverse();
    }
    formats.into_iter().find(|&format| draws_into(format))
}

/// whether the renderer can draw on a GPU through a family of its queues,
/// which has to do compute as well, for display transfers.
pub(crate) fn can_render(instance: &ash::Instance, device: vk::PhysicalDevice, family: u32) -> bool {
    // SAFETY: as above
    let families = unsafe { instance.get_physical_device_queue_family_properties(device) };
    let both = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
    families.get(family as usize).is_some_and(|f| f.queue_flags.contains(both)) && renders_on(instance, device)
}

/// a device the renderer draws with, on a GPU can_render or pick chose,
/// with the extensions given besides its own. it owns the instance from then
/// on, destroying it when it goes, which stays the caller's when it fails.
pub(crate) fn render_device(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    family: u32,
    extra: &[*const std::ffi::c_char],
) -> Result<SharedDevice, String> {
    let priorities = [1.0];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
    let mut extensions = Vec::new();
    if has_push_descriptor(instance, physical) {
        extensions.push(ash::khr::push_descriptor::NAME.as_ptr());
    }
    extensions.extend_from_slice(extra);
    extensions.extend(crate::instance::portability_subset(instance, physical).map(std::ffi::CStr::as_ptr));
    // SAFETY: the physical device came from this instance
    let supported = unsafe { instance.get_physical_device_features(physical) };
    let logic_ops = supported.logic_op == vk::TRUE;
    let dynamic = dynamic_state(instance, physical, logic_ops);
    if dynamic.blend {
        extensions.push(ash::ext::extended_dynamic_state3::NAME.as_ptr());
    }
    if dynamic.logic_op {
        extensions.push(ash::ext::extended_dynamic_state2::NAME.as_ptr());
    }
    if dynamic.vertex_input {
        extensions.push(ash::ext::vertex_input_dynamic_state::NAME.as_ptr());
    }
    let mut blend_state = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
        .extended_dynamic_state3_color_blend_enable(true)
        .extended_dynamic_state3_color_blend_equation(true)
        .extended_dynamic_state3_color_write_mask(true)
        .extended_dynamic_state3_logic_op_enable(dynamic.logic_op);
    let mut logic_op_state = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default().extended_dynamic_state2_logic_op(true);
    let mut vertex_input_features = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default().vertex_input_dynamic_state(true);
    // what the GPU shades counted along with its times
    let statistics = std::env::var_os("ZAKURO_GPU_TIMES").is_some() && supported.pipeline_statistics_query == vk::TRUE;
    let frame_generation = crate::backend::renderer_options().is_some_and(|options| options.frame_generation);
    // development switch: ZAKURO_ROBUST (debug.zakuro.robust on Android) makes reads past a bound buffer
    // range give zero rather than fault the GPU, to tell an out-of-range read from other device losses
    let robust = std::env::var_os("ZAKURO_ROBUST").is_some() && supported.robust_buffer_access == vk::TRUE;
    if robust {
        log::warn!("robust buffer access on (ZAKURO_ROBUST)");
    }
    let features = vk::PhysicalDeviceFeatures::default()
        .robust_buffer_access(robust)
        .depth_clamp(true)
        .logic_op(logic_ops)
        .pipeline_statistics_query(statistics)
        .shader_storage_image_extended_formats(frame_generation && supported.shader_storage_image_extended_formats == vk::TRUE)
        .shader_storage_image_write_without_format(frame_generation && supported.shader_storage_image_write_without_format == vk::TRUE);
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default().vulkan_memory_model(true);
    // the cache control, to make a pipeline only when the cache on disk
    // has it, every Vulkan 1.3 device does
    let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
        .dynamic_rendering(true)
        .synchronization2(true)
        .pipeline_creation_cache_control(true);
    let mut info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .enabled_extension_names(&extensions)
        .enabled_features(&features)
        .push_next(&mut features13);
    if dynamic.blend {
        info = info.push_next(&mut blend_state);
    }
    if frame_generation {
        info = info.push_next(&mut features12);
    }
    if dynamic.logic_op {
        info = info.push_next(&mut logic_op_state);
    }
    if dynamic.vertex_input {
        info = info.push_next(&mut vertex_input_features);
    }
    // SAFETY: the caller checked the device has all of this
    let device = unsafe { instance.create_device(physical, &info, None) }.map_err(vk_error("create a device"))?;
    // SAFETY: a queue the device was made with
    let queue = unsafe { device.get_device_queue(family, 0) };
    let (_entry, instance) = (entry.clone(), instance.clone());
    Ok(SharedDevice { _entry, instance, physical, family, device, queue, logic_ops, statistics, dynamic })
}

/// which of the blend state the device lets draws set as they go, none
/// with ZAKURO_STATIC_BLEND set, to compare the two.
fn dynamic_state(instance: &ash::Instance, physical: vk::PhysicalDevice, logic_ops: bool) -> Dynamic {
    let static_blend = crate::backend::renderer_options().map_or_else(|| std::env::var_os("ZAKURO_STATIC_BLEND").is_some(), |options| options.static_blend);
    // SAFETY: the physical device came from this instance
    let available = unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap_or_default();
    let has = |name: &std::ffi::CStr| available.iter().any(|e| e.extension_name_as_c_str() == Ok(name));
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
    // SAFETY: the physical device came from this instance, which is Vulkan 1.3
    unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
    // Qualcomm's proprietary driver (Adreno 740 0.676.53) corrupts vertex attributes / UVs
    // under VK_EXT_vertex_input_dynamic_state (solid single-texel colors on NSMB2 models),
    // while Mesa Turnip handles it cleanly. ZAKURO_VERTEX_INPUT=1 or 0 overrides the choice.
    let allow_vi = match std::env::var("ZAKURO_VERTEX_INPUT") {
        Ok(value) => value != "0",
        Err(_) => driver.driver_id != vk::DriverId::QUALCOMM_PROPRIETARY,
    };
    let (three, two, vi) = (
        !static_blend && has(ash::ext::extended_dynamic_state3::NAME),
        !static_blend && has(ash::ext::extended_dynamic_state2::NAME),
        allow_vi && has(ash::ext::vertex_input_dynamic_state::NAME),
    );
    let mut supported3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
    let mut supported2 = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
    let mut supported_vi = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default();
    {
        let mut features = vk::PhysicalDeviceFeatures2::default();
        if three {
            features = features.push_next(&mut supported3);
        }
        if two {
            features = features.push_next(&mut supported2);
        }
        if vi {
            features = features.push_next(&mut supported_vi);
        }
        // SAFETY: as above, with a chain of structures that live as long
        unsafe { instance.get_physical_device_features2(physical, &mut features) };
    }
    let blend = three
        && supported3.extended_dynamic_state3_color_blend_enable == vk::TRUE
        && supported3.extended_dynamic_state3_color_blend_equation == vk::TRUE
        && supported3.extended_dynamic_state3_color_write_mask == vk::TRUE;
    let logic_op = blend
        && logic_ops
        && two
        && supported2.extended_dynamic_state2_logic_op == vk::TRUE
        && supported3.extended_dynamic_state3_logic_op_enable == vk::TRUE;
    let vertex_input = vi && supported_vi.vertex_input_dynamic_state == vk::TRUE;
    Dynamic { blend, logic_op, vertex_input }
}

/// a device of the renderer's own, on the GPU pick chooses.
pub(crate) fn own_device() -> Result<SharedDevice, String> {
    let entry = crate::instance::entry().map_err(|e| format!("no Vulkan loader, {e}"))?;
    own_device_on(entry, &[], &[])
}

/// own_device, on the Vulkan library given, with the instance and device
/// extensions given too.
pub(crate) fn own_device_on(entry: ash::Entry, instance_extensions: &[*const std::ffi::c_char], device_extensions: &[*const std::ffi::c_char]) -> Result<SharedDevice, String> {
    let app = vk::ApplicationInfo::default().application_name(c"zakuro").api_version(vk::API_VERSION_1_3);
    let instance = crate::instance::new(&entry, &app, instance_extensions).map_err(vk_error("create an instance"))?;
    let made = pick(&instance).and_then(|(physical, family)| render_device(&entry, &instance, physical, family, device_extensions));
    if made.is_err() {
        // SAFETY: nothing made from the instance is left
        unsafe { instance.destroy_instance(None) };
    }
    made
}

/// the device to draw with and its graphics queue family, a discrete GPU
/// when there is one.
fn pick(instance: &ash::Instance) -> Result<(vk::PhysicalDevice, u32), String> {
    // SAFETY: queries on an instance we own
    let devices = unsafe { instance.enumerate_physical_devices() }.map_err(vk_error("list the GPUs"))?;
    let mut best: Option<(u32, vk::PhysicalDevice, u32)> = None;
    for device in devices {
        // SAFETY: as above
        let (properties, families) =
            unsafe { (instance.get_physical_device_properties(device), instance.get_physical_device_queue_family_properties(device)) };
        let Some(family) = families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS)) else { continue };
        if !renders_on(instance, device) {
            continue;
        }
        let rank = match properties.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 0,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
            _ => 2,
        };
        if best.is_none_or(|(best, ..)| rank < best) {
            best = Some((rank, device, family as u32));
        }
    }
    best.map(|(_, device, family)| (device, family))
        .ok_or_else(|| "no GPU with Vulkan 1.3, depth clamping and a depth format".to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_read_at_another_width_move_in_runs_within_rows_of_both() {
        // tiles 6..14 of a buffer 8 tiles wide are tiles 6..8 of its first row and 0..6 of
        // its second; at 4 wide, tiles 2..4 of the second row and the third and fourth
        assert_eq!(tile_moves(6, 8, 6, 4, 8), vec![((6, 0), (2, 1), 2), ((0, 1), (0, 2), 4), ((4, 1), (0, 3), 2)]);
        // the same width, a whole row and part of the next
        assert_eq!(tile_moves(0, 4, 8, 4, 6), vec![((0, 0), (0, 2), 4), ((0, 1), (0, 3), 2)]);
        assert!(tile_moves(3, 4, 0, 2, 0).is_empty());
        assert_eq!(tile_rows(6, 8, 8), (0, 16));
        assert_eq!(tile_rows(16, 8, 8), (16, 24));
    }

    #[test]
    fn only_a_rectangle_split_on_a_diagonal_covers_the_window() {
        let at = |x: f32, y: f32| Screen {
            x,
            y,
            z: 0.0,
            inv_w: 1.0,
            color_over_w: [0.0; 4],
            texcoords_over_w: [[0.0; 2]; 3],
            quaternion_over_w: [0.0; 4],
            view_over_w: [0.0; 3],
            texcoord0_w_over_w: 1.0,
        };
        // Echoes' copy down of its scene, 240 of a 256-wide buffer
        let quad = [at(0.0, 400.0), at(0.0, 0.0), at(240.0, 400.0), at(240.0, 0.0)];
        assert!(covers(&quad, &[0, 1, 2, 2, 1, 3], (240.0, 400.0)));
        // past the window is fine, short of it is not
        let wide = [at(-8.0, 410.0), at(-8.0, -2.0), at(250.0, 410.0), at(250.0, -2.0)];
        assert!(covers(&wide, &[0, 1, 2, 2, 1, 3], (240.0, 400.0)));
        let short = [at(1.0, 400.0), at(1.0, 0.0), at(240.0, 400.0), at(240.0, 0.0)];
        assert!(!covers(&short, &[0, 1, 2, 2, 1, 3], (240.0, 400.0)));
        // the same half twice, halves along different diagonals, one triangle
        assert!(!covers(&quad, &[0, 1, 2, 2, 1, 0], (240.0, 400.0)));
        assert!(!covers(&quad, &[0, 1, 2, 0, 1, 3], (240.0, 400.0)));
        assert!(!covers(&quad, &[0, 1, 2], (240.0, 400.0)));
        // a point inside the rectangle
        let inner = [at(0.0, 400.0), at(0.0, 0.0), at(240.0, 400.0), at(120.0, 200.0)];
        assert!(!covers(&inner, &[0, 1, 2, 2, 1, 3], (240.0, 400.0)));
    }

    #[test]
    fn the_state_of_echoes_copy_downs_lets_them_replace_their_buffers() {
        let (lighting, procedural, fog) = (Tables::default(), proctex::Tables::default(), fog::Table::default());
        let textures = [None, None, None];
        // the registers of Echoes' battle draws into its 256x400 buffers
        let state = |blend: u32, mask: u32, scissor: [i32; 4], depth: Option<(u32, u32)>| {
            let mut registers = vec![0u32; 0x300];
            registers[REG_COLOR_OPERATION] = 0x00E4_0100;
            registers[REG_ALPHA_TEST] = 0x10;
            registers[REG_STENCIL_TEST] = 0xFF00_FF10;
            registers[REG_BLEND_FUNC] = blend;
            registers[REG_DEPTH_COLOR_MASK] = mask;
            registers[REG_COLOR_BUFFER_WRITE] = 15;
            registers[REG_DEPTH_STENCIL_WRITE] = if depth.is_some() { 2 } else { 0 };
            let draw = Draw {
                registers: &registers,
                target: 0x1F00_0000,
                format: ColorFormat::Rgba8,
                width: 256,
                height: 400,
                scissor,
                depth,
                depth_map: DepthMap::read(&registers),
                geometry: Geometry::Placed { vertices: &[], indices: &[] },
                textures: &textures,
                lighting: None,
                tables: &lighting,
                proctex: false,
                proctex_tables: &procedural,
                fog: false,
                fog_table: &fog,
            };
            let may = may_replace(&draw);
            (may.color, may.depth)
        };
        let whole = [0, 0, 240, 400];
        let depth = Some((0x1F30_0000, 3));
        // the scene copied down, blending ONE and ZERO
        assert_eq!(state(0x0101_0000, 0xF10, whole, None), (true, false));
        // its depth copied down, the test passing always and written, the color kept (ZERO and ONE)
        assert_eq!(state(0x1010_0000, 0x1F11, whole, depth), (false, true));
        // the depth tested, less or equal
        assert_eq!(state(0x0101_0000, 0x1F51, whole, depth), (false, false));
        // the UI blended over it, and a scissor short of the rows
        assert_eq!(state(0x7676_0000, 0xF10, whole, None), (false, false));
        assert_eq!(state(0x0101_0000, 0xF10, [0, 0, 240, 320], None), (false, false));
    }

    #[test]
    fn pooled_ranges_are_carved_and_joined() {
        let mut free = vec![(0, 100)];
        assert_eq!(carve(&mut free, 10, 16), Some(0));
        assert_eq!(carve(&mut free, 10, 16), Some(16));
        assert_eq!(free, [(10, 6), (26, 74)]);
        assert_eq!(carve(&mut free, 80, 1), None);
        uncarve(&mut free, 16, 10);
        assert_eq!(free, [(10, 90)]);
        uncarve(&mut free, 0, 10);
        assert_eq!(free, [(0, 100)]);
    }

    #[test]
    fn fragment_and_compute_transfers_have_identical_bytes() {
        let mut hardware = Hardware::new().expect("Vulkan device for transfer comparison");
        // (render scale, downscale, flip, output format, source row, output rows).
        // The third case starts writing eight rows into the target image; untouched
        // pixels on both sides must retain their sentinel bytes.
        for (n, scale, flip, format, row, rows) in [
            (1, (2, 1), 1, 2, 0, 32),
            (2, (1, 1), 0, 0, 0, 32),
            (1, (1, 1), 0, 0, 4, 24),
        ] {
            assert_eq!(hardware.set_scale(n), n);
            hardware.begin().unwrap();
            let side = 32 * n;
            let bytes = u64::from(side * side * 4);
            let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
            let source = hardware.image(side, side, COLOR_FORMAT, usage, vk::ImageAspectFlags::COLOR).unwrap();
            let targets: [_; 2] = std::array::from_fn(|_| hardware.image(side, side, COLOR_FORMAT, usage, vk::ImageAspectFlags::COLOR).unwrap());
            let readback = hardware.buffer(bytes * 2, vk::BufferUsageFlags::TRANSFER_DST, true).unwrap();
            let offset = hardware.stage(bytes * 2, 16).unwrap();
            let staging = hardware.ring(offset, bytes * 2);
            for (i, pixel) in staging[..bytes as usize].chunks_exact_mut(4).enumerate() {
                pixel.copy_from_slice(&[(i * 17) as u8, (i / side as usize * 29) as u8, (i * 53 + 11) as u8, (i * 7) as u8]);
            }
            staging[bytes as usize..].fill(73);
            let region = |offset| vk::BufferImageCopy::default().buffer_offset(offset)
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                .image_extent(vk::Extent3D { width: side, height: side, depth: 1 });
            // SAFETY: all regions cover allocated images/buffers, recording outside rendering.
            unsafe {
                hardware.device.cmd_copy_buffer_to_image(hardware.commands, hardware.ring.buffer, source.image, vk::ImageLayout::GENERAL, &[region(offset)]);
                for target in &targets {
                    hardware.device.cmd_copy_buffer_to_image(hardware.commands, hardware.ring.buffer, target.image, vk::ImageLayout::GENERAL, &[region(offset + bytes)]);
                }
            }
            let width = side / scale.0;
            let height = rows * n;
            let constants = [width as i32, height as i32, height as i32, side as i32,
                scale.0 as i32, scale.1, flip, 0, format, (row * n) as i32, side as i32, 0];
            for (i, target) in targets.iter().enumerate() {
                // The same selector as experiment bit 22, without modifying global state.
                hardware.dispatch_transfer_path((source.transfer_view(), target.transfer_view()), constants, (width, height), i == 1).unwrap();
                assert!(hardware.rendering.is_none());
                assert!(hardware.set.pipeline.is_none());
                assert!(hardware.pushed.iter().all(Option::is_none));
                hardware.barrier();
                // SAFETY: the destination region is within the mapped readback allocation.
                unsafe {
                    hardware.device.cmd_copy_image_to_buffer(hardware.commands, target.image, vk::ImageLayout::GENERAL, readback.buffer, &[region(i as u64 * bytes)]);
                }
            }
            assert!(hardware.fragment_transfer.is_some());
            assert!(hardware.transfer.is_some());
            hardware.submit().unwrap();
            hardware.wait().unwrap();
            // SAFETY: GPU work has completed and the buffer is mapped for its full size.
            unsafe {
                if readback.incoherent {
                    let range = [vk::MappedMemoryRange::default().memory(readback.memory).size(vk::WHOLE_SIZE)];
                    hardware.device.invalidate_mapped_memory_ranges(&range).unwrap();
                }
                let data = std::slice::from_raw_parts(readback.mapped, (bytes * 2) as usize);
                let (fragment, compute) = data.split_at(bytes as usize);
                assert_eq!(fragment, compute, "scale {n}, downscale {scale:?}, flip {flip}, format {format}, row {row}");
                assert!(fragment.iter().any(|&byte| byte != 73));
                for y in 0..side {
                    for x in 0..side {
                        if y < side - height || x >= width {
                            let at = ((y * side + x) * 4) as usize;
                            assert_eq!(&fragment[at..at + 4], &[73; 4], "outside transfer at {x},{y}");
                        }
                    }
                }
            }
            hardware.destroy_buffer(&readback);
            hardware.destroy_image(&source);
            for target in &targets { hardware.destroy_image(target); }
        }
    }

    fn sample_keys() -> Vec<PipelineKey> {
        let mut fragment = GENERIC;
        fragment[3] = 0xDEAD_BEEF;
        vec![
            PipelineKey { blend: Some(0x1234_5678), logic_op: None, mask: 0xA, depth: true, vertex: VertexStage::Interpreted, fragment },
            PipelineKey { blend: None, logic_op: Some(LogicOp::OrInverted), mask: 0xF, depth: false, vertex: VertexStage::Placed, fragment: GENERIC },
        ]
    }

    #[test]
    fn pipeline_keys_round_trip_and_bad_files_are_ignored() {
        let dynamic = Dynamic { blend: true, logic_op: false, vertex_input: false };
        let keys = sample_keys();
        let bytes = encode_keys(&keys, dynamic);
        assert_eq!(decode_keys(&bytes, dynamic), keys);
        assert!(decode_keys(&bytes, Dynamic::default()).is_empty(), "another blend state");
        for cut in [0, 3, 11, 12 + KEY_BYTES / 2, bytes.len() - 1] {
            assert!(decode_keys(&bytes[..cut], dynamic).is_empty(), "cut at {cut}");
        }
        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(decode_keys(&bad, dynamic).is_empty());
        let mut bad = bytes.clone();
        bad[13] = 200;
        assert!(decode_keys(&bad, dynamic).is_empty(), "unknown logic op");
        let path = std::env::temp_dir().join(format!("zakuro-keys-{}.keys", std::process::id()));
        save_keys(&path, &keys, dynamic);
        assert_eq!(read_keys(&path, dynamic), keys);
        std::fs::write(&path, b"junk").unwrap();
        assert!(read_keys(&path, dynamic).is_empty());
        let _ = std::fs::remove_file(&path);
        assert!(read_keys(&path, dynamic).is_empty(), "missing");
    }

    #[test]
    fn size_budget_defers_a_big_picture_once() {
        let spent = std::time::Duration::ZERO;
        assert!(upload_fits(spent, 0, UPLOAD_BYTES, false));
        assert!(!upload_fits(spent, 1, UPLOAD_BYTES, true), "not after another upload");
        assert!(!upload_fits(spent, 0, UPLOAD_BYTES + 1, false), "put off the first time");
        assert!(upload_fits(spent, 0, UPLOAD_BYTES + 1, true), "alone on the next");
        assert!(!upload_fits(REPLACING_TIME, 0, 1, true));
    }

    #[test]
    fn replacement_upload_respects_remaining_bytes() {
        let spent = std::time::Duration::ZERO;
        assert!(replacement_fits(spent, REPLACING_BYTES - 16, 16));
        assert!(!replacement_fits(spent, REPLACING_BYTES - 16, 17));
        assert!(!replacement_fits(spent, REPLACING_BYTES, 1));
        assert!(!replacement_fits(REPLACING_TIME, 0, 1));
    }

    #[test]
    fn oversized_replacement_can_upload_only_to_an_empty_budget() {
        let spent = std::time::Duration::ZERO;
        let oversized = REPLACING_BYTES + 1;
        assert!(!replacement_fits(spent, 1, oversized));
        assert!(replacement_fits(spent, 0, oversized), "a fresh budget must allow progress");
        assert!(!replacement_fits(spent, oversized, 1));
        assert!(!replacement_fits(spent, oversized, oversized));
    }

    /// tables apart in any one entry, in its value or its step, by any
    /// one bit, never share a hash, and the same entries always do.
    #[test]
    fn tables_apart_in_an_entry_hash_apart() {
        let table: [[f32; 2]; 256] = std::array::from_fn(|i| [i as f32 / 4095.0, -(i as f32) / 2047.0]);
        let hash = table_hash(&table);
        assert_eq!(table_hash(&table.clone()), hash);
        let mut seen = std::collections::HashSet::from([hash]);
        for entry in 0..256 {
            for half in 0..2 {
                for bit in [0, 1, 11, 22, 23, 31] {
                    let mut other = table;
                    other[entry][half] = f32::from_bits(other[entry][half].to_bits() ^ 1 << bit);
                    assert!(seen.insert(table_hash(&other)), "entry {entry}, half {half}, bit {bit}");
                }
            }
        }
    }

    /// a block gathered with the words of the last one staged is read from
    /// where that went, any other is staged anew, and nothing is read from
    /// a batch handed over.
    #[test]
    fn a_block_is_staged_again_only_when_its_words_change() {
        let mut block = Block::default();
        let gather = |block: &mut Block, words: &[u32]| {
            block.words.clear();
            block.words.extend_from_slice(words);
        };
        gather(&mut block, &[1, 2, 3]);
        assert_eq!(block.staged(), None, "nothing staged yet");
        block.staged_at(64);
        gather(&mut block, &[1, 2, 3]);
        assert_eq!(block.staged(), Some(64));
        gather(&mut block, &[1, 2, 4]);
        assert_eq!(block.staged(), None, "a word changed");
        block.staged_at(128);
        gather(&mut block, &[1, 2, 4]);
        assert_eq!(block.staged(), Some(128));
        gather(&mut block, &[1, 2, 3]);
        assert_eq!(block.staged(), None, "only the last block is kept");
        gather(&mut block, &[1, 2, 4]);
        block.at = None;
        assert_eq!(block.staged(), None, "the batch was handed over");
    }

    /// what a surface keeps of guest memory, through a pixel standing in for
    /// its shadow or not, is what the plain bytes would be, after uploads of
    /// memory of one pixel or not, fills over all of it or rows of it, and
    /// write-backs that have the bytes written out.
    #[test]
    fn a_pixel_standing_in_for_the_shadow_keeps_what_the_bytes_would() {
        let mut seed = 3u32;
        let mut random = move |range: usize| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as usize % range
        };
        let kinds = [Kind::Color(ColorFormat::Rgba8), Kind::Color(ColorFormat::Rgb8), Kind::Color(ColorFormat::Rgb565), Kind::Depth(2), Kind::Depth(3), Kind::Depth(4)];
        for kind in kinds {
            let (width, height) = (16, 24);
            let nothing = Image { usage: vk::ImageUsageFlags::empty(), image: vk::Image::null(), memory: vk::DeviceMemory::null(), view: vk::ImageView::null(), aspect_views: None, pooled: None };
            let mut surface = Surface {
                pending_clear: [None; 2],
                image: nothing,
                addr: 0,
                width,
                height,
                kind,
                tiled: true,
                shadow: Vec::new(),
                pixel: None,
                watch: None,
                checked: false,
                dirty: None,
                guarded: None,
                write_guarded: None,
                cleared: None,
                stale: None,
                capture: None,
                native: None,
                screen: None,
                upright: None,
                generation: 0,
                twin: None,
                twinned: false,
                half: None,
                halved: false,
                twin_generation: 0,
                twin_upright: None,
                shot: None,
                twin_shot: None,
                retired: false,
                captures_unread: 0,
                uncaptured: false,
                asked: 0,
            };
            let (size, bpp, row) = (surface.size() as usize, kind.bytes() as usize, surface.row_bytes() as usize);
            // the bytes the shadow stands for, none before the first upload
            let mut bytes: Option<Vec<u8>> = None;
            let mut pixel: Vec<u8> = vec![0; bpp];
            for step in 0..300 {
                // a pixel of its own, or the last one again
                if random(2) == 0 {
                    pixel = (0..bpp).map(|_| random(256) as u8).collect();
                }
                match random(5) {
                    0 | 1 => {
                        // an upload of memory, of one pixel or not
                        let mut uploaded = pixel.repeat(size / bpp);
                        if random(2) == 0 {
                            uploaded[random(size)] ^= 1 + random(255) as u8;
                        }
                        surface.keep(&uploaded);
                        bytes = Some(uploaded);
                    }
                    2 => {
                        // a fill over all of it
                        surface.keep_pixel(&pixel);
                        bytes = Some(pixel.repeat(size / bpp));
                    }
                    3 => {
                        // a fill over rows of tiles
                        let from = random(height as usize / 8) * 8;
                        let to = from + 8 * (1 + random((height as usize - from) / 8));
                        surface.keep_rows(from * row..to * row, &pixel);
                        if let Some(bytes) = &mut bytes {
                            bytes[from * row..to * row].copy_from_slice(&pixel.repeat((to - from) * row / bpp));
                        }
                    }
                    _ => {
                        // a write-back, which reads the bytes and changes rows
                        assert_eq!(*surface.shadow(), bytes.clone().unwrap_or_default(), "{kind:?} at step {step}");
                        if let Some(bytes) = &mut bytes {
                            let at = random(height as usize) * row;
                            let drawn: Vec<u8> = (0..row).map(|_| random(256) as u8).collect();
                            surface.shadow()[at..at + row].copy_from_slice(&drawn);
                            bytes[at..at + row].copy_from_slice(&drawn);
                        }
                    }
                }
                match &bytes {
                    Some(bytes) => {
                        assert!(surface.shadows(0..size, bytes), "{kind:?} at step {step}");
                        let mut changed = bytes.clone();
                        changed[random(size)] ^= 0x10;
                        assert!(!surface.shadows(0..size, &changed), "{kind:?} at step {step}");
                        // rows of it, as a screen shows them
                        let (first, rows) = (random(height as usize), random(4) + 1);
                        let rows = first * row..((first + rows) * row).min(size);
                        assert!(surface.shadows(rows.clone(), &bytes[rows.clone()]), "{kind:?} at step {step}");
                        let past = [&bytes[rows.start..], &bytes[..row]].concat();
                        assert!(!surface.shadows(rows.start..size + row, &past), "{kind:?} past the end");
                    }
                    None => assert!(!surface.shadows(0..size, &vec![0; size]), "{kind:?} before an upload"),
                }
            }
        }
    }

    /// the generic pipelines made at the start are every one a draw can ask
    /// for while the blend state is dynamic.
    #[test]
    fn the_generic_pipelines_made_at_the_start_are_all_a_draw_needs() {
        let made: QuickSet<PipelineKey> = generic_keys(true).into_iter().collect();
        let mut seed = 5u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed
        };
        for _ in 0..1000 {
            let mut fragment: [u32; FRAGMENT_CONSTANTS] = std::array::from_fn(|_| random());
            // whether the draw is lit
            fragment[26] &= 1;
            for vertex in [VertexStage::Placed, VertexStage::Interpreted] {
                let key = PipelineKey { blend: None, logic_op: None, mask: 0xF, depth: random() & 1 != 0, vertex, fragment };
                // as pipeline_for asks for it
                assert!(made.contains(&PipelineKey { fragment: generic(&key.fragment), ..key }));
            }
        }
    }

    /// a depth buffer scaled up and then down the way blits would comes back
    /// the same, and going down takes the middle of each square, the pixel
    /// a nearest blit takes.
    #[test]
    fn depth_scaled_up_and_down_comes_back_the_same() {
        let (width, height) = (5u32, 3u32);
        let words: Vec<u32> = (0..width * height).map(|i| 0x0100_0000 * (i % 3) + i * 0x1111).collect();
        let stencil: Vec<u8> = (0..width * height).map(|i| (i * 7) as u8).collect();
        for n in 1..=8 {
            let (up_words, up_stencil) = (scale_up(&words, width, height, width * n, n), scale_up(&stencil, width, height, width * n, n));
            assert_eq!(up_words.len(), (width * height * n * n) as usize);
            // each texel fills its square of n by n
            let scaled = (width * n) as usize;
            for (i, &word) in up_words.iter().enumerate() {
                let (x, y) = ((i % scaled) / n as usize, (i / scaled) / n as usize);
                assert_eq!(word, words[y * width as usize + x], "n {n}, texel {i}");
            }
            let mut data: Vec<u8> = up_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            data.extend_from_slice(&up_stencil);
            let mut expected: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            expected.extend_from_slice(&stencil);
            assert_eq!(scale_down_depth(&data, width, height, width * n, n), expected, "n {n}");
        }
        // down, the middle of each square: x * n + n / 2, 4 * 3 + 2 at 4x
        let n = 4;
        let mut data = vec![0u8; (width * height * n * n * 5) as usize];
        let scaled = width * n;
        let at = (2 * n + n / 2) * scaled + 3 * n + n / 2;
        data[(at * 4) as usize..(at * 4 + 4) as usize].copy_from_slice(&0xABCDEFu32.to_le_bytes());
        data[(width * height * n * n * 4 + at) as usize] = 0x5A;
        let down = scale_down_depth(&data, width, height, width * n, n);
        let to = (2 * width + 3) as usize;
        assert_eq!(&down[to * 4..to * 4 + 4], &0xABCDEFu32.to_le_bytes());
        assert_eq!(down[(width * height) as usize * 4 + to], 0x5A);
    }

    /// a squeezed depth buffer, half as many columns as the scale gives, scales up into the
    /// left half and back down to the same, at the even scales and the odd ones.
    #[test]
    fn a_squeezed_depth_buffer_scales_up_and_down_the_same() {
        let (width, height) = (8u32, 3u32);
        let words: Vec<u32> = (0..width * height).map(|i| 0x0100_0000 * (i % 3) + i * 0x1111).collect();
        let stencil: Vec<u8> = (0..width * height).map(|i| (i * 7) as u8).collect();
        for n in 2..=8 {
            let columns = width * n / 2;
            let (up_words, up_stencil) = (scale_up(&words, width, height, columns, n), scale_up(&stencil, width, height, columns, n));
            assert_eq!(up_words.len(), (columns * height * n) as usize);
            for (i, &word) in up_words.iter().enumerate() {
                let (x, y) = (i % columns as usize, (i / columns as usize) / n as usize);
                assert_eq!(word, words[y * width as usize + x * width as usize / columns as usize], "n {n}, texel {i}");
            }
            let mut data: Vec<u8> = up_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            data.extend_from_slice(&up_stencil);
            let mut expected: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            expected.extend_from_slice(&stencil);
            assert_eq!(scale_down_depth(&data, width, height, columns, n), expected, "n {n}");
        }
    }

    /// every 24-bit depth held as a float comes back the same, and the
    /// floats go up as the depths do, so depth tests against them pass and
    /// fail as against the 24 bits.
    #[test]
    fn a_depth_held_as_a_float_comes_back_the_same() {
        let mut last = -1.0;
        for d24 in 0..=0xFF_FFFF {
            let float = float_depth(d24);
            assert!(float > last, "{d24:06X}");
            assert_eq!(d24_from_float(float), d24, "{d24:06X}");
            last = float;
        }
        assert_eq!(float_depth(0xFF_FFFF), 1.0);
    }

    /// depth.comp's way of making a float into 24 bits, in floats as the
    /// GPU works them, gives what d24_from_float does, for every float from
    /// a half to one, where the two ways part the most, a spread of those
    /// below, and those past either end.
    #[test]
    fn the_depth_shader_rounds_floats_as_the_cpu_does() {
        // as depth.comp has it
        let shader = |depth: f32| -> u32 {
            // !(depth > 0.0)
            if depth.is_nan() || depth <= 0.0 {
                return 0;
            }
            if depth >= 1.0 {
                return 0xFF_FFFF;
            }
            let scaled = depth * 16_777_216.0;
            let whole = scaled.floor();
            if depth >= 0.5 {
                return whole as u32 - (depth > 0.5) as u32;
            }
            whole as u32 + (scaled - whole > 0.5) as u32
        };
        let (half, one) = (0.5f32.to_bits(), 1.0f32.to_bits());
        let past = [-1.0, -0.0, f32::MIN_POSITIVE / 2.0, 1.0 + f32::EPSILON, 2.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        for bits in (0..half).step_by(13).chain(half..=one).chain(past.map(f32::to_bits)) {
            let depth = f32::from_bits(bits);
            assert_eq!(shader(depth), d24_from_float(depth), "{depth:e}");
        }
    }

    /// every 24-bit depth, with a stencil, read straight from a depth image
    /// of the format this GPU draws into, by depth.comp as copy_depth runs it,
    /// gives the stencil and the depth's three bytes, top row first: the GPU
    /// reads a 24-bit depth as the float d24 turns back into the same bits.
    #[test]
    fn a_sampled_depth_reads_back_every_24_bit_value() {
        let mut hardware = Hardware::new().expect("Vulkan device for the depth read");
        hardware.begin().unwrap();
        let side = 4096u32;
        let texels = u64::from(side * side);
        let floats = hardware.depth_format == FLOAT_DEPTH_FORMAT;
        let (format, usage, aspect) = surface_image(Kind::Depth(4), hardware.depth_format);
        let depth = hardware.image(side, side, format, usage, aspect).unwrap();
        let color = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC;
        let target = hardware.image(side, side, COLOR_FORMAT, color, vk::ImageAspectFlags::COLOR).unwrap();
        let upload = hardware.buffer(texels * 5, vk::BufferUsageFlags::TRANSFER_SRC, false).unwrap();
        let readback = hardware.buffer(texels * 4, vk::BufferUsageFlags::TRANSFER_DST, true).unwrap();
        let stencil_of = |n: u32| (n.wrapping_mul(7) >> 3) as u8;
        // SAFETY: the buffer is mapped and coherent for its whole size, which nothing else uses
        let data = unsafe { std::slice::from_raw_parts_mut(upload.mapped, (texels * 5) as usize) };
        let (words, stencils) = data.split_at_mut((texels * 4) as usize);
        for n in 0..side * side {
            let word = if floats { float_depth(n).to_bits() } else { n };
            words[n as usize * 4..n as usize * 4 + 4].copy_from_slice(&word.to_le_bytes());
            stencils[n as usize] = stencil_of(n);
        }
        let region = |offset, aspect| {
            vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
                .image_extent(vk::Extent3D { width: side, height: side, depth: 1 })
        };
        // SAFETY: recording outside rendering, the regions within the buffer and the image
        unsafe {
            let regions = [region(0, vk::ImageAspectFlags::DEPTH), region(texels * 4, vk::ImageAspectFlags::STENCIL)];
            hardware.device.cmd_copy_buffer_to_image(hardware.commands, upload.buffer, depth.image, vk::ImageLayout::GENERAL, &regions);
        }
        hardware.barrier();
        let aspects = depth.aspect_views.expect("a sampled depth image's views");
        hardware.dispatch_depth(aspects, target.view, (side, side), [side as i32, side as i32, side as i32, 0, 1]).unwrap();
        hardware.barrier();
        // SAFETY: as above, into the readback buffer of the target's size
        unsafe {
            let colors = [region(0, vk::ImageAspectFlags::COLOR)];
            hardware.device.cmd_copy_image_to_buffer(hardware.commands, target.image, vk::ImageLayout::GENERAL, readback.buffer, &colors);
        }
        hardware.submit().unwrap();
        hardware.wait().unwrap();
        // SAFETY: the GPU is done and the buffer is mapped for its whole size
        let read = unsafe {
            if readback.incoherent {
                let range = [vk::MappedMemoryRange::default().memory(readback.memory).size(vk::WHOLE_SIZE)];
                hardware.device.invalidate_mapped_memory_ranges(&range).unwrap();
            }
            std::slice::from_raw_parts(readback.mapped, (texels * 4) as usize)
        };
        let mut wrong = 0u64;
        for y in 0..side {
            for x in 0..side {
                // the texture's row y is the image's row side - 1 - y
                let n = (side - 1 - y) * side + x;
                let at = ((y * side + x) * 4) as usize;
                let expected = [stencil_of(n), (n >> 16) as u8, (n >> 8) as u8, n as u8];
                if read[at..at + 4] != expected {
                    if wrong < 8 {
                        eprintln!("depth {n:06X} read as {:02X?}, not {expected:02X?}", &read[at..at + 4]);
                    }
                    wrong += 1;
                }
            }
        }
        assert_eq!(wrong, 0, "of {texels} depths, floats {floats}");
        hardware.destroy_buffer(&upload);
        hardware.destroy_buffer(&readback);
        hardware.destroy_image(&depth);
        hardware.destroy_image(&target);
    }
}
