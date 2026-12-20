//! HOME Menu geometry baked at setup, with no CGFX knowledge required at draw time.
//!
//! BNR1 is little endian, at most 8 MiB. Header: `BNR1`, texture count u32,
//! mesh count u32, camera-present u32 (0/1). If present, 12 f32 follow: position
//! xyz, target xyz, up xyz, vertical FOV radians, near, far. Textures follow:
//! width u32, height u32, then width*height*4 straight RGBA8 bytes, top row first.
//! Meshes follow in stable (model render layer, mesh priority, source order):
//! texture index i32 (-1 = white), blend u8 (0 opaque, 1 SRC_ALPHA/ONE_MINUS_SRC_ALPHA,
//! 2 SRC_ALPHA/ONE), depth-write u8 (0/1), depth-always u8 (0/1: drawn whatever is
//! in front of it), a zero padding byte, vertex count
//! u32, index count u32; vertices are five f32 (x y z u v) then four RGBA8 bytes;
//! triangle-list indices are u16, followed by zero padding to a 4-byte boundary.
//! UVs address the top-first texture rows (v=0 is the first row). Use linear
//! filtering, clamp-to-edge, no culling, and LEQUAL depth testing (the materials
//! ask for LESS; LEQUAL lets a later coplanar layer win a tie, which Awakening's
//! logo face over its backing needs. TODO(unknown): how the 3DS orders them).
//! All coordinates
//! are right-handed model/world coordinates. No camera means a front (+Z) fit.
//!
//! Multi-texture surfaces are baked through zakuro-gpu's existing TEV evaluator
//! into a 512-square texture, projected onto their front (nearest layer wins
//! where a surface has depth); surfaces seen edge-on are dropped.
//! Models of the CGFX for the game's region (cart_art::cbmd_graphics) are drawn after the
//! common ones, at rest, and its textures stand in for the common ones of the same name
//! (Ultra Moon's common logo is a blank, replaced in each language). Billboard modes face +Z at their
//! world position. Unsupported material targets retain rest values, fog is
//! ignored, and lighting uses a fixed white front-upper-left light (0.6 ambient).
//! Cube textures use their +Z face; camera cube and sphere environment maps take
//! their coordinates from the surface normal; unresolved named textures use white.
//! Projection and shadow mapping, morphs, unsupported
//! depth/blend state, malformed data and oversized output still fail atomically.
//!
//! Additional field layouts were checked against the SPICA CtrGfx readers:
//! <https://github.com/gdkchan/SPICA/tree/master/SPICA/Formats/CtrGfx>.

// These modules are private in exalt-mods. Reuse the same source with validation
// before its trusted-input readers; do not fork the dictionary or mesh decoder.
#[allow(dead_code)]
#[path = "../../exalt-mods/src/feet/formats.rs"]
mod formats;
#[allow(dead_code)]
#[path = "../../exalt-mods/src/feet/model.rs"]
mod model;

use std::collections::HashMap;
use formats::Blob;
use zakuro_gpu::tev::TexEnv;

type Result<T> = std::result::Result<T, String>;
const LIMIT: usize = 8 * 1024 * 1024;
type Matrix = [[f32; 4]; 3];
const IDENTITY: Matrix = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]];
fn require(ok: bool, why: &str) -> Result<()> { if ok { Ok(()) } else { Err(why.into()) } }

struct Reader<'a>(Blob<'a>);
impl<'a> Reader<'a> {
    fn bytes(&self, at: usize, len: usize) -> Result<&'a [u8]> {
        self.0.0.get(at..at.checked_add(len).ok_or("offset overflow")?).ok_or_else(|| format!("outside CGFX at {at:#x} + {len}"))
    }
    fn u(&self, at: usize) -> Result<u32> { self.bytes(at, 4)?; Ok(self.0.u32(at)) }
    fn f(&self, at: usize) -> Result<f32> { let f = f32::from_bits(self.u(at)?); require(f.is_finite(), "nonfinite float")?; Ok(f) }
    fn ptr(&self, at: usize) -> Result<usize> {
        let offset = self.u(at)? as i32;
        require(offset != 0, "null pointer")?;
        let to = (at as i64).checked_add(offset as i64).ok_or("pointer overflow")?;
        require(to >= 0, "negative pointer")?;
        self.bytes(to as usize, 1)?;
        Ok(to as usize)
    }
    fn string(&self, at: usize) -> Result<String> {
        let rest = self.bytes(at, 1).and_then(|_| self.bytes(at, (self.0.0.len()-at).min(1024)))?;
        let end = rest.iter().position(|&c| c == 0).ok_or("unterminated name")?;
        require(rest[..end].is_ascii(), "non-ASCII CGFX name")?;
        Ok(self.0.cstr(at))
    }
    // Validation only: Blob::dict remains the dictionary reader.
    fn dict(&self, count_at: usize) -> Result<Vec<(String, usize)>> {
        let count = self.u(count_at)? as usize;
        require(count <= 1024, "too many dictionary entries")?;
        if count == 0 { require(self.u(count_at+4)? == 0, "empty dictionary has pointer")?; return Ok(vec![]); }
        let d = self.ptr(count_at+4)?;
        require(self.bytes(d, 4)? == b"DICT" && self.u(d+8)? as usize == count, "bad dictionary")?;
        self.bytes(d, 28 + count*16)?;
        for i in 0..count {
            let node = d+28+i*16;
            self.string(self.ptr(node+8)?)?;
            self.ptr(node+12)?;
        }
        self.0.dict(Some(d))
    }
    fn list(&self, count_at: usize, cap: usize) -> Result<Vec<usize>> {
        let n = self.u(count_at)? as usize;
        require(n <= cap, "too many list entries")?;
        if n == 0 { return Ok(vec![]); }
        let list = self.ptr(count_at+4)?;
        self.bytes(list, n*4)?;
        (0..n).map(|i| self.ptr(list+i*4)).collect()
    }
    fn floats<const N: usize>(&self, at: usize) -> Result<[f32; N]> {
        let mut v = [0.; N];
        for (i, x) in v.iter_mut().enumerate() { *x = self.f(at+i*4)?; }
        Ok(v)
    }
    fn matrix(&self, at: usize) -> Result<Matrix> { Ok([self.floats(at)?, self.floats(at+16)?, self.floats(at+32)?]) }
}
fn mul(a: Matrix, b: Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k]*b[k][j]).sum::<f32>() + if j == 3 { a[i][3] } else { 0. }))
}
fn point(m: Matrix, p: [f32; 3]) -> [f32; 3] { m.map(|r| r[0]*p[0]+r[1]*p[1]+r[2]*p[2]+r[3]) }
fn srt(s: [f32; 3], r: [f32; 3], t: [f32; 3]) -> Matrix {
    let [x,y,z] = r.map(f32::sin_cos);
    let rx = [[1.,0.,0.,0.],[0.,x.1,-x.0,0.],[0.,x.0,x.1,0.]];
    let ry = [[y.1,0.,y.0,0.],[0.,1.,0.,0.],[-y.0,0.,y.1,0.]];
    let rz = [[z.1,-z.0,0.,0.],[z.0,z.1,0.,0.],[0.,0.,1.,0.]];
    mul([[1.,0.,0.,t[0]],[0.,1.,0.,t[1]],[0.,0.,1.,t[2]]], mul(mul(rz,ry),mul(rx,[[s[0],0.,0.,0.],[0.,s[1],0.,0.],[0.,0.,s[2],0.]])))
}
#[derive(Clone)]
struct Bone { name: String, parent: i32, scale: [f32;3], rotation: [f32;3], translation: [f32;3], inverse: Matrix, billboard: u32, compensate: bool }
fn world_pose(bones: &[Bone], root: Matrix) -> Result<Vec<Matrix>> {
    let mut pose = vec![None; bones.len()];
    for _ in 0..bones.len() {
        for (i,b) in bones.iter().enumerate() {
            if pose[i].is_some() { continue; }
            let parent = if b.parent == -1 { Some(root) } else { *pose.get(b.parent as usize).ok_or("bone parent out of range")? };
            if let Some(p) = parent {
                // Segment scale compensation takes the parent's own scale out again: nothing to do for a
                // parent of scale one, as in every banner seen. Others need a different hierarchy evaluation.
                require(!b.compensate || b.parent == -1 || bones[b.parent as usize].scale == [1.;3], "segment scale compensation")?;
                let mut world = mul(p,srt(b.scale,b.rotation,b.translation));
                if b.billboard != 0 {
                    // Keep the world-space anchor and accumulated scale, but face
                    // the viewer, including when an ancestor/model was rotated. The
                    // screen modes (3, 4) keep the bone's own roll: A Link Between
                    // Worlds' logo lies on its side in its geometry.
                    let scale = std::array::from_fn(|j| (0..3).map(|k| world[k][j]*world[k][j]).sum::<f32>().sqrt());
                    let roll = if matches!(b.billboard,3|4) {b.rotation[2]} else {0.};
                    world = srt(scale,[0.,0.,roll],std::array::from_fn(|k| world[k][3]));
                }
                pose[i] = Some(world);
            }
        }
    }
    pose.into_iter().map(|m| m.ok_or_else(|| "cyclic bone hierarchy".into())).collect()
}

// Frame zero needs only a curve's first key: the one at zero, or the one a curve that
// starts later holds until then when it does not repeat backwards (pre-repeat 0; SPICA's
// GetFrameValue holds it too). Key frames count from their segment's start. Curves
// starting earlier require interpolation; reject those rather than guess.
fn frame_zero(r: &Reader, at: usize) -> Result<f32> {
    let start = r.f(at)?;
    require(start >= 0. && r.f(at+4)? >= start, "curve starts before frame zero")?;
    require(start == 0. || r.bytes(at+8,1)?[0] == 0, "curve repeats before its start")?;
    if r.u(at+12)? & 2 != 0 { return r.f(at+16); }
    require(r.u(at+16)? >= 1, "curve without segments")?;
    let s = r.ptr(at+20)?;
    require(r.f(s)? == start, "first segment does not start with its curve")?;
    let flags = r.u(s+8)?;
    if flags & 1 != 0 { return r.f(s+12); }
    let n = r.u(s+12)? as usize;
    require(n > 0 && n <= 65536, "bad animation key count")?;
    let q = (flags >> 5) & 7;
    let widths = [16,8,6,12,6,4,8,4];
    let quantized = !matches!(q,0|3|6);
    let k = s + if quantized {32} else {20};
    r.bytes(k,n*widths[q as usize])?;
    let (frame,value) = match q {
        0|3|6 => (r.f(k)?, r.f(k+4)?),
        1 => { let w=r.u(k)?; ((w&0xfff) as f32,(w>>12) as f32) },
        2 => { let v=r.bytes(k,3)?; (v[0] as f32,u16::from_le_bytes([v[1],v[2]]) as f32) },
        4 => { let w=r.u(k)?; ((w&0xffff) as f32/32.,(w>>16) as f32) },
        5 => { let w=r.u(k)?; ((w&0xff) as f32,((w>>8)&0xfff) as f32) },
        7 => { let w=r.u(k)?; ((w&0xfff) as f32,(w>>12) as f32) },
        _ => unreachable!(),
    };
    require(frame == 0., "first key is not at its segment's start")?;
    Ok(if quantized { value*r.f(s+20)?+r.f(s+24)? } else { value })
}
struct Track { name: String, flags: u32, kind: u32, data: usize }
fn tracks(r: &Reader, at: usize) -> Result<Vec<Track>> {
    require(r.bytes(at,4)? == b"CANM", "bad animation magic")?;
    let old = r.u(at+4)? < 0x07000000;
    r.dict(at+24)?.into_iter().map(|(name,e)| {
        let kind_at=e+if old {16} else {8};
        Ok(Track { name, flags:r.u(e)?,kind:r.u(kind_at)?,data:kind_at+4 })
    }).collect()
}
fn skeletal_pose(r: &Reader, animation: usize, rest: &[Bone]) -> Result<Vec<Bone>> {
    let mut bones=rest.to_vec();
    for t in tracks(r,animation)? {
        let bone=bones.iter_mut().find(|b| b.name==t.name).ok_or("animation bone missing")?;
        require(t.kind==5,"unsupported skeletal track")?;
        for i in 0..9 {
            let slot=if i>=6 {i+1} else {i};
            if t.flags & (0x10000<<slot) != 0 {continue;}
            let at=t.data+slot*4;
            let v=if t.flags&(0x40<<slot)!=0 {r.f(at)?} else {frame_zero(r,r.ptr(at)?)?};
            match i {0..=2=>bone.scale[i]=v,3..=5=>bone.rotation[i-3]=v,_=>bone.translation[i-6]=v}
        }
    }
    world_pose(&bones, IDENTITY)?;
    Ok(bones)
}
fn animated_components(r: &Reader, t: &Track, values: &mut [f32]) -> Result<()> {
    for (i,v) in values.iter_mut().enumerate() {
        if t.flags & (1 << (i+if t.kind==3 {2} else {1})) != 0 {continue;}
        *v=if t.flags&(1<<i)!=0 {r.f(t.data+i*4)?} else {frame_zero(r,r.ptr(t.data+i*4)?)?};
    }
    Ok(())
}

#[derive(Clone)]
struct Texture { width: u32, height: u32, rgba: Vec<u8> }
#[derive(Clone, Copy, Debug)]
struct Vertex { position: [f32;3], uv: [f32;2], color: [u8;4] }
struct Mesh { texture: i32, blend: u8, depth_write: bool, depth_always: bool, vertices: Vec<Vertex>, indices: Vec<u16>, order: (u32,u8) }
#[derive(Debug)]
struct Camera { position: [f32;3], target: [f32;3], up: [f32;3], fov: f32, near: f32, far: f32 }
struct Scene { textures: Vec<Texture>, meshes: Vec<Mesh>, camera: Option<Camera>, models: usize, bones: usize, animated: usize }
impl Scene {
    fn bounds(&self) -> ([f32;3],[f32;3]) {
        let mut lo=[f32::INFINITY;3]; let mut hi=[f32::NEG_INFINITY;3];
        for v in self.meshes.iter().flat_map(|m| &m.vertices) { for k in 0..3 {lo[k]=lo[k].min(v.position[k]); hi[k]=hi[k].max(v.position[k]);} }
        (lo,hi)
    }
    fn encode(&self) -> Result<Vec<u8>> {
        require(!self.meshes.is_empty(), "no visible meshes")?;
        let mut size=16+if self.camera.is_some(){48}else{0};
        for t in &self.textures {size+=8+t.rgba.len();}
        for m in &self.meshes {size+=16+m.vertices.len()*24+((m.indices.len()*2+3)&!3);}
        require(size<=LIMIT,"baked model exceeds 8 MiB")?;
        let mut out=Vec::with_capacity(size);
        out.extend_from_slice(b"BNR1");
        for n in [self.textures.len() as u32,self.meshes.len() as u32,self.camera.is_some() as u32] {out.extend(n.to_le_bytes());}
        if let Some(c)=&self.camera {for f in c.position.into_iter().chain(c.target).chain(c.up).chain([c.fov,c.near,c.far]) {out.extend(f.to_le_bytes());}}
        for t in &self.textures {out.extend(t.width.to_le_bytes());out.extend(t.height.to_le_bytes());out.extend(&t.rgba);}
        for m in &self.meshes {
            require(m.vertices.len()<=65536 && m.indices.iter().all(|&i| (i as usize)<m.vertices.len()),"invalid baked indices")?;
            out.extend(m.texture.to_le_bytes()); out.extend([m.blend,m.depth_write as u8,m.depth_always as u8,0]);
            out.extend((m.vertices.len() as u32).to_le_bytes());out.extend((m.indices.len() as u32).to_le_bytes());
            for v in &m.vertices {for f in v.position.into_iter().chain(v.uv) {require(f.is_finite(),"nonfinite baked vertex")?;out.extend(f.to_le_bytes());}out.extend(v.color);}
            for i in &m.indices {out.extend(i.to_le_bytes());}
            while out.len()%4!=0 {out.push(0);}
        }
        Ok(out)
    }
}

#[derive(Clone, Copy)]
/// `reflect`: a camera cube or sphere environment map, baked as the front view sees it (texture coordinates from the
/// surface's normal); otherwise the texture coordinates come from the vertex's UV `source`.
struct Coordinator { source: u32, mode: u32, scale: [f32;2], rotation: f32, translation: [f32;2], reflect: bool }
impl Coordinator {
    fn uv(&self, uv: [f32;2]) -> [f32;2] {
        let [sx,sy]=self.scale;let [tx,ty]=self.translation;let (s,c)=self.rotation.sin_cos();
        let offset=match self.mode {
            0=>[sx*(0.5*s-0.5*c+0.5-tx),sy*(-0.5*s-0.5*c+0.5-ty)],
            1=>[sx*(-c*tx-s*ty),sy*(s*tx-c*ty)],
            _=>[sx*c*(-tx-0.5)-sx*s*(ty-0.5)+0.5,sy*s*(-tx-0.5)+sy*c*(ty-0.5)+0.5],
        };
        [sx*c*uv[0]-sx*s*uv[1]+offset[0],sy*s*uv[0]+sy*c*uv[1]+offset[1]]
    }
}
struct Material { textures: [Option<usize>;3], coords: [Coordinator;3], wraps: [[u32;2];3], tev: TexEnv, direct: bool, lighting: bool, blend: u8, depth_write: bool, depth_always: bool }
fn material(r: &Reader, at: usize, names: &[String], animation: &[Track]) -> Result<Material> {
    require(r.bytes(at+4,4)?==b"MTOB","bad material")?;
    r.bytes(at,0x2d4)?;
    let name=r.string(r.ptr(at+12)?)?;
    if r.u(at+0x284)?!=0 {
        let shader=r.ptr(at+0x284)?;
        require(r.u(shader)?==0x80000001 && r.bytes(shader+4,4)?==b"SHDR" && r.string(r.ptr(shader+24)?)?=="DefaultShader","custom vertex shader")?;
    }
    let depth=r.u(at+0x118)?;
    require(depth&1!=0,"unsupported depth test")?;
    let depth_always=match (r.u(at+0x11c)?>>4)&7 {1=>true,4=>false,_=>return Err("unsupported depth test".into())};
    require(r.u(at+0x158)?&1==0,"stencil test")?;
    let blend=match r.u(at+0x12c)? {0=>0,1|2=>match r.u(at+0x148)?&0xffffff {0x760000=>1,0x160000=>2,_=>return Err("unsupported blend factors".into())},_=>return Err("logical blend".into())};
    let mut coords=[Coordinator{source:0,mode:0,scale:[1.,1.],rotation:0.,translation:[0.,0.],reflect:false};3];
    let mut textures=[None;3];let mut wraps=[[0;2];3];
    require(r.u(at+0x280)?==0,"fourth texture mapper")?;
    for i in 0..3 {
        let c=at+0x16c+i*88;
        coords[i]=Coordinator{source:r.u(c)?,mode:r.u(c+12)?,scale:r.floats(c+16)?,rotation:r.f(c+24)?,translation:r.floats(c+28)?,reflect:false};
        if r.u(at+0x274+i*4)?==0 {continue;}
        // mapping method: 0 UV, 1 camera cube environment, 2 camera sphere environment, 3+ projection and shadow
        let method=r.u(c+4)?;
        require(method<=2 && coords[i].mode<=2,"projected or shadow texture mapping")?;
        coords[i].reflect=method!=0;
        let mapper=r.ptr(at+0x274+i*4)?;
        let tx=r.ptr(mapper+8)?;
        require(r.bytes(tx+4,4)?==b"TXOB","bad texture reference")?;
        let linked=r.string(r.ptr(tx+if r.u(tx)?==0x20000004 {24} else {12})?)?;
        textures[i]=Some(names.iter().position(|n|*n==linked).ok_or("missing material texture")?);
        let header=r.u(mapper+0x1c)?;
        // Mapper commands: border then a consecutive block beginning with dimensions.
        // The sampler config is the next parameter after those dimensions.
        require(header==(0x809f0000|[0x81,0x91,0x99][i]),"unsupported mapper commands")?;
        let config=r.u(mapper+0x24)?;
        wraps[i]=[(config>>12)&3,(config>>8)&3];
        require(!wraps[i].contains(&1),"border-color texture sampling")?;
    }
    for t in animation {
        let prefix=format!("Materials[\"{name}\"].TextureCoordinators[");
        if !t.name.starts_with(&prefix) {continue;}
        let tail=&t.name[prefix.len()..];let (index,field)=tail.split_once("].").ok_or("bad coordinator track")?;
        let c=coords.get_mut(index.parse::<usize>().map_err(|_|"bad coordinator index")?).ok_or("coordinator index")?;
        match field {"Translate" if t.kind==3=>animated_components(r,t,&mut c.translation)?,"Scale" if t.kind==3=>animated_components(r,t,&mut c.scale)?,"Rotate" if t.kind==0=>animated_components(r,t,std::slice::from_mut(&mut c.rotation))?,_=>return Err("unsupported material animation".into())}
    }
    let fs=r.ptr(at+0x288)?;r.bytes(fs,0xf4)?;
    let mut regs=[0u32;0x200];
    let mut direct=true;
    // A product with exactly one texture and at most one primary-color factor
    // can keep the original texture and interpolate its color on the vertices.
    let mut factors=[[0u32,1u32];2];
    for (i,base) in [0xc0,0xc8,0xd0,0xd8,0xf0,0xf8].into_iter().enumerate() {
        let s=fs+44+i*28;let constant=r.u(s)? as usize;
        require(constant<6,"bad combiner constant")?;
        let words=[r.u(s+4)?,r.u(s+12)?,r.u(s+16)?,r.u(at+0xd4+20+constant*4)?,r.u(s+24)?];
        for shift in [0,16] {
            let op=(words[2]>>shift)&0xffff;
            require(op<=9 && (words[4]>>shift)&0xffff<=2,"unsupported combiner operation")?;
            let inputs=match op {0=>1,4|8|9=>3,_=>2};
            for k in 0..inputs {
                let source=(words[0]>>(shift+k*4))&15;
                require(matches!(source,0..=5|13..=15),"unsupported combiner source")?;
                if (3..=5).contains(&source) {require(textures[(source-3) as usize].is_some(),"combiner texture missing")?;}
            }
        }
        regs[base..base+5].copy_from_slice(&words);
        direct &= words[1]==0 && words[4]==0;
        for (channel,shift) in [0,16].into_iter().enumerate() {
            let op=(words[2]>>shift)&0xffff;
            if op>1 {direct=false;continue;}
            let mut product=[0,0];
            for k in 0..=op {
                let factor=match (words[0]>>(shift+k*4))&15 {
                    0|1=>[0,1],3=>[1,0],14=>[0,0],15=>factors[channel],_=>{direct=false;[0,0]},
                };
                for j in 0..2 {product[j]+=factor[j];}
            }
            direct &= product.iter().all(|&p|p<=1);
            factors[channel]=product;
        }
    }
    require(r.u(fs+0xd4)?&1==0,"alpha test cannot be represented")?;
    regs[0xe0]=r.u(fs+0xe4)?;
    regs[0xfd]=r.u(fs+0xdc)?;
    let tev=TexEnv::read(&regs);
    direct &= factors.iter().all(|f|f[0]==1);
    let lighting=tev.reads_lighting() || r.u(at+0x18)?&0x0e!=0;
    Ok(Material {textures,coords,wraps,tev,direct,lighting,blend,depth_write:depth&2!=0,depth_always})
}

// The feet reader handles interleaved geometry. Prove all its accesses and
// allocations safe first, and reject layouts it would otherwise partly ignore.
type FixedAttributes = HashMap<u32,[f32;4]>;
fn geometry(r: &Reader, shape: usize) -> Result<(model::Vertices,Vec<model::SubMesh>,Vec<u32>,FixedAttributes)> {
    require(r.bytes(shape+4,4)?==b"SOBJ","bad shape")?;
    require(r.u(shape+0x40)?==0,"morph shape")?;
    let buffers=r.list(shape+0x38,16)?;
    require(!buffers.is_empty(),"no vertex buffers")?;
    let mut fixed=HashMap::new();
    for &a in &buffers[1..] {
        require(r.u(a)?==0x80000000 && r.u(a+12)?==0x1406,"unsupported constant vertex attribute")?;
        let usage=r.u(a+4)?;let n=r.u(a+16)? as usize;
        // The scale field (a+20) is zero in every banner seen and the value is used as it is (as SPICA does).
        require(n>0 && n<=4 && r.u(a+24)? as usize==n && usage!=0,"invalid constant attribute")?;
        let at=r.ptr(a+28)?;let mut values=if usage==3 {[1.;4]} else {[0.;4]};
        for (i,v) in values.iter_mut().enumerate().take(n) {*v=r.f(at+i*4)?;}
        require(fixed.insert(usage,values).is_none(),"duplicate constant attribute")?;
    }
    let b=buffers[0];require(r.u(b)?==0x40000002,"non-interleaved vertices")?;
    let size=r.u(b+20)? as usize;let data=r.ptr(b+24)?;let stride=r.u(b+36)? as usize;
    require(stride>0 && stride<=256 && size%stride==0 && size/stride<=65536,"invalid vertex buffer size")?;
    r.bytes(data,size)?;
    let attrs=r.list(b+40,16)?;let mut usages=vec![];
    for a in attrs {
        r.bytes(a,52)?;
        let usage=r.u(a+4)?;let n=r.u(a+40)? as usize;let w=model::width(r.u(a+36)?)?;
        require(r.u(a)?==0x40000001 && n>0 && n<=4 && r.u(a+48)? as usize+n*w<=stride,"invalid vertex attribute")?;
        require(!usages.contains(&usage) && !fixed.contains_key(&usage),"duplicate attribute")?;usages.push(usage);
        require(match usage {0|1=>n==3,3=>n==4,4..=6=>n==2,_=>true},"attribute component count")?;
        r.f(a+44)?;
    }
    let sets=r.list(shape+44,256)?;let mut modes=vec![];let mut total=0usize;
    for s in sets {
        let n=r.u(s)? as usize;require(n<=256,"bone palette too large")?;
        if n>0 {r.bytes(r.ptr(s+4)?,n*4)?;}
        let mode=r.u(s+8)?;require(mode<=2,"unknown skinning mode")?;modes.push(mode);
        for face in r.list(s+12,256)? {
            for desc in r.list(face,256)? {
                let format=r.u(desc)?;let size=r.u(desc+8)? as usize;
                require(matches!(format,0x1401|0x1403),"unsupported index format")?;
                require(r.bytes(desc+4,2)?==[0,1],"hidden or non-triangle primitive")?;
                let unit=if format==0x1403 {2}else{1};
                require(size%(unit*3)==0,"incomplete triangles")?;total+=size/unit;
                require(total<=500_000,"too many triangle indices")?;
                r.bytes(r.ptr(desc+12)?,size)?;
            }
        }
    }
    let v=model::vertices(&r.0,shape)?;
    let subs=model::submeshes(&r.0,shape)?;
    require(subs.iter().flat_map(|s| &s.triangles).flatten().all(|&i|i<v.count),"index outside vertices")?;
    Ok((v,subs,modes,fixed))
}
fn attribute(r: &Reader, v: &model::Vertices, fixed: &FixedAttributes, usage: u32, index: usize, default: [f32;4]) -> Result<[f32;4]> {
    if let Some(value)=fixed.get(&usage) {return Ok(*value);}
    let Some(a)=v.attrs.get(&usage) else {return Ok(default)};
    let w=model::width(a.format)?;let mut out=default;
    for (c,x) in out.iter_mut().enumerate().take(a.count) {
        let at=v.data_at+index*v.stride+a.offset+c*w;
        *x=match a.format {0x1406=>r.f(at)?,0x1402=>r.0.u16(at) as i16 as f32,0x1401=>r.bytes(at,1)?[0] as f32,_=>r.bytes(at,1)?[0] as i8 as f32}*a.scale as f32;
    }
    require(out.iter().all(|f| f.is_finite()),"nonfinite attribute")?;Ok(out)
}
fn skin_matrix(indices: &[i64], weights: Option<&[f64]>, palette: &[u32], mode: u32, pose: &[Matrix], bones: &[Bone]) -> Result<Matrix> {
    if palette.is_empty() {require(mode==0,"skinned shape without palette")?;return Ok(IDENTITY);}
    let slots=if mode==0 {&[0i64][..]} else {indices};
    require(!slots.is_empty(),"skinning without bone indices")?;
    let mut out=[[0.;4];3];let mut sum=0.;
    for (i,&slot) in slots.iter().enumerate() {
        let weight=if mode==2 { *weights.and_then(|w|w.get(i)).ok_or("missing skin weights")? as f32 } else if i==0 {1.} else {0.};
        require(weight.is_finite() && (0.0..=1.001).contains(&weight),"invalid skin weight")?;
        if weight==0. {continue;}
        let bone=*palette.get(usize::try_from(slot).map_err(|_|"negative palette index")?).ok_or("bone palette index")? as usize;
        let world=*pose.get(bone).ok_or("bone id outside skeleton")?;
        let m=if mode==2 {mul(world,bones.get(bone).ok_or("inverse bind missing")?.inverse)} else {world};
        for k in 0..3 {for j in 0..4 {out[k][j]+=m[k][j]*weight;}}sum+=weight;
    }
    require((sum-1.).abs()<0.01,"skin weights do not sum to one")?;Ok(out)
}

#[cfg(test)]
fn skinned(p: [f32;3], indices: &[i64], weights: Option<&[f64]>, palette: &[u32], mode: u32, pose: &[Matrix], bones: &[Bone]) -> Result<[f32;3]> {
    Ok(point(skin_matrix(indices,weights,palette,mode,pose,bones)?,p))
}
// Inverse-transpose normal transform, including nonuniform model/bone scale.
fn fixed_light(m: Matrix, n: [f32;3]) -> Result<f32> {
    let cross=|a:[f32;3],b:[f32;3]| [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
    let cols: [[f32;3];3]=std::array::from_fn(|i|std::array::from_fn(|j|m[j][i]));
    let co=[cross(cols[1],cols[2]),cross(cols[2],cols[0]),cross(cols[0],cols[1])];
    let det=(0..3).map(|i|cols[0][i]*co[0][i]).sum::<f32>();
    let normal: [f32;3]=std::array::from_fn(|i|(0..3).map(|j|co[j][i]*n[j]).sum::<f32>()*det.signum());
    let length=normal.iter().map(|v|v*v).sum::<f32>().sqrt();
    require(length.is_finite(),"nonfinite lighting normal")?;
    if length<1e-8 {return Ok(0.6);}
    let diffuse=(-normal[0]+normal[1]+2.*normal[2])/(6f32.sqrt()*length);
    Ok(0.6+0.4*diffuse.clamp(0.,1.))
}

fn camera(r: &Reader, at: usize) -> Result<Camera> {
    require(r.bytes(at+4,4)?==b"CCAM" && r.u(at+0xb8)?==0,"unsupported camera")?;
    let position=r.floats(at+0x48)?;let v=r.ptr(at+0xbc)?;let p=r.ptr(at+0xc0)?;
    require(r.u(v+4)?==0,"camera inheritance flags")?;
    let (target,up)=match r.u(at+0xb4)? {
        0=>{require(r.f(v+20)?==0.,"camera twist")?;(r.floats(v+8)?,[0.,1.,0.])},
        1=>(r.floats(v+8)?,r.floats(v+20)?),
        2=>{let m=srt([1.;3],r.floats(v+8)?,position);(point(m,[0.,0.,-1.]),point(srt([1.;3],r.floats(v+8)?,[0.;3]),[0.,1.,0.]))},
        _=>return Err("unsupported camera view".into()),
    };
    let c=Camera{position,target,up,near:r.f(p+4)?,far:r.f(p+8)?,fov:r.f(p+16)?};
    require(c.near>0. && c.far>c.near && c.fov>0. && c.fov<std::f32::consts::PI,"invalid camera frustum")?;Ok(c)
}

fn visibility(r: &Reader, animation: Option<usize>) -> Result<HashMap<String,bool>> {
    let mut visible=HashMap::new();
    if let Some(a)=animation {for t in tracks(r,a)? {
        require(t.kind==2,"unsupported visibility track")?;
        let c=r.ptr(t.data)?;
        require(r.f(c)?==0. && r.f(c+4)?>0.,"visibility curve has no frame zero")?;
        let bits=r.ptr(c+12)?;
        visible.insert(t.name,r.bytes(bits,1)?[0]&1!=0);
    }}
    Ok(visible)
}
fn cgfx_header(bytes: &[u8]) -> Result<usize> {
    require(bytes.len()<=LIMIT && bytes.len()>=20,"CGFX size")?;
    let r=Reader(Blob(bytes));
    require(r.bytes(0,4)?==b"CGFX" && r.bytes(4,2)?==[0xff,0xfe],"CGFX magic or byte order")?;
    require(r.u(12)? as usize==bytes.len(),"CGFX file length mismatch")?;
    let data=r.0.u16(6) as usize;
    require(r.bytes(data,4)?==b"DATA","missing DATA")?;
    r.bytes(data,r.u(data+4)? as usize)?;
    r.bytes(data,128)?;
    Ok(data)
}

// The common file's textures, then the regional file's, whose names stand in for the common file's.
type TextureSources<'a, 'b> = [(&'a Reader<'b>, Vec<(String, usize)>)];
fn find_texture(sources: &TextureSources<'_, '_>, name: &str, visited: &[(usize,usize)]) -> Option<(usize,usize)> {
    sources.iter().enumerate().rev().flat_map(|(file,(_,entries))| entries.iter().map(move |(n,at)|(file,n,*at)))
        .find(|(file,n,at)| *n==name && !visited.contains(&(*file,*at))).map(|(file,_,at)|(file,at))
}
fn resolve_texture(sources: &TextureSources<'_, '_>, file: usize, at: usize, visited: &mut Vec<(usize,usize)>) -> Result<Texture> {
    require(visited.len()<64 && !visited.contains(&(file,at)),"cyclic texture reference")?;
    visited.push((file,at));
    let r=sources[file].0;
    require(r.bytes(at+4,4)?==b"TXOB","bad texture object")?;
    let name=r.string(r.ptr(at+12)?)?;
    let kind=r.u(at)?;
    if kind==0x20000004 {
        let linked=r.string(r.ptr(at+24)?)?;
        if let Some((file,at))=find_texture(sources,&linked,visited) {return resolve_texture(sources,file,at,visited);}
        // A same-file cycle is malformed, not an absent external texture.
        require(!sources.iter().enumerate().any(|(file,(_,entries))|entries.iter().any(|(n,at)|*n==linked && visited.contains(&(file,*at)))),"cyclic texture reference")?;
        log::warn!("Banner texture {name}: unresolved reference {linked}; using white");
        return Ok(Texture{width:1,height:1,rgba:vec![255;4]});
    }
    require(matches!(kind,0x20000011|0x20000009),"unsupported texture object")?;
    if kind==0x20000009 {
        // A cube has six image pointers, not an external filename. Validate all
        // faces even though the static +Z view only uses its front face.
        for face in 0..6 {require(crate::cart_art::texture(r.0.0,at,name.clone(),Some(face)).is_some(),"unreadable cube face")?;}
        log::warn!("Banner texture {name}: cube uses static +Z face");
    }
    let t=crate::cart_art::texture(r.0.0,at,name,if kind==0x20000009 {Some(4)} else {None}).ok_or("unreadable image texture")?;
    Ok(Texture{width:t.width,height:t.height,rgba:crate::cart_art::decode(&t).ok_or("texture decoding failed")?})
}

fn read_scene(bytes: &[u8], regional: &[Vec<u8>]) -> Result<Scene> {
    let data=cgfx_header(bytes)?;
    let r=Reader(Blob(bytes));
    let models=r.dict(data+8)?;require(!models.is_empty() && models.len()<=16,"model count")?;
    let mut sources=vec![(&r, r.dict(data+16)?)];
    let regions: Vec<_>=regional.iter().map(|b|Reader(Blob(b))).collect();
    let mut input_bytes=bytes.len();
    for r in &regions {
        input_bytes=input_bytes.checked_add(r.0.0.len()).ok_or("CGFX size overflow")?;
        require(input_bytes<=LIMIT,"CBMD graphics exceed 8 MiB")?;
        let data=cgfx_header(r.0.0)?;
        sources.push((r,r.dict(data+16)?));
    }
    require(sources.iter().all(|(_,e)|e.len()<=64),"too many textures")?;
    let mut textures=vec![];let mut names=vec![];let mut budget=16usize;
    // Mapper references may name a regional texture without a common dictionary entry.
    for (_,entries) in &sources {
        for (name,_) in entries {
            if !names.contains(name) {
                names.push(name.clone());
                let (file,at)=find_texture(&sources,name,&[]).ok_or("texture lookup failed")?;
                let t=resolve_texture(&sources,file,at,&mut vec![])?;
                budget+=8+t.rgba.len();require(budget<=LIMIT,"textures exceed 8 MiB")?;
                textures.push(t);
            }
        }
    }
    let cameras=r.dict(data+8+5*8)?;
    require(cameras.len()<=1,"ambiguous banner camera")?;
    let camera=cameras.first().map(|(_,a)|camera(&r,*a)).transpose()?;
    require(r.dict(data+8+12*8)?.is_empty(),"animated camera")?;
    let skeletal=r.dict(data+8+9*8)?;
    let material_anims=r.dict(data+8+10*8)?;
    let mut material_tracks=material_anims.first().map(|(_,a)|tracks(&r,*a)).transpose()?.unwrap_or_default();
    let mut skipped=vec![];
    material_tracks.retain(|t| {
        let supported=t.name.starts_with("Materials[\"") && t.name.contains("\"].TextureCoordinators[") &&
            ((t.kind==3 && (t.name.ends_with("].Translate") || t.name.ends_with("].Scale"))) || (t.kind==0 && t.name.ends_with("].Rotate")));
        if !supported {skipped.push(format!("{} (kind {})",t.name,t.kind));}
        supported
    });
    if !skipped.is_empty() {log::warn!("Banner material animation: skipped {}; keeping rest values",skipped.join(", "));}
    let visibility_anims=r.dict(data+8+11*8)?;
    let visible=visibility(&r,visibility_anims.first().map(|(_,a)|*a))?;
    // The banner's own models, then those of its regional CGFX, which hold
    // the parts drawn per language, such as the logo's text. The animations read above are the common file's and
    // address it, so they apply to its models only; regional models stay at rest.
    let none=HashMap::new();
    let mut placed: Vec<(&Reader,String,usize,bool)>=models.into_iter().map(|(name,m)|(&r,name,m,true)).collect();
    if let Some(region)=regions.first() {
        let regional_models=region.dict(cgfx_header(region.0.0)?+8)?;
        require(placed.len()+regional_models.len()<=16,"model count")?;
        placed.extend(regional_models.into_iter().map(|(name,m)|(region,name,m,false)));
    }
    let mut scene=Scene{textures,meshes:vec![],camera,models:placed.len(),bones:0,animated:0};
    for (r,model_name,m,common) in placed {
        let (visible,skeletal,material_tracks)=if common {(&visible,&skeletal[..],&material_tracks[..])} else {(&none,&[][..],&[][..])};
        require(r.bytes(m+4,4)?==b"CMDL","bad model")?;r.bytes(m,0xe0)?;
        require(r.u(m+0x20)?==0,"child models not supported")?;
        let model_visible=visible.get(&format!("Models[\"{model_name}\"].IsVisible")).copied().unwrap_or(r.u(m+0xd4)?&1!=0);
        if !model_visible || r.u(m+0x1c)?&1==0 {continue;}
        let transform=srt(r.floats(m+0x30)?,r.floats(m+0x3c)?,r.floats(m+0x48)?);
        let mut bones=vec![];
        if r.u(m)?&0x80!=0 {
            let sk=r.ptr(m+0xe0)?;
            require(r.bytes(sk+4,4)?==b"SOBJ","bad skeleton")?;
            let entries=r.dict(sk+0x18)?;require(entries.len()<=256,"too many bones")?;
            let mut sorted=vec![];
            for (name,b) in entries {
                r.bytes(b,0xe0)?;
                let billboard=r.u(b+0xd4)?;
                require(billboard<=6,"unknown billboard mode")?;
                sorted.push((r.u(b+8)?,Bone{name,parent:r.u(b+12)? as i32,scale:r.floats(b+0x20)?,rotation:r.floats(b+0x2c)?,translation:r.floats(b+0x38)?,inverse:r.matrix(b+0xa4)?,billboard,compensate:r.u(b+4)?&0x20!=0}));
            }
            sorted.sort_by_key(|(id,_)|*id);
            for (i,(id,b)) in sorted.into_iter().enumerate() {require(id as usize==i,"noncontiguous bone ids")?;bones.push(b);}
        }
        scene.bones+=bones.len();
        if let Some((_,a))=skeletal.first() {
            match skeletal_pose(&r,*a,&bones) {Ok(p)=>{bones=p;scene.animated+=1;},Err(e)=>log::warn!("Banner skeletal animation: {e}; using complete rest pose")}
        }
        let pose=world_pose(&bones, transform)?;
        let materials=r.dict(m+0xbc)?;
        let shapes=r.list(m+0xc4,256)?;
        let nodes=r.dict(m+0xcc)?;
        for me in r.list(m+0xb4,256)? {
            require(r.bytes(me+4,4)?==b"SOBJ","bad mesh")?;
            let flags=r.u(me+0x24)?;
            if flags&0xff==0 {continue;}
            let node=(flags>>16) as usize;
            if node!=0xffff {
                let (name,at)=nodes.get(node).ok_or("visibility node index")?;
                let shown=visible.get(&format!("MeshNodeVisibilities[\"{name}\"].IsVisible")).copied().unwrap_or(r.u(*at+4)?!=0);
                if !shown {continue;}
            }
            let mat_at=materials.get(r.u(me+0x1c)? as usize).ok_or("material index")?.1;
            let mat=material(&r,mat_at,&names,material_tracks)?;
            let shape=*shapes.get(r.u(me+0x18)? as usize).ok_or("shape index")?;
            let offset:[f32;3]=r.floats(shape+0x20)?;
            let (v,subs,modes,fixed)=geometry(&r,shape)?;
            // a shape all on one palette slot names it, and its weight, once: as constant attributes
            let constant_bones=[fixed.get(&7).map_or(0,|slots|slots[0] as i64)];
            let constant_weights=fixed.get(&8).map(|weights|[weights[0] as f64]);
            for (sub,mode) in subs.into_iter().zip(modes) {
                if sub.triangles.is_empty() {continue;}
                let mut mesh=Mesh{texture:-1,blend:mat.blend,depth_write:mat.depth_write,depth_always:mat.depth_always,vertices:vec![],indices:vec![],order:(r.u(m+0xdc)?,(flags>>8) as u8)};
                let mut remap=HashMap::new();let mut colors=vec![];let mut uvs=vec![];
                for source in sub.triangles.into_iter().flatten() {
                    let index=if let Some(&index)=remap.get(&source) {index} else {
                        let p=std::array::from_fn(|k| v.position[source][k] as f32+offset[k]);
                        let indices=v.bones.as_ref().map(|x|x[source].as_slice()).unwrap_or(&constant_bones);
                        let weights=v.weights.as_ref().map(|x|x[source].as_slice()).or(constant_weights.as_ref().map(|w|w.as_slice()));
                        let skin=if sub.palette.is_empty() {require(mode==0,"skinned shape without palette")?;transform} else {skin_matrix(indices,weights,&sub.palette,mode,&pose,&bones)?};
                        let p=point(skin,p);
                        require(p.iter().all(|f|f.is_finite() && f.abs()<1e6),"unbounded vertex position")?;
                        let mut color=attribute(&r,&v,&fixed,3,source,[1.;4])?;
                        require(color.iter().all(|c|(0.0..=1.0).contains(c)),"vertex color outside normalized range")?;
                        if mat.lighting {
                            let n=attribute(&r,&v,&fixed,1,source,[0.,0.,1.,0.])?;
                            let light=fixed_light(skin,[n[0],n[1],n[2]])?;
                            for c in &mut color[..3] {*c*=light;}
                        }
                        let mut uv=[[0.;2];3];
                        for unit in 0..3 {if mat.textures[unit].is_some() {
                            if mat.coords[unit].reflect {
                                let n=attribute(&r,&v,&fixed,1,source,[0.,0.,1.,0.])?;
                                let origin=point(skin,[0.;3]);
                                let turned=point(skin,[n[0],n[1],n[2]]);
                                let d=std::array::from_fn::<f32,3,_>(|k|turned[k]-origin[k]);
                                let length=(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]).sqrt();
                                let n=if length>0. {d.map(|x|x/length)} else {[0.,0.,1.]};
                                let t=mat.coords[unit].uv([n[0]*0.5+0.5,n[1]*0.5+0.5]);
                                require(t.iter().all(|f|f.is_finite() && f.abs()<1e6),"unbounded texture coordinate")?;
                                uv[unit]=[t[0],1.-t[1]];
                                continue;
                            }
                            require(mat.coords[unit].source<=2,"texture coordinate source")?;
                            let a=attribute(&r,&v,&fixed,4+mat.coords[unit].source,source,[0.;4])?;
                            require(v.attrs.contains_key(&(4+mat.coords[unit].source)) || fixed.contains_key(&(4+mat.coords[unit].source)),"missing UV attribute")?;
                            let t=mat.coords[unit].uv([a[0],a[1]]);
                            require(t.iter().all(|f|f.is_finite() && f.abs()<1e6),"unbounded texture coordinate")?;
                            uv[unit]=[t[0],1.-t[1]];
                        }}
                        let index=u16::try_from(mesh.vertices.len()).map_err(|_|"too many baked vertices")?;
                        mesh.vertices.push(Vertex{position:p,uv:uv[0],color:[255;4]});
                        colors.push(color);uvs.push(uv);remap.insert(source,index);index
                    };
                    mesh.indices.push(index);
                }
                budget+=16+mesh.vertices.len()*24+((mesh.indices.len()*2+3)&!3);
                require(budget<=LIMIT,"geometry exceeds 8 MiB")?;
                if mat.direct && mat.textures[0].is_some_and(|t| clamp_equivalent(&scene.textures[t],mat.wraps[0])) && uvs.iter().all(|uv|uv[0].iter().all(|x|(0.0..=1.0).contains(x))) {
                    mesh.texture=mat.textures[0].unwrap() as i32;
                    for (vertex,color) in mesh.vertices.iter_mut().zip(&colors) {
                        vertex.color=rgba(mat.tev.apply(*color,[[1.;4];4],None));
                    }
                } else if !has_front(&mesh) {
                    // edge-on to the viewer, who only sees the banner from the front: nothing of it would show
                    continue;
                } else {
                    budget+=8+512*512*4;require(budget<=LIMIT,"material bake exceeds 8 MiB")?;
                    let texture=bake_surface(&mut mesh,&colors,&uvs,&mat,&scene.textures)?;
                    mesh.texture=scene.textures.len() as i32;scene.textures.push(texture);
                }
                scene.meshes.push(mesh);
            }
        }
    }
    scene.meshes.sort_by_key(|m|m.order);
    require(!scene.meshes.is_empty(),"no visible geometry")?;
    Ok(scene)
}

/// A complete baked model, or no model; setup can independently keep its pictures.
pub fn bake(cgfx: &[u8], regional: &[Vec<u8>]) -> Option<Vec<u8>> {
    match read_scene(cgfx,regional).and_then(|s|s.encode()) {Ok(bytes)=>Some(bytes),Err(e)=>{log::warn!("Banner model fallback: {e}");None}}
}

fn rgba(color: [f32;4]) -> [u8;4] {color.map(|c|(c.clamp(0.,1.)*255.).round() as u8)}
fn clamp_equivalent(texture: &Texture, wraps: [u32;2]) -> bool {
    let w=texture.width as usize;let h=texture.height as usize;
    let same=|a:usize,b:usize| {
        let a=&texture.rgba[a*4..a*4+4];let b=&texture.rgba[b*4..b*4+4];
        a==b || (a[3]==0 && b[3]==0)
    };
    // Repeat and clamp differ at the border's bilinear footprint. Direct
    // texture replacement is safe only when the opposite borders agree.
    (wraps[0]!=2 || (0..h).all(|y|same(y*w,y*w+w-1))) &&
        (wraps[1]!=2 || (0..w).all(|x|same(x,(h-1)*w+x)))
}
fn sample(texture: &Texture, uv: [f32;2], wraps: [u32;2]) -> [f32;4] {
    let wrap=|x:i32,n:i32,mode:u32| -> Option<usize> {Some(match mode {0=>x.clamp(0,n-1),1=>{if x<0||x>=n{return None;}x},2=>x.rem_euclid(n),_=>{let p=x.rem_euclid(2*n);if p<n{p}else{2*n-1-p}}} as usize)};
    let x=uv[0]*texture.width as f32-0.5;let y=uv[1]*texture.height as f32-0.5;
    let (ix,iy)=(x.floor() as i32,y.floor() as i32);let (fx,fy)=(x-x.floor(),y-y.floor());
    let mut out=[0.;4];
    for (dx,dy,w) in [(0,0,(1.-fx)*(1.-fy)),(1,0,fx*(1.-fy)),(0,1,(1.-fx)*fy),(1,1,fx*fy)] {
        if let (Some(x),Some(y))=(wrap(ix+dx,texture.width as i32,wraps[0]),wrap(iy+dy,texture.height as i32,wraps[1])) {
            for (c,o) in out.iter_mut().enumerate() {*o+=texture.rgba[(y*texture.width as usize+x)*4+c] as f32/255.*w;}
        }
    }
    out
}
fn edge(a:[f32;2],b:[f32;2],p:[f32;2])->f32 {(b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0])}
fn raster_triangle(points:[[f32;2];3],width:usize,height:usize,work:&mut usize,mut pixel:impl FnMut(usize,[f32;3])->Result<()>) -> Result<()> {
    let area=edge(points[0],points[1],points[2]);if area.abs()<1e-8{return Ok(());}
    let x0=points.iter().map(|p|p[0]).fold(f32::INFINITY,f32::min).floor().clamp(0.,width as f32) as usize;
    let x1=points.iter().map(|p|p[0]).fold(f32::NEG_INFINITY,f32::max).ceil().clamp(0.,width as f32) as usize;
    let y0=points.iter().map(|p|p[1]).fold(f32::INFINITY,f32::min).floor().clamp(0.,height as f32) as usize;
    let y1=points.iter().map(|p|p[1]).fold(f32::NEG_INFINITY,f32::max).ceil().clamp(0.,height as f32) as usize;
    *work+=(x1-x0)*(y1-y0);require(*work<=64*1024*1024,"raster work limit")?;
    for y in y0..y1 {for x in x0..x1 {
        let p=[x as f32+0.5,y as f32+0.5];
        let w=[edge(points[1],points[2],p)/area,edge(points[2],points[0],p)/area,edge(points[0],points[1],p)/area];
        // A half-open edge rule avoids blending shared triangle edges twice.
        let inside=(0..3).all(|k| {let a=points[(k+1)%3];let b=points[(k+2)%3];let (a,b)=if area>0.{(a,b)}else{(b,a)};w[k]>0. || (w[k]==0. && (b[1]>a[1] || (b[1]==a[1] && b[0]<a[0]))) });
        if inside {pixel(y*width+x,w)?;}
    }}
    Ok(())
}
/// Whether a mesh spans some width and height, so its front can be baked (bake_surface).
fn has_front(mesh:&Mesh) -> bool {
    let extent=|k:usize| {let (lo,hi)=mesh.vertices.iter().fold((f32::INFINITY,f32::NEG_INFINITY),|(lo,hi),v|(lo.min(v.position[k]),hi.max(v.position[k])));hi-lo};
    extent(0)>0. && extent(1)>0.
}
fn bake_surface(mesh:&mut Mesh,colors:&[[f32;4]],uvs:&[[[f32;2];3]],mat:&Material,textures:&[Texture]) -> Result<Texture> {
    let mut lo=[f32::INFINITY;3];let mut hi=[f32::NEG_INFINITY;3];
    for v in &mesh.vertices {for k in 0..3 {lo[k]=lo[k].min(v.position[k]);hi[k]=hi[k].max(v.position[k]);}}
    let size=std::array::from_fn::<_,3,_>(|k|hi[k]-lo[k]);
    // The banner is only seen from the front (+Z, turned a few degrees), so a surface with depth is baked as the
    // viewer sees it: projected onto its front, the nearest layer winning each texel. A flat surface keeps the
    // stricter check that its charts never overlap with different colours.
    let planar=size[2]<size[0].max(size[1])*0.0001;
    let coords:Vec<[f32;2]>=mesh.vertices.iter().map(|v|[(v.position[0]-lo[0])/size[0],1.-(v.position[1]-lo[1])/size[1]]).collect();
    let mut texture=Texture{width:512,height:512,rgba:vec![0;512*512*4]};let mut covered=vec![false;512*512];let mut work=0;
    let mut nearest=vec![f32::NEG_INFINITY;512*512];
    for tri in mesh.indices.chunks_exact(3) {
        let ix=[tri[0] as usize,tri[1] as usize,tri[2] as usize];
        raster_triangle(ix.map(|i|coords[i].map(|x|x*512.)),512,512,&mut work,|pixel,w| {
            let color=std::array::from_fn(|k|(0..3).map(|j|colors[ix[j]][k]*w[j]).sum());
            let mut samples=[[1.;4];4];
            for unit in 0..3 {if let Some(t)=mat.textures[unit] {
                let uv=std::array::from_fn(|k|(0..3).map(|j|uvs[ix[j]][unit][k]*w[j]).sum());
                samples[unit]=sample(&textures[t],uv,mat.wraps[unit]);
            }}
            let out=rgba(mat.tev.apply(color,samples,None));
            if planar {
                if covered[pixel] {require(texture.rgba[pixel*4..pixel*4+4].iter().zip(out).all(|(&a,b)|a.abs_diff(b)<=2),"overlapping material bake charts")?;}
            } else {
                let z:f32=(0..3).map(|j|mesh.vertices[ix[j]].position[2]*w[j]).sum();
                if covered[pixel] && z<=nearest[pixel] {return Ok(());}
                nearest[pixel]=z;
            }
            texture.rgba[pixel*4..pixel*4+4].copy_from_slice(&out);covered[pixel]=true;Ok(())
        })?;
    }
    // Extend a two-texel gutter so bilinear filtering at the geometry boundary
    // never mixes an edge with an unpainted texel.
    for _ in 0..2 {
        let before=covered.clone();let pixels=texture.rgba.clone();
        for y in 0..512 {for x in 0..512 {let i=y*512+x;if before[i]{continue;}
            for (nx,ny) in [(x.saturating_sub(1),y),((x+1).min(511),y),(x,y.saturating_sub(1)),(x,(y+1).min(511))] {let n=ny*512+nx;if before[n]{texture.rgba[i*4..i*4+4].copy_from_slice(&pixels[n*4..n*4+4]);covered[i]=true;break;}}
        }}
    }
    for (v,uv) in mesh.vertices.iter_mut().zip(coords) {v.uv=uv;v.color=[255;4];}
    Ok(texture)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture { bytes: Vec<u8>, pointers: Vec<usize> }
    impl Fixture {
        fn new() -> Self { Self { bytes: vec![0; 0x94], pointers: vec![] } }
        fn alloc(&mut self, n: usize) -> usize {
            let at=self.bytes.len();self.bytes.resize((at+n+3)&!3,0);at
        }
        fn u(&mut self, at: usize, v: u32) { self.bytes[at..at+4].copy_from_slice(&v.to_le_bytes()); }
        fn f(&mut self, at: usize, v: f32) { self.u(at,v.to_bits()); }
        fn ptr(&mut self, at: usize, target: usize) {
            self.u(at,(target as i64-at as i64) as i32 as u32);self.pointers.push(at);
        }
        fn magic(&mut self, at: usize, magic: &[u8;4]) { self.bytes[at..at+4].copy_from_slice(magic); }
        fn dict(&mut self, field: usize, name: &str, target: usize) {
            let name_at=self.alloc(name.len()+1);self.bytes[name_at..name_at+name.len()].copy_from_slice(name.as_bytes());
            let d=self.alloc(44);
            let nodes=formats::dict_nodes(&[name.into()]).unwrap();
            let bytes=formats::dict_bytes(&nodes,d,&HashMap::from([(name.into(),name_at)]),&HashMap::from([(name.into(),target)]));
            self.bytes[d..d+44].copy_from_slice(&bytes);
            self.u(field,1);self.ptr(field+4,d);
            self.pointers.extend([d+36,d+40]);
        }
        fn list(&mut self, field: usize, target: usize) {
            let l=self.alloc(4);self.u(field,1);self.ptr(field+4,l);self.ptr(l,target);
        }
        fn finish(mut self) -> (Vec<u8>,Vec<usize>) {
            self.magic(0,b"CGFX");self.u(4,0x0014feff);self.u(8,0x05000000);
            self.u(12,self.bytes.len() as u32);self.u(16,1);self.magic(20,b"DATA");self.u(24,(self.bytes.len()-20) as u32);
            (self.bytes,self.pointers)
        }
    }
    // Entirely synthetic triangle, including its material and interleaved stream.
    fn triangle_cgfx() -> (Vec<u8>,Vec<usize>) {
        let mut b=Fixture::new();
        let m=b.alloc(0xe0);b.magic(m+4,b"CMDL");b.u(m,0x40000012);b.u(m+0x1c,1);b.u(m+0xd4,1);
        for i in 0..3 {b.f(m+0x30+i*4,1.);}
        b.dict(28,"model",m);
        let tx=b.alloc(0x3c);b.u(tx,0x20000011);b.magic(tx+4,b"TXOB");b.u(tx+24,8);b.u(tx+28,8);
        let im=b.alloc(16);b.u(im,8);b.u(im+4,8);b.u(im+8,256);b.ptr(tx+0x38,im);
        let texels=b.alloc(256);b.bytes[texels..texels+256].fill(255);b.ptr(im+12,texels);b.dict(36,"white",tx);
        let name=b.alloc(8);b.bytes[name..name+5].copy_from_slice(b"white");b.ptr(tx+12,name);
        let mat=b.alloc(0x2d4);b.magic(mat+4,b"MTOB");b.ptr(mat+12,name);b.dict(m+0xbc,"mat",mat);
        b.u(mat+0x118,3);b.u(mat+0x11c,0x41);
        b.f(mat+0x17c,1.);b.f(mat+0x180,1.);
        let mapper=b.alloc(0x48);b.ptr(mat+0x274,mapper);b.ptr(mapper+8,tx);b.u(mapper+0x1c,0x809f0081);
        let fs=b.alloc(0xf4);b.ptr(mat+0x288,fs);
        for i in 0..6 {b.u(fs+48+i*28,if i==0 {0x00030003} else {0x000f000f});}
        let mesh=b.alloc(0x28);b.magic(mesh+4,b"SOBJ");b.u(mesh+0x24,0xffff0001);b.list(m+0xb4,mesh);
        let shape=b.alloc(0x44);b.magic(shape+4,b"SOBJ");b.list(m+0xc4,shape);
        let buffer=b.alloc(0x30);b.u(buffer,0x40000002);b.u(buffer+20,60);b.u(buffer+36,20);b.list(shape+0x38,buffer);
        let vertices=b.alloc(60);b.ptr(buffer+24,vertices);
        for (i,values) in [[-1.,-1.,0.,0.,0.],[1.,-1.,0.,1.,0.],[0.,1.,0.,0.5,1.]].into_iter().enumerate() {
            for (k,value) in values.into_iter().enumerate() {b.f(vertices+i*20+k*4,value);}
        }
        let attrs=b.alloc(8);b.u(buffer+40,2);b.ptr(buffer+44,attrs);
        for (i,usage,count,offset) in [(0,0,3,0),(1,4,2,12)] {
            let a=b.alloc(52);b.ptr(attrs+i*4,a);b.u(a,0x40000001);b.u(a+4,usage);b.u(a+36,0x1406);b.u(a+40,count);b.f(a+44,1.);b.u(a+48,offset);
        }
        let set=b.alloc(20);b.list(shape+44,set);let face=b.alloc(24);b.list(set+12,face);
        let stream=b.alloc(44);b.list(face,stream);b.u(stream,0x1403);b.u(stream+4,0x100);b.u(stream+8,6);
        let indices=b.alloc(6);b.bytes[indices..indices+6].copy_from_slice(&[0,0,1,0,2,0]);b.ptr(stream+12,indices);
        b.finish()
    }

    #[test]
    fn banner_file_layout_and_camera() {
        let (input,_)=triangle_cgfx();let mut scene=read_scene(&input, &[]).unwrap();
        let bytes=scene.encode().unwrap();
        assert_eq!(&bytes[..16],&[b'B',b'N',b'R',b'1',1,0,0,0,1,0,0,0,0,0,0,0]);
        assert_eq!(bytes.len(),16+8+256+16+3*24+8);
        assert_eq!(&bytes[16..24],&[8,0,0,0,8,0,0,0]);
        let mesh=280;let b=Blob(&bytes);
        assert_eq!(b.i32(mesh),0);assert_eq!(&bytes[mesh+4..mesh+8],&[0,1,0,0]);
        assert_eq!(b.u32(mesh+8),3);assert_eq!(b.u32(mesh+12),3);
        assert_eq!(b.f32(mesh+16),-1.);assert_eq!(b.f32(mesh+32),1.);
        assert_eq!(&bytes[bytes.len()-8..],&[0,0,1,0,2,0,0,0]);
        scene.camera=Some(Camera{position:[0.,0.,10.],target:[0.;3],up:[0.,1.,0.],fov:1.,near:0.1,far:100.});
        let bytes=scene.encode().unwrap();assert_eq!(Blob(&bytes).u32(12),1);assert_eq!(Blob(&bytes).f32(24),10.);
        assert_eq!(Blob(&bytes).u32(64),8);assert_eq!(bytes.len(),424);
        assert_eq!(preview(&scene).unwrap().len(),512*256*4);
    }

    #[test]
    fn banner_rejects_damaged_input_without_panicking() {
        let (input,pointers)=triangle_cgfx();assert!(bake(&input, &[]).is_some());
        for len in 0..input.len() {
            let mut truncated=input[..len].to_vec();
            if len>=16 {truncated[12..16].copy_from_slice(&(len as u32).to_le_bytes());}
            assert!(bake(&truncated, &[]).is_none(),"truncated at {len}");
        }
        let mut wrong=input.clone();wrong[..4].copy_from_slice(b"NOPE");assert!(bake(&wrong, &[]).is_none());
        for at in pointers {
            let mut corrupt=input.clone();corrupt[at..at+4].copy_from_slice(&i32::MAX.to_le_bytes());
            assert!(bake(&corrupt, &[]).is_none(),"pointer {at:x}");
        }
        let mut bad=input.clone();let r=Reader(Blob(&input));let m=r.dict(28).unwrap()[0].1;
        let shape=r.list(m+0xc4,1).unwrap()[0];let buffer=r.list(shape+0x38,1).unwrap()[0];
        let a=r.list(buffer+40,2).unwrap()[0];bad[a+40..a+44].copy_from_slice(&u32::MAX.to_le_bytes());assert!(bake(&bad, &[]).is_none());
        let mut bad=input.clone();let set=r.list(shape+44,1).unwrap()[0];let face=r.list(set+12,1).unwrap()[0];let desc=r.list(face,1).unwrap()[0];let indices=r.ptr(desc+12).unwrap();
        bad[indices..indices+2].copy_from_slice(&65535u16.to_le_bytes());assert!(bake(&bad, &[]).is_none());
    }

    fn bone(name:&str,parent:i32,translation:[f32;3]) -> Bone {
        Bone{name:name.into(),parent,translation,scale:[1.;3],rotation:[0.;3],inverse:IDENTITY,billboard:0,compensate:false}
    }
    #[test]
    fn banner_hierarchy_rigid_and_smooth_skinning() {
        let mut bones=vec![bone("child",1,[0.,2.,0.]),bone("parent",-1,[3.,0.,0.])];
        let pose=world_pose(&bones, IDENTITY).unwrap();assert_eq!(point(pose[0],[0.;3]),[3.,2.,0.]);
        assert_eq!(skinned([1.,0.,0.],&[],None,&[0],0,&pose,&bones).unwrap(),[4.,2.,0.]);
        assert_eq!(skinned([1.,0.,0.],&[1],None,&[1,0],1,&pose,&bones).unwrap(),[4.,2.,0.]);
        bones[0].inverse=srt([1.;3],[0.;3],[-3.,-2.,0.]);bones[1].inverse=srt([1.;3],[0.;3],[-3.,0.,0.]);
        assert_eq!(skinned([1.,2.,3.],&[0,1],Some(&[0.25,0.75]),&[0,1],2,&pose,&bones).unwrap(),[1.,2.,3.]);
        assert!(skinned([0.;3],&[2],None,&[0],1,&pose,&bones).is_err());
        bones[0].compensate=true;assert!(world_pose(&bones, IDENTITY).is_ok());
        bones[1].scale=[2.;3];assert!(world_pose(&bones, IDENTITY).is_err());
        bones[1].parent=0;assert!(world_pose(&bones, IDENTITY).is_err());
        let mut logo=bone("logo",-1,[1.,0.,0.]);logo.rotation=[0.5,0.5,std::f32::consts::FRAC_PI_2];
        let up=|mode| {let mut b=logo.clone();b.billboard=mode;point(world_pose(&[b], IDENTITY).unwrap()[0],[0.,1.,0.]).map(f32::round)};
        assert_eq!(up(1),[1.,1.,0.]);assert_eq!(up(4),[0.,0.,0.]);
    }

    #[test]
    fn banner_animation_zero_and_visibility() {
        let mut b=Fixture::new();let a=b.alloc(40);b.magic(a,b"CANM");b.u(a+4,0x05000000);
        let track=b.alloc(64);b.u(track,0x03ff0000 & !(0x00800000));b.u(track,0x037f2000);b.u(track+16,5);b.f(track+48,7.);b.dict(a+24,"root",track);
        let rest=vec![bone("root",-1,[1.,2.,3.])];let pose=skeletal_pose(&Reader(Blob(&b.bytes)),a,&rest).unwrap();
        assert_eq!(pose[0].translation,[7.,2.,3.]);assert_eq!(rest[0].translation,[1.,2.,3.]);
        b.u(track+16,9);assert!(skeletal_pose(&Reader(Blob(&b.bytes)),a,&rest).is_err());
        let curve=b.alloc(20);b.f(curve+4,10.);b.u(curve+12,2);b.f(curve+16,0.25);
        assert_eq!(frame_zero(&Reader(Blob(&b.bytes)),curve).unwrap(),0.25);
        // Ultra Moon's shine: two segments, the first from frame 70, held until then unless it repeats
        let late=b.alloc(24);b.f(late,70.);b.f(late+4,110.);b.u(late+16,2);let segment=b.alloc(28);b.ptr(late+20,segment);
        b.f(segment,70.);b.f(segment+4,110.);b.u(segment+8,6<<5);b.u(segment+12,1);b.f(segment+24,0.5);
        assert_eq!(frame_zero(&Reader(Blob(&b.bytes)),late).unwrap(),0.5);
        b.u(late+8,1);assert!(frame_zero(&Reader(Blob(&b.bytes)),late).is_err());
        b.u(late+8,0);b.f(late,-1.);assert!(frame_zero(&Reader(Blob(&b.bytes)),late).is_err());
        let v=b.alloc(40);b.magic(v,b"CANM");b.u(v+4,0x07000000);
        let t=b.alloc(16);b.u(t+8,2);let c=b.alloc(16);b.ptr(t+12,c);b.f(c+4,2.);let bits=b.alloc(4);b.ptr(c+12,bits);b.u(bits,1);b.dict(v+24,"node",t);
        assert_eq!(visibility(&Reader(Blob(&b.bytes)),Some(v)).unwrap().get("node"),Some(&true));
    }

    #[test]
    fn banner_regional_texture_stands_in_for_the_common_one() {
        let (common,_)=triangle_cgfx();let mut region=common.clone();
        let r=Reader(Blob(&common));let image=r.ptr(r.dict(36).unwrap()[0].1+0x38).unwrap();let texels=r.ptr(image+12).unwrap();
        region[texels..texels+256].fill(0x80);
        let alone=read_scene(&common, &[]).unwrap();let both=read_scene(&common, &[region.clone()]).unwrap();
        assert_eq!(both.textures[0].rgba,read_scene(&region, &[]).unwrap().textures[0].rgba);
        assert_ne!(both.textures[0].rgba,alone.textures[0].rgba);
    }

    #[test]
    fn banner_keeps_a_test_that_always_passes() {
        let (mut bytes,_)=triangle_cgfx();
        let r=Reader(Blob(&bytes));let m=r.dict(28).unwrap()[0].1;let mat=r.dict(m+0xbc).unwrap()[0].1;
        bytes[mat+0x11c]=0x11;
        assert_eq!(&read_scene(&bytes, &[]).unwrap().encode().unwrap()[284..288],&[0,1,1,0]);
        bytes[mat+0x11c]=0x21;assert!(read_scene(&bytes, &[]).is_err());
    }

    #[test]
    fn banner_size_cap_and_blending() {
        let (input,_)=triangle_cgfx();let mut scene=read_scene(&input, &[]).unwrap();
        scene.textures[0].rgba.resize(LIMIT,255);assert!(scene.encode().is_err());
        let mut scene=read_scene(&input, &[]).unwrap();scene.meshes[0].texture=-1;scene.meshes[0].blend=1;
        for v in &mut scene.meshes[0].vertices {v.color=[255,0,0,128];}
        let preview=preview(&scene).unwrap();let center=(128*512+256)*4;
        assert!((135..=140).contains(&preview[center]));assert!(preview[center+1]<20);
    }

    #[test]
    fn banner_camera_parser_and_texture_transform() {
        let (bytes,pointers)=triangle_cgfx();let mut b=Fixture{bytes,pointers};
        let c=b.alloc(0xc8);b.magic(c+4,b"CCAM");b.f(c+0x50,10.);b.u(c+0xb4,1);
        let view=b.alloc(32);b.ptr(c+0xbc,view);b.f(view+24,1.);
        let projection=b.alloc(20);b.ptr(c+0xc0,projection);b.f(projection+4,1.);b.f(projection+8,100.);b.f(projection+12,2.);b.f(projection+16,1.);
        b.dict(68,"camera",c);let (bytes,_)=b.finish();let scene=read_scene(&bytes, &[]).unwrap();
        assert_eq!(scene.camera.as_ref().unwrap().position,[0.,0.,10.]);
        assert!(preview(&scene).is_ok());
        let coord=Coordinator{source:0,mode:0,scale:[2.,3.],rotation:0.,translation:[0.25,0.5],reflect:false};
        assert_eq!(coord.uv([0.75,0.75]),[1.,0.75]);
    }

    #[test]
    fn banner_material_constant_is_folded_into_vertex_color() {
        let (mut bytes,_)=triangle_cgfx();
        let r=Reader(Blob(&bytes));let m=r.dict(28).unwrap()[0].1;
        let mat=r.dict(m+0xbc).unwrap()[0].1;let fs=r.ptr(mat+0x288).unwrap();
        bytes[mat+0xe8..mat+0xec].copy_from_slice(&[128,64,255,192]);
        bytes[fs+48..fs+52].copy_from_slice(&0x003e003eu32.to_le_bytes());
        bytes[fs+60..fs+64].copy_from_slice(&0x00010001u32.to_le_bytes());
        let scene=read_scene(&bytes, &[]).unwrap();
        assert_eq!(scene.textures.len(),1);
        assert!(scene.meshes[0].vertices.iter().all(|v|v.color==[128,64,255,192]));
    }

    #[test]
    fn banner_preview_obeys_depth_write_and_additive_draw_order() {
        let (input,_)=triangle_cgfx();let mut scene=read_scene(&input, &[]).unwrap();
        let mut back=read_scene(&input, &[]).unwrap().meshes.remove(0);
        scene.meshes[0].texture=-1;back.texture=-1;
        for v in &mut scene.meshes[0].vertices {v.position[2]=1.;v.color=[255,0,0,255];}
        for v in &mut back.vertices {v.color=[0,0,255,255];}
        scene.meshes.push(back);let center=(128*512+256)*4;
        assert_eq!(&preview(&scene).unwrap()[center..center+3],&[255,0,0]);
        scene.meshes[0].depth_write=false;
        assert_eq!(&preview(&scene).unwrap()[center..center+3],&[0,0,255]);
        scene.meshes[1].blend=2;
        for v in &mut scene.meshes[1].vertices {v.color[3]=128;}
        assert_eq!(&preview(&scene).unwrap()[center..center+3],&[255,0,128]);
    }
    fn dot(a:[f32;3],b:[f32;3])->f32 {(0..3).map(|i|a[i]*b[i]).sum()}
    fn sub(a:[f32;3],b:[f32;3])->[f32;3] {std::array::from_fn(|i|a[i]-b[i])}
    fn cross(a:[f32;3],b:[f32;3])->[f32;3] {[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]]}
    fn unit(a:[f32;3])->[f32;3] {let n=dot(a,a).sqrt();a.map(|v|v/n)}
    fn png(path:&std::path::Path,width:u32,height:u32,rgba:&[u8]) {
        let file=std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        let mut encoder=png::Encoder::new(file,width,height);encoder.set_color(png::ColorType::Rgba);encoder.set_depth(png::BitDepth::Eight);
        encoder.write_header().unwrap().write_image_data(rgba).unwrap();
    }
    fn preview(scene:&Scene)->Result<Vec<u8>> {
        let (width,height)=(512,256);let (lo,hi)=scene.bounds();
        let scale=(width as f32/(hi[0]-lo[0])).min(height as f32/(hi[1]-lo[1]))*0.9;
        let mut pixels=vec![[0.08,0.09,0.12,1.];width*height];let mut depth=vec![f32::INFINITY;width*height];let mut work=0;
        for mesh in &scene.meshes {
            let projected:Vec<[f32;4]>=mesh.vertices.iter().map(|v| {
                if let Some(c)=&scene.camera {
                    let forward=unit(sub(c.target,c.position));let right=unit(cross(forward,c.up));let up=cross(right,forward);
                    let p=sub(v.position,c.position);let z=dot(p,forward);let f=height as f32*0.5/(c.fov*0.5).tan();
                    [width as f32*0.5+dot(p,right)*f/z,height as f32*0.5-dot(p,up)*f/z,z,1./z]
                } else {[width as f32*0.5+(v.position[0]-(lo[0]+hi[0])*0.5)*scale,height as f32*0.5-(v.position[1]-(lo[1]+hi[1])*0.5)*scale,-v.position[2],1.]}
            }).collect();
            for tri in mesh.indices.chunks_exact(3) {
                let ix=[tri[0] as usize,tri[1] as usize,tri[2] as usize];let p=ix.map(|i|projected[i]);
                if let Some(c)=&scene.camera {require(p.iter().all(|v|v[2]>=c.near && v[2]<=c.far),"preview triangle crosses camera clipping planes")?;}
                raster_triangle(p.map(|p|[p[0],p[1]]),width,height,&mut work,|pixel,w| {
                    let sum=(0..3).map(|j|w[j]*p[j][3]).sum::<f32>();let w=std::array::from_fn::<_,3,_>(|j|w[j]*p[j][3]/sum);
                    let z=(0..3).map(|j|p[j][2]*w[j]).sum::<f32>();if z>depth[pixel] && !mesh.depth_always {return Ok(());}
                    let uv=std::array::from_fn(|k|(0..3).map(|j|mesh.vertices[ix[j]].uv[k]*w[j]).sum());
                    let tex=if mesh.texture<0 {[1.;4]} else {sample(&scene.textures[mesh.texture as usize],uv,[0;2])};
                    let src: [f32;4]=std::array::from_fn(|k|tex[k]*(0..3).map(|j|mesh.vertices[ix[j]].color[k] as f32/255.*w[j]).sum::<f32>());
                    let dst=pixels[pixel];let a=src[3];
                    pixels[pixel]=match mesh.blend {0=>src,1=>std::array::from_fn(|k|src[k]*a+dst[k]*(1.-a)),_=>std::array::from_fn(|k|(src[k]*a+dst[k]).min(1.))};
                    if mesh.depth_write {depth[pixel]=z;}Ok(())
                })?;
            }
        }
        Ok(pixels.into_iter().flat_map(|p|rgba([p[0],p[1],p[2],1.])).collect())
    }
    #[test]
    #[ignore]
    fn banner_real_dumps() {
        struct TestLog;
        impl log::Log for TestLog {
            fn enabled(&self, _: &log::Metadata) -> bool {true}
            fn log(&self, record: &log::Record) {eprintln!("{}",record.args());}
            fn flush(&self) {}
        }
        let _=log::set_logger(&TestLog);log::set_max_level(log::LevelFilter::Warn);
        let Ok(paths)=std::env::var("EMBLEM_DUMPS") else {return};
        let out=std::env::var_os("EMBLEM_OUT").map(std::path::PathBuf::from);
        if let Some(out)=&out {std::fs::create_dir_all(out).unwrap();}
        for path in paths.split(';') {
            let title=match zakuro_fs::Title::load(std::path::Path::new(path)) {Ok(t)=>t,Err(e)=>{eprintln!("{path}: UNREADABLE: {e}");continue;}};
            let graphics=crate::cart_art::cbmd_graphics(title.exefs_file("banner").unwrap(),title.exefs_file("icon").and_then(zakuro_fs::smdh::Smdh::parse).unwrap().regions).unwrap();
            let bytes=&graphics[0];
            let stem=std::path::Path::new(path).file_stem().unwrap().to_string_lossy();
            let r=Reader(Blob(&bytes));let data=r.0.u16(6) as usize;
            eprintln!("{stem}: regional CGFX entries={}", graphics.len()-1);
            for (i,region) in graphics.iter().enumerate().skip(1) {
                let r=Reader(Blob(region));let data=cgfx_header(region).unwrap();
                let models=r.dict(data+8).unwrap();
                eprintln!("{stem}: region {i}: models={} meshes={}",models.len(),models.iter().map(|(_,m)|r.u(m+0xb4).unwrap()).sum::<u32>());
            }
            let models=r.dict(data+8).unwrap();let mut meshes=0;let mut bones=0;
            for (_,m) in &models {
                meshes+=r.u(m+0xb4).unwrap();
                if r.u(*m).unwrap()&0x80!=0 {bones+=r.u(r.ptr(m+0xe0).unwrap()+0x18).unwrap();}
            }
            eprintln!("{stem}: source models={} meshes={meshes} bones={bones} textures={} skeletal_animations={} material_animations={} visibility_animations={} cameras={}",models.len(),r.u(data+16).unwrap(),r.u(data+80).unwrap(),r.u(data+88).unwrap(),r.u(data+96).unwrap(),r.u(data+48).unwrap());
            match read_scene(bytes, &graphics[1..]) {
                Ok(scene)=>{
                    let encoded=scene.encode().unwrap();assert_eq!(bake(bytes, &graphics[1..]).as_deref(),Some(encoded.as_slice()));
                    eprintln!("{stem}: baked models={} meshes={} bones={} textures={} bytes={} pose={} camera={} bounds={:?}",scene.models,scene.meshes.len(),scene.bones,scene.textures.len(),encoded.len(),if scene.animated==0 {"rest"}else{"anim frame 0"},scene.camera.is_some(),scene.bounds());
                    if let Some(out)=&out {
                        let stale=out.join(format!("{stem}-fallback.png"));if stale.exists(){std::fs::remove_file(stale).unwrap();}
                        png(&out.join(format!("{stem}.png")),512,256,&preview(&scene).unwrap());
                    }
                },
                Err(e)=>{
                    assert!(bake(bytes, &graphics[1..]).is_none());eprintln!("{stem}: FALLBACK: {e}; bounds unavailable; pose rest (no accepted bake)");
                    if let Some(out)=&out {
                        let stale=out.join(format!("{stem}.png"));if stale.exists(){std::fs::remove_file(stale).unwrap();}
                        let textures=crate::cart_art::cgfx_textures(&bytes);let t=crate::cart_art::splash(&textures).unwrap();
                        png(&out.join(format!("{stem}-fallback.png")),t.width,t.height,&crate::cart_art::decode(t).unwrap());
                    }
                }
            }
        }
    }
}
