//! The pictures EmblemDS's game picker puts on a game's cartridge, read from the player's own game
//! file at setup: the large HOME Menu icon (the ExeFS "icon", SMDH) and the largest picture of the
//! HOME Menu banner (the ExeFS "banner": a CBMD holding an LZ11-packed CGFX model whose textures
//! are the banner's artwork). Nothing of the game is shipped with the app; the picker keeps the
//! results beside the installed game.
//!
//! Each result is `w` and `h` as little endian u32, then w*h RGBA bytes (the format Logo uses).

/// A texture of the banner's model, still in the GPU's format.
#[derive(Debug)]
pub struct Texture<'a> {
    pub name: String,
    pub width: u32,
    pub height: u32,
    /// The PICA200 texture format number (0 RGBA8 … 12 ETC1, 13 ETC1A4).
    pub format: u32,
    /// The first mip level.
    pub data: &'a [u8],
}

fn u32_at(data: &[u8], at: usize) -> Option<u32> { Some(u32::from_le_bytes(data.get(at..at.checked_add(4)?)?.try_into().ok()?)) }

/// An offset stored relative to where it is stored, as CGFX does.
fn relative(data: &[u8], at: usize) -> Option<usize> {
    let offset = u32_at(data, at)? as i32;
    if offset == 0 { return None; }
    let target = usize::try_from(at as i64 + offset as i64).ok()?;
    data.get(target)?;
    Some(target)
}

/// The bytes one mip level of `format` takes, or None for a format the picker can't use.
fn level_bytes(format: u32, width: u32, height: u32) -> Option<usize> {
    let texels = width as usize * height as usize;
    Some(match format {
        0 => texels * 4,
        1 => texels * 3,
        2..=6 => texels * 2,
        7..=9 => texels,
        10 | 11 | 12 => texels / 2,
        13 => texels,
        _ => return None,
    })
}

/// The CGFX inside a CBMD (still packed, as stored).
pub fn cbmd_common(cbmd: &[u8]) -> Option<&[u8]> {
    if cbmd.get(..4)? != b"CBMD" { return None; }
    let at = u32_at(cbmd, 0x08)? as usize;
    cbmd.get(at..).filter(|rest| !rest.is_empty())
}

/// The CBMD's CGFX for a console in the game's own region, in English but for Japan: after the common one come one for
/// each language of Europe (English first), Japan's, then one for each language of the USA (English first).
fn cbmd_language(regions: u32) -> Option<usize> {
    use zakuro_fs::smdh::{REGION_EUROPE, REGION_JAPAN, REGION_USA};
    [(REGION_USA, 10), (REGION_EUROPE, 1), (REGION_JAPAN, 9)].into_iter().find(|(region, _)| regions & region != 0).map(|(_, slot)| slot)
}

/// Common CGFX, followed by the one that replaces parts of it for the game's region (Smdh::regions) where there is one.
/// Without one the common file is in that language already: Pokemon Moon has one for every language but English.
/// Bound compressed slices and declared expansion before calling the shared LZ reader.
/// CBMD has fourteen CGFX offsets at 0x08..0x40 and a sound offset at 0x84.
pub(crate) fn cbmd_graphics(cbmd: &[u8], regions: u32) -> Result<Vec<Vec<u8>>, String> {
    const LIMIT: usize = 8 * 1024 * 1024;
    let invalid = || "invalid CBMD graphics table".to_owned();
    if cbmd.get(..4) != Some(b"CBMD") || cbmd.len() < 0x88 { return Err(invalid()); }
    let mut offsets = Vec::new();
    for field in (8..0x40).step_by(4) {
        let at = u32_at(cbmd, field).ok_or_else(invalid)? as usize;
        if at == 0 && field != 8 { continue; }
        if at < 0x88 || at >= cbmd.len() { return Err(invalid()); }
        if !offsets.contains(&at) { offsets.push(at); }
    }
    let sound = u32_at(cbmd, 0x84).ok_or_else(invalid)? as usize;
    if sound != 0 && (sound >= cbmd.len() || offsets.iter().any(|&at| at >= sound)) { return Err(invalid()); }
    let mut wanted = vec![u32_at(cbmd, 8).ok_or_else(invalid)? as usize];
    if let Some(at) = cbmd_language(regions).and_then(|slot| u32_at(cbmd, 8 + slot * 4)).map(|at| at as usize) {
        if at != 0 && !wanted.contains(&at) { wanted.push(at); }
    }
    let mut total = 0usize;
    let mut graphics = Vec::new();
    for &at in &wanted {
        let end = offsets.iter().copied().filter(|&next| next > at)
            .chain((sound != 0).then_some(sound)).min().unwrap_or(cbmd.len());
        let packed = &cbmd[at..end];
        if packed.first() != Some(&0x11) { return Err("CBMD graphics must be LZ11".into()); }
        let short = (u32_at(packed, 0).ok_or_else(invalid)? >> 8) as usize;
        let size = if short == 0 { u32_at(packed, 4).ok_or_else(invalid)? as usize } else { short };
        total = total.checked_add(size).ok_or_else(invalid)?;
        if size < 20 || total > LIMIT { return Err("CBMD graphics exceed 8 MiB".into()); }
        let bytes = exalt_mods::lz::unpack(packed)?;
        if bytes.len() != size { return Err("CBMD expansion length mismatch".into()); }
        graphics.push(bytes);
    }
    Ok(graphics)
}

/// The image textures of a CGFX file (the textures dictionary, DATA's second entry).
pub fn cgfx_textures(cgfx: &[u8]) -> Vec<Texture<'_>> {
    let mut found = Vec::new();
    let _ = (|| -> Option<()> {
        if cgfx.get(..4)? != b"CGFX" { return None; }
        // the header's size (where DATA starts) is the u16 after the byte order mark
        let data = u16::from_le_bytes(cgfx.get(6..8)?.try_into().ok()?) as usize;
        if cgfx.get(data..data.checked_add(4)?)? != b"DATA" { return None; }
        // DATA: magic, size, then (count, relative offset) per dictionary: models first, textures second
        let count = u32_at(cgfx, data + 0x10)? as usize;
        if count == 0 { return Some(()); }
        let dict = relative(cgfx, data + 0x14)?;
        if cgfx.get(dict..dict + 4)? != b"DICT" { return None; }
        let entries = (u32_at(cgfx, dict + 8)? as usize).min(64);
        for index in 0..entries {
            // after the root node: 16 bytes per entry, its name and its data at +8 and +12
            let entry = dict + 0x1C + index * 0x10;
            let name_at = relative(cgfx, entry + 8)?;
            let object = relative(cgfx, entry + 12)?;
            let name = cgfx.get(name_at..)?.split(|&b| b == 0).next().map(|n| String::from_utf8_lossy(n).into_owned()).unwrap_or_default();
            if let Some(texture) = texture(cgfx, object, name, None) { found.push(texture); }
        }
        Some(())
    })();
    found
}

/// A TXOB that is an image texture: type 0x20000011, then "TXOB"; height, width at 0x18;
/// the PICA format at 0x34; the image (height, width, size, relative data offset) at 0x3C.
pub(crate) fn texture(cgfx: &[u8], at: usize, name: String, cube_face: Option<usize>) -> Option<Texture<'_>> {
    let face = match (u32_at(cgfx, at)?, cube_face) {
        (0x2000_0011, None) => 0,
        (0x2000_0009, Some(face)) if face < 6 => face,
        _ => return None,
    };
    if cgfx.get(at + 4..at + 8)? != b"TXOB" { return None; }
    let (height, width, format) = (u32_at(cgfx, at + 0x18)?, u32_at(cgfx, at + 0x1C)?, u32_at(cgfx, at + 0x34)?);
    if width == 0 || height == 0 || width > 1024 || height > 1024 || width % 8 != 0 || height % 8 != 0 { return None; }
    let image = relative(cgfx, at + 0x38 + face * 4)?;
    let size = level_bytes(format, width, height)?;
    if (u32_at(cgfx, image + 8)? as usize) < size { return None; }
    let start = relative(cgfx, image + 0x0C)?;
    let data = cgfx.get(start..start.checked_add(size)?)?;
    Some(Texture { name, width, height, format, data })
}

/// The texture the picker shows as the game's splash. Banners keep the game's logo as a wide
/// picture with alpha (Shadows of Valentia's "Fire Emblem Echoes" lettering), so that comes first;
/// failing one, the largest picture (Awakening's banner has only opaque ones: the Brand).
pub fn splash<'a>(textures: &'a [Texture<'a>]) -> Option<&'a Texture<'a>> {
    let alpha = |t: &Texture| matches!(t.format, 0 | 2 | 4 | 5 | 9 | 13);
    textures.iter().max_by_key(|t| (alpha(t) && t.width >= 2 * t.height, t.width as u64 * t.height as u64))
}

/// The texture as RGBA rows, top row first (the decoders already give the picture's order).
pub fn decode(texture: &Texture) -> Option<Vec<u8>> {
    use zakuro_gpu::texture::{decode_etc1_texture, decode_texture, TextureFormat::*};
    let format = [Rgba8, Rgb8, Rgba5551, Rgb565, Rgba4, La8, Hilo8, L8, A8, La4, L4, A4, Etc1, Etc1A4].get(texture.format as usize).copied()?;
    let texels = if matches!(format, Etc1 | Etc1A4) {
        decode_etc1_texture(texture.data, format, texture.width, texture.height)?
    } else {
        decode_texture(texture.data, format, texture.width, texture.height)?
    };
    Some(texels.into_iter().flatten().collect())
}

/// `w`, `h`, then the RGBA bytes.
pub fn picture(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(8 + rgba.len());
    bytes.extend_from_slice(&width.to_le_bytes());
    bytes.extend_from_slice(&height.to_le_bytes());
    bytes.extend_from_slice(rgba);
    bytes
}

    fn write(path: &std::path::Path, bytes: &[u8]) -> Result<(), String> {
        let part = path.with_extension("part");
        std::fs::write(&part, bytes).map_err(|e| format!("{}: {e}", part.display()))?;
        std::fs::rename(&part, path).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Writes the icon, banner picture and optional BNR1 model. Model decoding or
    /// writing must never prevent the two existing picture outputs from working.
    pub fn extract(rom: &std::path::Path, icon: &std::path::Path, banner: &std::path::Path, model: &std::path::Path) -> Result<(), String> {
        let title = zakuro_fs::Title::load(rom).map_err(|e| format!("The game file can't be read: {e}"))?;
        let smdh = title.exefs_file("icon").and_then(zakuro_fs::smdh::Smdh::parse).ok_or("the game has no icon")?;
        let side = zakuro_fs::smdh::ICON_SIZE as u32;
        write(icon, &picture(side, side, &smdh.icon))?;
        let cgfx = title.exefs_file("banner").and_then(cbmd_common).and_then(|packed| exalt_mods::lz::unpack(packed).ok());
        let splash = (|| {
            let textures = cgfx_textures(cgfx.as_deref()?);
            let chosen = self::splash(&textures)?;
            Some(picture(chosen.width, chosen.height, &decode(chosen)?))
        })();
        let baked = title.exefs_file("banner").and_then(|cbmd| {
            match cbmd_graphics(cbmd, smdh.regions) {
                Ok(graphics) => crate::banner_model::bake(&graphics[0], &graphics[1..]),
                Err(error) => { log::warn!("Banner model fallback: {error}"); None }
            }
        });
        write_model(model, baked.as_deref());
        match splash {
            Some(bytes) => write(banner, &bytes),
            None => {
                log::warn!("EmblemDS: the banner of {} has no picture the picker can use", rom.display());
                let _ = std::fs::remove_file(banner);
                Ok(())
            }
        }
    }

    fn write_model(path: &std::path::Path, bytes: Option<&[u8]>) {
        if let Some(bytes) = bytes {
            match write(path, bytes) {
                Ok(()) => return,
                Err(error) => log::warn!("EmblemDS: banner model not saved: {error}"),
            }
        }
        for stale in [path.to_path_buf(), path.with_extension("part")] {
            if let Err(error) = std::fs::remove_file(&stale) {
                if error.kind() != std::io::ErrorKind::NotFound {
                    log::warn!("EmblemDS: cannot remove stale banner model {}: {error}", stale.display());
                }
            }
        }
    }

#[cfg(target_os = "android")]
mod jni_bridge {
    use jni::objects::{JClass, JString};
    use jni::sys::jstring;
    use jni::JNIEnv;
    use std::path::PathBuf;

    /// Null when the icon (and, when it could be read, the banner) were written, else what went wrong.
    #[no_mangle]
    pub extern "system" fn Java_io_github_zakuro_android_CartArt_nativeExtract<'a>(mut env: JNIEnv<'a>, _: JClass<'a>, rom: JString<'a>, icon: JString<'a>, banner: JString<'a>, model: JString<'a>) -> jstring {
        let text = |env: &mut JNIEnv<'a>, s: &JString<'a>| env.get_string(s).map(String::from).unwrap_or_default();
        let (rom, icon, banner) = (PathBuf::from(text(&mut env, &rom)), PathBuf::from(text(&mut env, &icon)), PathBuf::from(text(&mut env, &banner)));
        let model = PathBuf::from(text(&mut env, &model));
        let result = std::panic::catch_unwind(|| super::extract(&rom, &icon, &banner, &model)).unwrap_or_else(|_| Err("Reading the game's icon failed unexpectedly.".to_owned()));
        match result {
            Ok(()) => std::ptr::null_mut(),
            Err(error) => env.new_string(error).map(|s| s.into_raw()).unwrap_or(std::ptr::null_mut()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn banner_model_optional_write_clears_stale_files() {
        let root = std::env::temp_dir().join(format!("emblem-model-write-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let model = root.join("model.bin");
        write_model(&model, Some(b"BNR1"));
        assert_eq!(std::fs::read(&model).unwrap(), b"BNR1");
        std::fs::write(model.with_extension("part"), b"partial").unwrap();
        write_model(&model, None);
        assert!(!model.exists());
        assert!(!model.with_extension("part").exists());
        // An unwritable destination stays optional and does not panic.
        write_model(&root.join("missing/model.bin"), Some(b"BNR1"));
        std::fs::remove_dir(&root).unwrap();
    }

    /// A CGFX with one 8x8 RGBA8 texture named "T", laid out as the banners are.
    fn sample() -> Vec<u8> {
        let mut c = vec![0u8; 0x200];
        c[..4].copy_from_slice(b"CGFX");
        c[6] = 0x14;
        c[0x14..0x18].copy_from_slice(b"DATA");
        c[0x24..0x28].copy_from_slice(&1u32.to_le_bytes()); // one texture
        c[0x28..0x2C].copy_from_slice(&(0x40u32 - 0x28).to_le_bytes());
        c[0x40..0x44].copy_from_slice(b"DICT");
        c[0x48..0x4C].copy_from_slice(&1u32.to_le_bytes());
        let entry = 0x40 + 0x1C;
        c[entry + 8..entry + 12].copy_from_slice(&(0x80u32 - (entry as u32 + 8)).to_le_bytes());
        c[entry + 12..entry + 16].copy_from_slice(&(0x90u32 - (entry as u32 + 12)).to_le_bytes());
        c[0x80] = b'T';
        let t = 0x90;
        c[t..t + 4].copy_from_slice(&0x2000_0011u32.to_le_bytes());
        c[t + 4..t + 8].copy_from_slice(b"TXOB");
        c[t + 0x18..t + 0x1C].copy_from_slice(&8u32.to_le_bytes());
        c[t + 0x1C..t + 0x20].copy_from_slice(&8u32.to_le_bytes());
        c[t + 0x38..t + 0x3C].copy_from_slice(&4u32.to_le_bytes()); // the image right after
        c[t + 0x44..t + 0x48].copy_from_slice(&256u32.to_le_bytes());
        c[t + 0x48..t + 0x4C].copy_from_slice(&(0x100u32 - (t as u32 + 0x48)).to_le_bytes());
        // the first texel: opaque red, stored A, B, G, R
        c[0x100..0x104].copy_from_slice(&[255, 0, 0, 255]);
        c
    }

    #[test]
    fn the_banners_textures_are_found() {
        let c = sample();
        let textures = cgfx_textures(&c);
        assert_eq!(textures.len(), 1);
        let t = &textures[0];
        assert_eq!((t.name.as_str(), t.width, t.height, t.format, t.data.len()), ("T", 8, 8, 0, 256));
        let rgba = decode(t).unwrap();
        assert_eq!(rgba.len(), 8 * 8 * 4);
        assert_eq!(&rgba[..4], &[255, 0, 0, 255]);
    }

    #[test]
    fn damaged_files_give_nothing() {
        let mut c = sample();
        c[0x48..0x4C].copy_from_slice(&1000u32.to_le_bytes()); // entries past the end
        c.truncate(0x60);
        assert!(cgfx_textures(&c).is_empty());
        assert!(cgfx_textures(b"CGFX").is_empty());
        assert!(cbmd_common(b"CBMD").is_none());
    }

    /// Writes the pictures of real dumps for a look: EMBLEM_CGFX=path;path (unpacked banner CGFX files), EMBLEM_OUT=folder.
    #[test]
    #[ignore]
    fn real_banners() {
        let (Ok(roms), Ok(out)) = (std::env::var("EMBLEM_CGFX"), std::env::var("EMBLEM_OUT")) else { return };
        for (n, path) in roms.split(';').enumerate() {
            let cgfx = std::fs::read(path).unwrap();
            let textures = cgfx_textures(&cgfx);
            for t in &textures { eprintln!("{path}: {} {}x{} format {}", t.name, t.width, t.height, t.format); }
            let chosen = splash(&textures).unwrap();
            std::fs::write(format!("{out}/banner{n}.bin"), picture(chosen.width, chosen.height, &decode(chosen).unwrap())).unwrap();
        }
    }

    /// Reads real dumps as setup and the picker do: EMBLEM_DUMPS=path;path. Prints each title's
    /// ID, product code, icon title and the banner picture the cart's label would use.
    #[test]
    #[ignore]
    fn real_dumps() {
        let Ok(roms) = std::env::var("EMBLEM_DUMPS") else { return };
        for rom in roms.split(';') {
            let title = zakuro_fs::Title::load(std::path::Path::new(rom)).unwrap();
            let smdh = title.exefs_file("icon").and_then(zakuro_fs::smdh::Smdh::parse).expect("icon");
            let cgfx = exalt_mods::lz::unpack(title.exefs_file("banner").and_then(cbmd_common).expect("banner")).unwrap();
            let textures = cgfx_textures(&cgfx);
            let chosen = splash(&textures).expect("a picture for the label");
            assert!(decode(chosen).is_some());
            eprintln!(
                "{rom}: {:016X} {} \"{}\" ({}), label {} {}x{} format {}",
                title.program_id(), title.ncch.product_code.trim_end_matches(' '), smdh.name, smdh.publisher,
                chosen.name, chosen.width, chosen.height, chosen.format
            );
        }
    }
}
