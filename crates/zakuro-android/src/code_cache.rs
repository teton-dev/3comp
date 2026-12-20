//! Reusing the game code built before (setup.rs). A build keeps the objects compiled from the game's
//! generated C, named by what they were compiled from: the C file, the headers it includes and the
//! toolchain. The next build, after an app update or for new mods, writes the C again (deterministic:
//! the same inputs give the same bytes), links in every object whose inputs are unchanged and compiles
//! only the rest. A change to an override's body only recompiles the overrides; adding or removing an
//! override's address changes the executable's functions.h, so every file that includes it compiles
//! again. A new 3dsrecomp changes the C or the toolchain key, so nothing stale is ever linked in.
//!
//! [`identity`] says what the app would compile into a title now, without the game file: ExaltSetup.java
//! stores it beside the title.so it installs, and a game whose stored identity differs from the app's
//! does not start until its code is updated.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

/// The 3dsrecomp revision zakuro-android's Cargo.toml pins (a test checks they agree): it decides the
/// generated C and the compiler flags 3dsrecomp adds, so it is part of every key and identity.
pub(crate) const RECOMP_REV: &str = "0c1c70059fc653eefbbc86f0b26f9607d7e7af4c";

/// What a kept object is named with, before ".o": its key, 64 hex digits.
const OBJECT_EXTENSION: &str = "o";
/// An object being kept is written under this name first, then renamed, so a kept object is never partial.
const PARTIAL_SUFFIX: &str = ".partial";

/// The overrides the app compiles into a title: oras-mods' for the Gen 6 and Gen 7 PokÃ©mon games,
/// exalt-mods' for Fire Emblem Awakening, none for the rest. Both crates give none for another title.
/// For a game built with its update, update is the update's remaster version: an update relinks the code
/// (in Alpha Sapphire 1.4 all 21 of native 60's addresses hold other code), so only overrides ported to
/// that update's own addresses apply, and none for an update they weren't made for.
#[cfg(any(target_os = "android", test))]
pub(crate) fn override_sources(program_id: u64, update: Option<u16>) -> Result<Vec<(&'static str, String)>, String> {
    if let Some(remaster) = update {
        return Ok(oras_mods::update_overrides(program_id, remaster));
    }
    let pokemon = oras_mods::overrides(program_id);
    if !pokemon.is_empty() {
        return Ok(pokemon);
    }
    exalt_mods::overrides(program_id)
}

/// What this app compiles into the title, as hex: the 3dsrecomp revision and the overrides (names and
/// text), the update it is built with as (title ID, version), if any, and whether the code reaches
/// memory through page tables, which a device that can't make views needs. A title.so built by another
/// app version with other overrides, with another update or none, or for the other way of reaching
/// memory has another identity, so a device whose pages changed size builds it again. A build without
/// an update, reaching memory through views, has the identity it had before either could differ.
pub(crate) fn identity(overrides: &[(&str, String)], update: Option<(u64, u16)>, memory: recomp_abi::Memory) -> String {
    let mut hash = Sha256::new();
    field(&mut hash, RECOMP_REV.as_bytes());
    for (name, text) in overrides {
        field(&mut hash, name.as_bytes());
        field(&mut hash, text.as_bytes());
    }
    // one field more than the overrides' pairs, so it can't be read as an override
    if let Some((title_id, version)) = update {
        let mut bytes = title_id.to_le_bytes().to_vec();
        bytes.extend_from_slice(&version.to_le_bytes());
        field(&mut hash, &bytes);
    }
    // a field of another length than the update's, so the two can't be taken for each other
    if memory == recomp_abi::Memory::PageTables {
        field(&mut hash, b"page tables");
    }
    hex(&hash.finalize())
}

/// The part of `clang --version` that names the compiler: without its InstalledDir line, which is
/// the app's native library folder and changes with every install.
pub(crate) fn compiler_version(version_output: &str) -> String {
    version_output.lines().filter(|line| !line.starts_with("InstalledDir:")).collect::<Vec<_>>().join("\n")
}

/// Adds bytes with their length first, so two fields can't run into each other.
fn field(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The headers a C file includes with quotes, in the order written. 3dsrecomp writes each on a line of
/// its own (`#include "functions.h"`).
fn quoted_includes(text: &str) -> Vec<&str> {
    text.lines()
        .filter_map(|line| line.trim_start().strip_prefix("#include")?.trim().strip_prefix('"')?.strip_suffix('"'))
        .collect()
}

/// The objects kept from the last build of one game, in a folder of their own (files/code-cache/<title ID>).
pub(crate) struct ObjectCache {
    dir: PathBuf,
}

/// Which sources a build links from the cache and which it compiles.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Each source's key (as in sources), none for one that is never kept: the overrides, which are
    /// small and written by hand, and a file whose headers aren't all in the generated folder.
    pub keys: Vec<Option<String>>,
    /// The sources to compile; the others' objects are linked in from the cache already.
    pub compile: Vec<String>,
}

impl ObjectCache {
    pub(crate) fn open(dir: &Path) -> Result<ObjectCache, String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("The build cache folder {} can't be made: {e}", dir.display()))?;
        Ok(ObjectCache { dir: dir.to_owned() })
    }

    fn object(&self, key: &str) -> PathBuf {
        self.dir.join(key).with_extension(OBJECT_EXTENSION)
    }

    /// Keys every source (file names in generated, as 3dsrecomp lists them) and puts the kept object of
    /// each whose key is in the cache where the compiler would have written it (the source with ".o").
    pub(crate) fn plan(&self, generated: &Path, sources: &[String], toolchain: &str) -> Result<Plan, String> {
        let mut headers = HeaderHashes { dir: generated, known: HashMap::new() };
        let mut keys = Vec::with_capacity(sources.len());
        let mut compile = Vec::new();
        for source in sources {
            let key = source_key(&mut headers, generated, source, toolchain)?;
            let reused = match &key {
                Some(key) if self.object(key).is_file() => {
                    let to = generated.join(source).with_extension(OBJECT_EXTENSION);
                    link_or_copy(&self.object(key), &to).map_err(|e| format!("{}: {e}", to.display()))?;
                    true
                }
                _ => false,
            };
            if !reused {
                compile.push(source.clone());
            }
            keys.push(key);
        }
        Ok(Plan { keys, compile })
    }

    /// Keeps the object the compiler wrote for source (a file name in generated) under its key, unless
    /// one is kept already. Called as each object is written, so that a build that ends early (Android
    /// ending the app for memory, a stop) leaves the next one only the rest to compile.
    pub(crate) fn keep_object(&self, generated: &Path, source: &str, key: &str) -> Result<(), String> {
        if self.object(key).is_file() {
            return Ok(());
        }
        let from = generated.join(source).with_extension(OBJECT_EXTENSION);
        let partial = self.dir.join(format!("{key}{PARTIAL_SUFFIX}"));
        link_or_copy(&from, &partial)
            .and_then(|()| std::fs::rename(&partial, self.object(key)))
            .map_err(|e| format!("keeping {} in the build cache: {e}", from.display()))
    }

    /// After a build linked: keeps the object of every keyed source and deletes the kept objects this
    /// build did not use, so the cache holds one build's objects.
    pub(crate) fn keep(&self, generated: &Path, sources: &[String], keys: &[Option<String>]) -> Result<(), String> {
        let mut used = BTreeSet::new();
        for (source, key) in sources.iter().zip(keys) {
            let Some(key) = key else { continue };
            used.insert(self.object(key));
            self.keep_object(generated, source, key)?;
        }
        let entries = std::fs::read_dir(&self.dir).map_err(|e| format!("{}: {e}", self.dir.display()))?;
        for entry in entries {
            let path = entry.map_err(|e| format!("{}: {e}", self.dir.display()))?.path();
            if !used.contains(&path) {
                std::fs::remove_file(&path).map_err(|e| format!("removing {} from the build cache: {e}", path.display()))?;
            }
        }
        Ok(())
    }
}

/// A hard link (no copy) when the file system allows, else a copy. A file already at `to` is replaced.
fn link_or_copy(from: &Path, to: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(to) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    std::fs::hard_link(from, to).or_else(|_| std::fs::copy(from, to).map(drop))
}

/// Each header's own hash and the headers it includes, read once per build: functions.h is included by
/// hundreds of files.
struct HeaderHashes<'a> {
    dir: &'a Path,
    /// none for a header that isn't in the folder (an include the compiler finds elsewhere)
    known: HashMap<String, Option<([u8; 32], Vec<String>)>>,
}

impl HeaderHashes<'_> {
    fn get(&mut self, name: &str) -> Result<Option<&([u8; 32], Vec<String>)>, String> {
        if !self.known.contains_key(name) {
            let path = self.dir.join(name);
            let read = if path.is_file() {
                let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                let includes = quoted_includes(&text).into_iter().map(str::to_owned).collect();
                Some((Sha256::digest(text.as_bytes()).into(), includes))
            } else {
                None
            };
            self.known.insert(name.to_owned(), read);
        }
        Ok(self.known[name].as_ref())
    }
}

/// A source's key: the toolchain, the source's name and text, and every header it reaches through quoted
/// includes. None for a source under hand/ (the overrides) or one that includes a header the folder
/// doesn't have: what such a file compiles to can't be told from the folder, so it always compiles.
fn source_key(headers: &mut HeaderHashes, generated: &Path, source: &str, toolchain: &str) -> Result<Option<String>, String> {
    if source.contains('/') || source.contains('\\') {
        return Ok(None);
    }
    let path = generated.join(source);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hash = Sha256::new();
    field(&mut hash, toolchain.as_bytes());
    field(&mut hash, source.as_bytes());
    field(&mut hash, text.as_bytes());
    // every header reached, each once, hashed in name order
    let mut reached = BTreeSet::new();
    let mut pending: Vec<String> = quoted_includes(&text).into_iter().map(str::to_owned).collect();
    while let Some(name) = pending.pop() {
        if !reached.insert(name.clone()) {
            continue;
        }
        let Some((_, includes)) = headers.get(&name)? else { return Ok(None) };
        pending.extend(includes.iter().cloned());
    }
    for name in &reached {
        let (digest, _) = headers.get(name)?.expect("reached headers were all found");
        field(&mut hash, name.as_bytes());
        hash.update(digest);
    }
    Ok(Some(hex(&hash.finalize())))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOOLCHAIN: &str = "clang 21";

    /// A folder like 3dsrecomp's generated one: two C files, the headers they include, an override.
    fn generated(root: &Path) -> (PathBuf, Vec<String>) {
        let dir = root.join("generated");
        std::fs::create_dir_all(dir.join("hand")).unwrap();
        std::fs::write(dir.join("recomp.h"), "#include <stdint.h>\n").unwrap();
        std::fs::write(dir.join("functions.h"), "#include \"recomp.h\"\nuint32_t f_100(Context *ctx);\n").unwrap();
        std::fs::write(dir.join("m001_functions.h"), "uint32_t m001_f_10(Context *ctx);\n").unwrap();
        std::fs::write(dir.join("code_000.c"), "#include \"recomp.h\"\n#include \"functions.h\"\nint a;\n").unwrap();
        std::fs::write(dir.join("code_001.c"), "#include \"recomp.h\"\n#include \"m001_functions.h\"\nint b;\n").unwrap();
        std::fs::write(dir.join("hand/native60.c"), "#include \"recomp.h\"\nint c;\n").unwrap();
        let sources = ["code_000.c", "code_001.c", "hand/native60.c"].map(str::to_owned).to_vec();
        (dir, sources)
    }

    /// What the compiler would do: an object for each source to compile.
    fn compile(dir: &Path, plan: &Plan) {
        for source in &plan.compile {
            std::fs::write(dir.join(source).with_extension("o"), format!("object of {source}")).unwrap();
        }
    }

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("zakuro-code-cache-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// One build: plan, compile what it says, keep. Gives what it compiled.
    fn build(cache: &ObjectCache, dir: &Path, sources: &[String], toolchain: &str) -> Vec<String> {
        let plan = cache.plan(dir, sources, toolchain).unwrap();
        compile(dir, &plan);
        for source in sources {
            assert!(dir.join(source).with_extension("o").is_file(), "{source} has an object to link");
        }
        cache.keep(dir, sources, &plan.keys).unwrap();
        plan.compile
    }

    #[test]
    fn the_pinned_recompiler_is_the_one_cargo_builds() {
        let manifest = include_str!("../Cargo.toml");
        let line = manifest.lines().find(|line| line.starts_with("recomp3ds")).expect("Cargo.toml pins recomp3ds");
        assert!(line.contains(&format!("rev = \"{RECOMP_REV}\"")), "update RECOMP_REV to the pinned revision: {line}");
    }

    #[test]
    fn a_second_build_of_the_same_c_compiles_only_the_overrides() {
        let root = temp("same");
        let (dir, sources) = generated(&root);
        let cache = ObjectCache::open(&root.join("cache")).unwrap();
        assert_eq!(build(&cache, &dir, &sources, TOOLCHAIN), sources);
        for source in &sources {
            std::fs::remove_file(dir.join(source).with_extension("o")).unwrap();
        }
        assert_eq!(build(&cache, &dir, &sources, TOOLCHAIN), ["hand/native60.c"]);
        // the reused object is the one kept, not a new one
        assert_eq!(std::fs::read_to_string(dir.join("code_000.o")).unwrap(), "object of code_000.c");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_changed_source_header_or_toolchain_compiles_what_it_reaches() {
        let root = temp("changed");
        let (dir, sources) = generated(&root);
        let cache = ObjectCache::open(&root.join("cache")).unwrap();
        build(&cache, &dir, &sources, TOOLCHAIN);

        std::fs::write(dir.join("code_001.c"), "#include \"recomp.h\"\n#include \"m001_functions.h\"\nint b2;\n").unwrap();
        assert_eq!(build(&cache, &dir, &sources, TOOLCHAIN), ["code_001.c", "hand/native60.c"]);

        // functions.h is only in code_000's reach; recomp.h, through functions.h, is in both
        std::fs::write(dir.join("functions.h"), "#include \"recomp.h\"\nuint32_t f_104(Context *ctx);\n").unwrap();
        assert_eq!(build(&cache, &dir, &sources, TOOLCHAIN), ["code_000.c", "hand/native60.c"]);
        std::fs::write(dir.join("recomp.h"), "#include <stdint.h>\n#define X 1\n").unwrap();
        assert_eq!(build(&cache, &dir, &sources, TOOLCHAIN), sources);

        assert_eq!(build(&cache, &dir, &sources, "clang 22"), sources);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A build that ends after compiling one file (Android ending the app) leaves the next build only
    /// the rest to compile.
    #[test]
    fn a_build_cut_short_keeps_what_it_compiled() {
        let root = temp("cut");
        let (dir, sources) = generated(&root);
        let cache = ObjectCache::open(&root.join("cache")).unwrap();
        let plan = cache.plan(&dir, &sources, TOOLCHAIN).unwrap();
        std::fs::write(dir.join("code_001.o"), "object of code_001.c").unwrap();
        cache.keep_object(&dir, "code_001.c", plan.keys[1].as_deref().unwrap()).unwrap();
        // the next setup writes the C again, without objects
        std::fs::remove_file(dir.join("code_001.o")).unwrap();
        assert_eq!(build(&cache, &dir, &sources, TOOLCHAIN), ["code_000.c", "hand/native60.c"]);
        assert_eq!(std::fs::read_to_string(dir.join("code_001.o")).unwrap(), "object of code_001.c");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_cache_keeps_one_build_and_no_partial_object() {
        let root = temp("prune");
        let (dir, sources) = generated(&root);
        let cache = ObjectCache::open(&root.join("cache")).unwrap();
        build(&cache, &dir, &sources, TOOLCHAIN);
        std::fs::write(root.join("cache").join(format!("{}{PARTIAL_SUFFIX}", "0".repeat(64))), "cut short").unwrap();
        build(&cache, &dir, &sources, "clang 22");
        // two generated files kept (the override never is), nothing else
        let kept: Vec<_> = std::fs::read_dir(root.join("cache")).unwrap().map(|e| e.unwrap().path()).collect();
        assert_eq!(kept.len(), 2, "{kept:?}");
        assert!(kept.iter().all(|path| path.extension().is_some_and(|e| e == "o")), "{kept:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_missing_kept_object_or_unknown_header_compiles() {
        let root = temp("missing");
        let (dir, sources) = generated(&root);
        let cache = ObjectCache::open(&root.join("cache")).unwrap();
        let plan = cache.plan(&dir, &sources, TOOLCHAIN).unwrap();
        compile(&dir, &plan);
        cache.keep(&dir, &sources, &plan.keys).unwrap();
        std::fs::remove_file(cache.object(plan.keys[0].as_ref().unwrap())).unwrap();
        assert_eq!(build(&cache, &dir, &sources, TOOLCHAIN), ["code_000.c", "hand/native60.c"]);

        std::fs::write(dir.join("code_001.c"), "#include \"elsewhere.h\"\nint b;\n").unwrap();
        let plan = cache.plan(&dir, &sources, TOOLCHAIN).unwrap();
        assert_eq!(plan.keys[1], None);
        assert_eq!(plan.compile, ["code_001.c", "hand/native60.c"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_identity_follows_the_overrides_and_their_text() {
        let a = identity(&[("native60.c", "int a;".to_owned())], None, VIEWS);
        assert_eq!(a, identity(&[("native60.c", "int a;".to_owned())], None, VIEWS));
        assert_ne!(a, identity(&[("native60.c", "int b;".to_owned())], None, VIEWS));
        assert_ne!(a, identity(&[("other.c", "int a;".to_owned())], None, VIEWS));
        assert_ne!(a, identity(&[], None, VIEWS));
        // a title with no overrides still has one (the recompiler's)
        assert_eq!(identity(&[], None, VIEWS).len(), 64);
    }

    const VIEWS: recomp_abi::Memory = recomp_abi::Memory::Views;

    #[test]
    fn the_identity_follows_the_memory() {
        const UPDATE: u64 = 0x0004_000E_0011_C500;
        let tables = recomp_abi::Memory::PageTables;
        assert_ne!(identity(&[], None, VIEWS), identity(&[], None, tables));
        assert_ne!(identity(&[], Some((UPDATE, 7280)), VIEWS), identity(&[], Some((UPDATE, 7280)), tables));
        assert_eq!(identity(&[], None, tables), identity(&[], None, tables));
    }

    #[test]
    fn the_identity_follows_the_update() {
        const UPDATE: u64 = 0x0004_000E_0011_C500;
        let none = identity(&[], None, VIEWS);
        let v7280 = identity(&[], Some((UPDATE, 7280)), VIEWS);
        assert_ne!(none, v7280);
        assert_eq!(v7280, identity(&[], Some((UPDATE, 7280)), VIEWS));
        assert_ne!(v7280, identity(&[], Some((UPDATE, 6256)), VIEWS));
        assert_ne!(v7280, identity(&[], Some((0x0004_000E_0011_C400, 7280)), VIEWS));
    }

    #[test]
    fn each_title_gets_its_own_overrides() {
        // Gen 6 and 7 PokÃ©mon from oras-mods, Awakening from exalt-mods, a plain title none
        assert_eq!(override_sources(0x0004_0000_0005_5D00, None).unwrap(), oras_mods::overrides(0x0004_0000_0005_5D00));
        assert_eq!(override_sources(exalt_mods::USA, None).unwrap(), exalt_mods::overrides(exalt_mods::USA).unwrap());
        assert!(!override_sources(exalt_mods::USA, None).unwrap().is_empty());
        assert!(override_sources(0x0004_0000_000E_DF00, None).unwrap().is_empty());
    }

    #[test]
    fn an_updated_game_gets_only_overrides_made_for_its_update() {
        // the cartridge's are made at addresses an update moves
        let alpha_sapphire = 0x0004_0000_0011_C500;
        let cartridge = override_sources(alpha_sapphire, None).unwrap();
        let updated = override_sources(alpha_sapphire, Some(7)).unwrap();
        assert!(!updated.is_empty());
        assert_ne!(updated, cartridge);
        assert_eq!(updated, oras_mods::update_overrides(alpha_sapphire, 7));
        assert!(override_sources(alpha_sapphire, Some(6)).unwrap().is_empty());
        assert!(override_sources(exalt_mods::USA, Some(1)).unwrap().is_empty());
    }

    #[test]
    fn the_compiler_version_leaves_out_where_it_is_installed() {
        let one = "Android (13989888, +pgo, based on r563880c) clang version 21.0.0\nTarget: aarch64-unknown-linux-android30\nInstalledDir: /data/app/~~a/lib/arm64";
        let two = one.replace("~~a", "~~b");
        assert_eq!(compiler_version(one), compiler_version(&two));
        assert!(compiler_version(one).contains("21.0.0"));
    }
}
