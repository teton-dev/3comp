package io.github.zakuro.android;

import android.content.ContentResolver;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.os.StatFs;
import android.provider.OpenableColumns;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.Locale;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/**
 * EmblemDS's setup from the player's own files: a game as a decrypted .3ds/.cci/.cia
 * and, optionally, its DLC .cia. The files are copied into the app; the native side (crates/zakuro-android/src/setup.rs)
 * says which game it is, recompiles the game's code into title.so with the compiler the APK carries and, for
 * Awakening, builds the feet and Naga's Tear layers; then the game is installed (GameImport.installBuilt), with its
 * layers, and its cartridge art is read for the picker. Nothing of any game comes with the app.
 */
final class ExaltSetup {
    static { System.loadLibrary("zakuro_android"); }

    /** Takes over both descriptors (dlc: -1 for none). The title ID, product code and name, a line each, or why not. */
    private static native String nativeInspect(int rom, int dlc);
    private static native String nativeInspectUpdate(String rom, String update);
    /** [the cartridge release's remaster version, the installed update's title version or -1]; null: unreadable (logged). */
    private static native int[] nativeVersions(String rom, String update);
    private static native String nativeBuild(String rom, String work, String kit, String programs, String layers, String data, String cache, String update, boolean feet, boolean naga);
    private static native String nativeCodeIdentity(String id, String update);
    /** [stage, files done, of how many, thousandths of the C compiled by size] */
    private static native int[] nativeProgress();
    static native void nativeSetCancelled(boolean cancelled);

    static final String FEET = "Feet", NAGA = "Naga's Tear";
    /** about what setup needs besides the game and DLC: the C (~200 MB), objects, the layers and some room */
    private static final long WORK_BYTES = 1L << 30;
    /** about what a set-up game keeps besides its own files: title.so and the objects kept for its next build */
    private static final long CODE_BYTES = 400L << 20;
    /** The game's pipeline cache (ShaderPrecompile), always internal; a played game's grows to about 25 MB. */
    private static final long SHADER_BYTES = 32L << 20;

    /** A picked folder or archive (zip) of mods or HD textures, to add with the game. */
    static final class Extra {
        final Uri uri;
        final boolean zip;
        Extra(Uri uri, boolean zip) { this.uri = uri; this.zip = zip; }
    }

    /** What the player chose for a setup (SetupWizard). */
    static final class Request {
        Uri rom, dlc;
        /**
         * The game's update to install with it (a picked document, encrypted or decrypted), so its code is built once, from
         * the update; null: none chosen, so a game set up again keeps the update it has.
         */
        Uri update;
        final java.util.List<Extra> extras = new java.util.ArrayList<>();
        /** Switch Naga's Tear on (Awakening only; the other games have none of EmblemDS's Awakening mods). */
        boolean naga;
        /**
         * Keep the game's files on the microSD card (GameStorage): the game file and DLC are copied straight there, and
         * its other files follow once it is installed. A game set up again stays where it is.
         */
        boolean toCard;
        /** Precompile the game's shaders (ShaderPrecompile) once it is installed. */
        boolean shaders = true;
        /** Azahar's folder (a picked tree), searched for this game's save once it is installed (SaveTransfer.importAzahar); null: none. */
        Uri azahar;
        /** The key of the game being set up again (the file must be that game), or null to take whichever it is. */
        String expected;
        /** The ROM hack to set the file up as, chosen for a first setup (its key, EmblemGames.hacksOf), or null. */
        String hack;

        /** The ROM hack this sets up, first or again, or null for a game as it is. */
        String hackKey() { return hack != null ? hack : expected != null && GameKey.hack(expected) ? expected : null; }
    }

    /** What a setup takes, in bytes: what the game keeps once it is set up, and what must be free on each storage for it. */
    static final class Space {
        final long kept, internal, card;

        /**
         * files: the game and its DLC; update and extras as picked (an archive's pictures barely compress). The update's
         * copy and its decrypted file stay internal, as its installed copy does. The free space asked for leaves room for
         * the build and for what is installed later.
         */
        Space(long files, long update, long extras, boolean toCard) {
            kept = files + update + extras + CODE_BYTES + SHADER_BYTES;
            internal = (toCard ? 0 : files + extras) + 2 * update + WORK_BYTES + SHADER_BYTES;
            card = toCard ? files + extras + GameImport.margin(files + extras) : 0;
        }

        static Space of(Context c, Request r) {
            long extras = 0;
            for (Extra e : r.extras) extras += known(c, e.uri);
            return new Space(known(c, r.rom) + known(c, r.dlc), known(c, r.update), extras, r.toCard);
        }

        private static long known(Context c, Uri uri) {
            if (uri == null) return 0;
            return "file".equals(uri.getScheme()) ? new File(uri.getPath()).length() : Math.max(0, size(c, uri));
        }

        /** Why the setup doesn't fit, or null when it does. */
        String problem(Context c) {
            long free = GameStorage.internalFree(c), cardFree = GameStorage.cardFree(c);
            if (free < internal) return String.format(Locale.ROOT, "Setup needs about %.1f GB free on internal storage; this device has %.1f GB.", internal / 1e9, free / 1e9);
            if (card > 0 && cardFree < card) return String.format(Locale.ROOT, "The game needs about %.1f GB free on the microSD card; it has %.1f GB.", card / 1e9, cardFree / 1e9);
            return null;
        }
    }

    /**
     * Which game the player's file is, read where it is, and that the DLC (or null) is that game's. Blocking: a worker
     * thread. Fails with why the files can't be used.
     */
    static EmblemGames.Entry identify(Context c, Uri rom, Uri dlc) throws IOException {
        int game = descriptor(c, rom, "game"), more = -1;
        if (dlc != null) {
            try { more = descriptor(c, dlc, "DLC"); }
            catch (IOException e) { android.os.ParcelFileDescriptor.adoptFd(game).close(); throw e; }
        }
        String answer = nativeInspect(game, more);
        String[] lines = answer == null ? new String[0] : answer.split("\n", -1);
        if (lines.length != 3 || !lines[0].matches("[0-9A-F]{16}")) throw new IOException(answer == null ? "The game file can't be checked." : answer);
        return EmblemGames.identified(lines[0], lines[1], Compat.name(c, lines[0], lines[2]));
    }

    /** An open descriptor of the file, for the native side to own. */
    private static int descriptor(Context c, Uri uri, String what) throws IOException { return open(c, uri, what).detachFd(); }

    /** The file opened, when it is on this device whole. */
    static android.os.ParcelFileDescriptor open(Context c, Uri uri, String what) throws IOException {
        try {
            android.os.ParcelFileDescriptor file = c.getContentResolver().openFileDescriptor(uri, "r");
            if (file == null) throw new IOException("The " + what + " file can't be opened.");
            if (file.getStatSize() < 0) { file.close(); throw new IOException("The " + what + " file can't be read where it is. Copy it to this device first."); }
            return file;
        } catch (SecurityException | java.io.FileNotFoundException e) {
            throw new IOException("The " + what + " file can't be opened. Choose it again.", e);
        }
    }

    interface Ui {
        void say(String text);
        /** The same, with how much of the step text names is done, 0 to 1. */
        default void say(String text, double fraction) { say(text); }
        /** The player pressed Stop for this job (checked between steps that can be stopped). */
        default boolean cancelled() { return false; }
        /** The installed version is active, even if a later step fails. */
        default void activated(String id) { }
    }

    private ExaltSetup() { }

    static final String BUSY = "Another setup or rebuild is running. Wait for it to finish, then try again.";

    /**
     * The one setup or rebuild this process runs at a time, in work folders of its own: files/setup/job-*, and for a
     * game file going to a microSD card, its .setup/job-*. begin refuses a second job, so whatever is in those folders
     * when one begins is left from a job the app was closed in, and goes. Only the app's main process sets games up.
     * Apart from ExaltSetup (no native library) so the host's tests can check it.
     */
    static final class Workspace {
        private static boolean running; // guarded by Workspace.class
        /** the job's folder in the app's files */
        final File dir;
        private File cardDir;

        private Workspace(File dir) { this.dir = dir; }

        static Workspace begin(File root) throws IOException {
            synchronized (Workspace.class) {
                if (running) throw new IOException(BUSY);
                running = true;
            }
            try { return new Workspace(fresh(root)); }
            catch (IOException | RuntimeException e) { synchronized (Workspace.class) { running = false; } throw e; }
        }

        /** The job's folder under root on the microSD card, made once. */
        File onCard(File root) throws IOException {
            if (cardDir == null) cardDir = fresh(root);
            return cardDir;
        }

        private static File fresh(File root) throws IOException {
            GameImport.mkdir(root);
            File[] left = root.listFiles();
            if (left != null) for (File f : left) GameImport.remove(f);
            return Files.createTempDirectory(root.toPath(), "job-").toFile();
        }

        /** Deletes the job's folders; another job can begin. */
        void end() {
            GameImport.remove(dir);
            if (cardDir != null) GameImport.remove(cardDir);
            synchronized (Workspace.class) { running = false; }
        }
    }

    static String displayName(Context c, Uri uri) {
        try (Cursor cursor = c.getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (cursor != null && cursor.moveToFirst()) return cursor.getString(0);
        } catch (Exception ignored) { }
        return uri.getLastPathSegment();
    }

    static long size(Context c, Uri uri) {
        try (Cursor cursor = c.getContentResolver().query(uri, new String[]{OpenableColumns.SIZE}, null, null, null)) {
            if (cursor != null && cursor.moveToFirst() && !cursor.isNull(0)) return cursor.getLong(0);
        } catch (Exception ignored) { }
        return -1;
    }

    static void copy(Context c, Uri from, File to, String what, Ui ui) throws IOException {
        long total = size(c, from), done = 0, shown = 0;
        ContentResolver r = c.getContentResolver();
        try (InputStream in = r.openInputStream(from); OutputStream out = new FileOutputStream(to)) {
            if (in == null) throw new IOException("The " + what + " can't be read.");
            byte[] buffer = new byte[1 << 20];
            for (int n; (n = in.read(buffer)) > 0; ) {
                if (ui.cancelled()) throw new IOException("Stopped.");
                out.write(buffer, 0, n);
                done += n;
                long now = System.currentTimeMillis();
                if (now - shown > 250) {
                    shown = now;
                    String text = String.format(Locale.ROOT, "Copying the %s… %d%s", what, total > 0 ? done * 100 / total : done >> 20, total > 0 ? "%" : " MB");
                    if (total > 0) ui.say(text, (double) done / total); else ui.say(text);
                }
            }
        } catch (IOException e) {
            if (GameImport.outOfSpace(e)) throw new IOException("The device ran out of space while copying the " + what + ".");
            if (GameStorage.tooLarge(e)) throw new IOException(GameStorage.TOO_LARGE);
            throw e;
        }
    }

    /** The compiler's headers and runtime (assets/clang-kit.zip), unpacked once per app version. */
    static File kit(Context c, Ui ui) throws Exception {
        File kit = new File(c.getFilesDir(), "clang-kit"), stamp = new File(kit, ".version");
        android.content.pm.PackageInfo info = c.getPackageManager().getPackageInfo(c.getPackageName(), 0);
        String version = info.getLongVersionCode() + "/" + info.lastUpdateTime;
        if (stamp.isFile() && version.equals(new String(Files.readAllBytes(stamp.toPath())))) return kit;
        ui.say("Unpacking the compiler…");
        GameImport.remove(kit);
        GameImport.mkdir(kit);
        String root = kit.getCanonicalPath() + File.separator;
        try (ZipInputStream zip = new ZipInputStream(c.getAssets().open("clang-kit.zip"))) {
            byte[] buffer = new byte[1 << 16];
            for (ZipEntry e; (e = zip.getNextEntry()) != null; ) {
                File out = new File(kit, e.getName()).getCanonicalFile();
                if (!out.getPath().startsWith(root)) throw new IOException("Bad compiler kit");
                if (e.isDirectory()) { GameImport.mkdir(out); continue; }
                GameImport.mkdir(out.getParentFile());
                try (OutputStream o = new FileOutputStream(out)) { for (int n; (n = zip.read(buffer)) > 0; ) o.write(buffer, 0, n); }
            }
        }
        Files.write(stamp.toPath(), version.getBytes());
        return kit;
    }

    /** nativeProgress's stage while the game's code is compiled. */
    private static final int COMPILING = 4;

    private static String stage(int[] p) {
        switch (p[0]) {
            case 1: return p[2] > 0 ? String.format(Locale.ROOT, "Building the feet… %d of %d models", p[1], p[2]) : "Building the feet…";
            case 2: return "Building Naga's Tear…";
            case 3: return "Writing the game's code as C… (about a minute)";
            case COMPILING: return String.format(Locale.ROOT, "Compiling the game's code for this device… %d of %d files", p[1], p[2]);
            case 5: return "Linking the game's code…";
            default: return null;
        }
    }

    /**
     * Builds the game's code from game into setup/work/title.so for the mods switched on (their code patches and
     * modules are staged in a folder of the build's own, so the game's live one is left alone), and the feet and Naga's
     * Tear layers into setup/layers when asked, from the decrypted update when there is one (null: none). Gives the
     * folder of the layers.
     */
    private static File build(Context c, String id, File game, File setup, File update, boolean feet, boolean naga, Ui ui) throws Exception {
        Exalt.requireHack(c, id);
        File kit = kit(c, ui);
        if (ui.cancelled()) throw new IOException("Stopped.");
        File work = new File(setup, "work"), layers = new File(setup, "layers"), data = new File(setup, "data");
        GameImport.mkdir(work); GameImport.mkdir(layers);
        File mods = GameImport.modsDir(setup, id);
        GameImport.mkdir(mods);
        Exalt.stage(Exalt.layers(c, id), Exalt.list(c, id), mods, true);

        // progress from the native side while it builds
        String[] error = {null};
        Thread builder = new Thread(() -> error[0] = nativeBuild(game.getAbsolutePath(), work.getAbsolutePath(), kit.getAbsolutePath(),
                c.getApplicationInfo().nativeLibraryDir, layers.getAbsolutePath(), data.getAbsolutePath(), codeCache(c, id).getAbsolutePath(),
                update == null ? "" : update.getAbsolutePath(), feet, naga), "exalt-setup-build");
        long started = System.currentTimeMillis();
        builder.start();
        while (builder.isAlive()) {
            builder.join(500);
            int[] progress = nativeProgress();
            String text = stage(progress);
            long minutes = (System.currentTimeMillis() - started) / 60000;
            if (text == null) continue;
            text += minutes > 0 ? "\n" + minutes + " min so far" : "";
            if (progress[0] == COMPILING) ui.say(text, progress[3] / 1000.0); else ui.say(text);
        }
        if (error[0] != null) throw new IOException(error[0]);
        if (ui.cancelled()) throw new IOException("Stopped.");
        return layers;
    }

    /**
     * Records what the installed library was built from before applying the mods to the new game folder.
     */
    private static void recordBuild(Context c, String id) throws Exception {
        Exalt.markCodeBuilt(c, id);
        File builtFrom = builtFrom(c, id), partial = new File(builtFrom.getPath() + ".partial");
        Files.write(partial.toPath(), codeIdentity(c, id).getBytes(StandardCharsets.US_ASCII));
        Files.move(partial.toPath(), builtFrom.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
    }

    /**
     * Where the objects of the game's last build are kept (setup.rs, code_cache.rs), so the next one, after an app
     * update or for new mods, compiles only what changed: internal storage, apart from setup's job folders, which
     * each job empties.
     */
    static File codeCache(Context c, String id) { return new File(c.getFilesDir(), "code-cache/" + id); }

    /** Why a game whose code is outdated (codeOutdated) doesn't start. */
    static final String OUTDATED = "3comp was updated, so this game's code has to be updated to match before it plays. "
            + "On the game's page, choose Update the game's code: it reuses the code built before, so it takes a few minutes, not a full setup.";

    /** A start refused because the game's code doesn't match this app (codeOutdated): the picker offers the update. */
    static final class CodeOutdated extends IOException {
        CodeOutdated() { super(OUTDATED); }
    }

    /** Beside the installed title.so: what this app compiled into it (code_cache::identity). */
    private static final String BUILT_FROM = "code/built-from";

    /**
     * What this app compiles into the title: the recompiler, the overrides it carries for it and the update installed
     * (installedUpdate), as 64 hex digits. So code built without the update installed now, or with another, is outdated.
     */
    static String codeIdentity(Context c, String id) throws IOException {
        File update = installedUpdate(c, id);
        String identity = nativeCodeIdentity(GameKey.programId(id), update == null ? "" : update.getAbsolutePath());
        if (identity == null || !identity.matches("[0-9a-f]{64}"))
            throw new IOException("Can't tell whether the game's code matches this version of 3comp: " + identity);
        return identity;
    }

    /**
     * Whether the installed game's code was built by an app with other overrides or another recompiler. Such a game
     * doesn't start (GameLaunch) until its code is updated (rebuild), so code from before an update never runs as if
     * it were this version's. A game set up before builds recorded this is not outdated but unrecorded, unless it has
     * an update installed: an install stopped during its rebuild leaves the update beside the cartridge code, which
     * crashes with it.
     */
    static boolean codeOutdated(Context c, String id) throws IOException {
        File builtFrom = builtFrom(c, id);
        if (!builtFrom.isFile()) return installedUpdate(c, id) != null || abiRetired(c, id);
        return !codeIdentity(c, id).equals(new String(Files.readAllBytes(builtFrom.toPath()), StandardCharsets.US_ASCII));
    }

    /**
     * Where a game's decrypted update is kept, in its data folder (which a rebuild, a new setup and a move to or from a
     * microSD card carry along); the runtime attaches it (runtime.rs INSTALLED_UPDATE).
     */
    static final String INSTALLED_UPDATE = "update/update.cia";

    /**
     * The game's installed update, or null when it has none or isn't set up. By the version's pointer, so a game whose
     * files are damaged is set up again with its update.
     */
    static File installedUpdate(Context c, String id) throws IOException {
        if (!EmblemGames.installed(c).contains(id)) return null;
        File update = updateFile(GameImport.pointed(c, id));
        return update.isFile() ? update : null;
    }

    /**
     * The game's version, for the picker: "Update v1.4.0" (a title version: 6 bits major, 6 minor, 4 micro), else
     * "Cartridge release" or "Cartridge revision 3". Null when the files can't be read (logged). Reads the game's file:
     * not on the UI thread.
     */
    static String versionLabel(Context c, String id) throws IOException {
        File rom = new File(GameImport.active(c, id), "game/game.3ds");
        File update = installedUpdate(c, id);
        int[] v = nativeVersions(rom.getAbsolutePath(), update == null ? "" : update.getAbsolutePath());
        if (v == null) return null;
        if (v[1] >= 0) return "Update v" + (v[1] >> 10) + "." + ((v[1] >> 4) & 0x3F) + "." + (v[1] & 0xF);
        return v[0] == 0 ? "Cartridge release" : "Cartridge revision " + v[0];
    }

    private static File updateFile(File version) { return new File(version, "data/" + INSTALLED_UPDATE); }

    /** The title ID of the update of game id: the update's high half, the game's low half (setup_game.rs check_update). */
    static String updateId(String id) { return "0004000E" + GameKey.programId(id).substring(8); }

    /**
     * Puts game id's update from source into staged, decrypted (UpdateDecrypt) unless it is already, after checking it
     * is that game's own update for rom (setup_game.rs check_update).
     */
    private static void stageUpdate(Context c, String id, File rom, File source, File staged, Ui ui) throws Exception {
        // a ROM hack's code patches are made for the game as it was released, but for those made for an update
        int required = EmblemGames.requiredUpdate(EmblemGames.entry(id));
        if (GameKey.hack(id) && required == 0) throw new IOException("A ROM hack is set up without a game update: it is made from the game as it was released.");
        Files.deleteIfExists(staged.toPath());
        ui.say("Checking the update…");
        // one that is decrypted already is taken as it is
        String answer = nativeInspectUpdate(rom.getAbsolutePath(), source.getAbsolutePath());
        if (updateId(id).equals(answer)) Files.copy(source.toPath(), staged.toPath());
        else {
            long free = new StatFs(c.getCacheDir().getAbsolutePath()).getAvailableBytes(), need = UpdateDecrypt.WORK_FACTOR * source.length();
            if (free < need) throw new IOException(String.format(Locale.ROOT, "Decrypting the update needs about %.1f GB free; this device has %.1f GB.", need / 1e9, free / 1e9));
            UpdateDecrypt.decrypt(c, source, staged, answer == null ? "The update file can't be checked." : answer, ui);
            answer = nativeInspectUpdate(rom.getAbsolutePath(), staged.getAbsolutePath());
            if (!updateId(id).equals(answer)) throw new IOException(answer == null ? "The decrypted update can't be checked." : answer);
        }
        if (required != 0) {
            int[] v = nativeVersions(rom.getAbsolutePath(), staged.getAbsolutePath());
            if (v == null || v[2] != required) throw new IOException(EmblemGames.needsUpdate(EmblemGames.entry(id)) + " This file is another version of the update. Nothing was changed.");
        }
        if (ui.cancelled()) throw new IOException("Stopped.");
    }

    /**
     * Installs the update the player picked (encrypted or decrypted: stageUpdate) and builds the game's code from it and
     * the game's own installed file, so the game file isn't needed again. The game gets the overrides (native 60 fps and
     * the rest) ported to that update's code, or none for an update they weren't made for (code_cache.rs). Blocking: a
     * worker thread.
     */
    static void installUpdate(Context c, String id, Uri update, Ui ui) throws Exception {
        File rom = new File(GameImport.active(c, id), "game/game.3ds");
        File target = updateFile(GameImport.active(c, id)), staged = new File(target.getPath() + ".new");
        // stageUpdate reads a file, so the picked document is copied first: into the cache, as decrypting works there,
        // and not into the game's data folder, which moves into each new version of the game
        File copied = new File(c.getCacheDir(), "update-source.cia");
        GameImport.mkdir(target.getParentFile());
        try {
            copy(c, update, copied, "update", ui);
            stageUpdate(c, id, rom, copied, staged, ui);
            // not needed for the build, which needs the space
            Files.delete(copied.toPath());
            swapUpdate(c, id, staged, ui);
        } finally {
            Files.deleteIfExists(copied.toPath());
            Files.deleteIfExists(staged.toPath());
        }
    }

    /** Takes the game's update out and builds its code from the cartridge release again (with its overrides). Blocking. */
    static void removeUpdate(Context c, String id, Ui ui) throws Exception {
        if (installedUpdate(c, id) == null) throw new IOException("This game has no update installed.");
        if (EmblemGames.requiredUpdate(EmblemGames.entry(id)) != 0) throw new IOException(EmblemGames.needsUpdate(EmblemGames.entry(id)) + " Install another copy of it instead.");
        swapUpdate(c, id, null, ui);
    }

    /**
     * Puts replacement (null: none) in place of the game's installed update and rebuilds its code with it. The update it
     * replaces is kept until the new code is installed and put back if the rebuild fails before that, so the game is
     * never left with code built from one update and running with another: and if it were, its code would be outdated
     * (codeIdentity) and not start.
     */
    private static void swapUpdate(Context c, String id, File replacement, Ui ui) throws Exception {
        File version = GameImport.active(c, id), target = updateFile(version), previous = new File(target.getPath() + ".previous");
        Files.deleteIfExists(previous.toPath());
        if (target.isFile()) Files.move(target.toPath(), previous.toPath(), StandardCopyOption.ATOMIC_MOVE);
        boolean rebuilt = false;
        try {
            if (replacement != null) Files.move(replacement.toPath(), target.toPath(), StandardCopyOption.ATOMIC_MOVE);
            rebuild(c, id, ui);
            rebuilt = true;
        } finally {
            if (!rebuilt && GameImport.pointed(c, id).equals(version)) {
                // nothing was installed: the game gets back the update it had
                Files.deleteIfExists(target.toPath());
                if (previous.isFile()) Files.move(previous.toPath(), target.toPath(), StandardCopyOption.ATOMIC_MOVE);
            }
        }
        // installed: the replaced update came along with the data folder (GameImport.moveData)
        Files.deleteIfExists(new File(updateFile(GameImport.pointed(c, id)).getPath() + ".previous").toPath());
    }

    /**
     * Whether the installed game's code was built before builds recorded what they were made from, so whether it
     * matches this version can't be told. Owner's choice (2026-12-10): such a game still plays, and its page warns
     * and offers the update.
     */
    static boolean codeUnrecorded(Context c, String id) throws IOException { return !builtFrom(c, id).isFile(); }

    /**
     * Whether the installed title.so uses an ABI this app no longer runs: code set up before builds were recorded
     * (codeUnrecorded) may predate fast memory (ABI 9), and the runtime would refuse it at start.
     */
    private static boolean abiRetired(Context c, String id) throws IOException {
        File code = new File(GameImport.active(c, id), "code/title.so");
        if (!code.isFile()) return false;
        try (java.nio.channels.FileChannel file = java.nio.channels.FileChannel.open(code.toPath(), java.nio.file.StandardOpenOption.READ)) {
            int abi = NativeLibrary.inspect(file).abi;
            return abi < NativeLibrary.OLDEST_ABI || abi > NativeLibrary.ABI;
        }
    }

    private static File builtFrom(Context c, String id) throws IOException { return new File(GameImport.active(c, id), BUILT_FROM); }

    /**
     * Builds the game's code again from the mods switched on now (Exalt.codePending says when that is due) and its
     * installed update, keeping the game, its DLC, update, saves and settings. Awakening's Naga's Tear layer is made
     * again with it, on or off as it was: the code draws the clock from the layer's icon sheet, where this app's layer
     * has it. Blocking: a worker thread.
     */
    static void rebuild(Context c, String id, Ui ui) throws Exception {
        Workspace job = Workspace.begin(new File(c.getFilesDir(), "setup"));
        File setup = job.dir;
        boolean installing = false, wasUnfinished = false;
        boolean installed = false;
        try {
            File version = GameImport.active(c, id);
            File rom = new File(version, "game/game.3ds"), dlc = new File(version, "dlc/dlc.cia");
            if (!rom.isFile()) throw new IOException("The game's file is missing. Set the game up again.");
            // the installed game's own files go into the new version: on internal storage a link (nothing is copied,
            // unless the device refuses links: then a copy, so free space is checked after it);
            // on a microSD card they stay where they are and the new version links them
            File card = GameStorage.cardFolder(version);
            File romFile, dlcFile;
            if (card != null) {
                romFile = rom.getCanonicalFile();
                dlcFile = dlc.isFile() ? dlc.getCanonicalFile() : null;
            } else {
                romFile = new File(setup, "game.3ds");
                dlcFile = dlc.isFile() ? new File(setup, "dlc.cia") : null;
                link(rom, romFile);
                if (dlcFile != null) link(dlc, dlcFile);
            }
            long free = new StatFs(c.getFilesDir().getAbsolutePath()).getAvailableBytes();
            if (free < WORK_BYTES) throw new IOException(String.format(Locale.ROOT, "Rebuilding needs about %.1f GB free; this device has %.1f GB.", WORK_BYTES / 1e9, free / 1e9));
            ui.say("Checking the mods…");
            Exalt.Layer naga = EmblemGames.entry(id).awakeningMods ? Exalt.naga(c, id) : null;
            File built = build(c, id, romFile, setup, installedUpdate(c, id), false, naga != null, ui);
            ui.say("Installing…");
            wasUnfinished = EmblemGames.setupUnfinished(c, id);
            EmblemGames.setSetupUnfinished(c, id, true);
            installing = true;
            GameImport.installBuilt(c, id, EmblemGames.entry(id).name, romFile, new File(setup, "work/title.so"), dlcFile, card);
            installed = true;
            if (naga != null) putLayer(Exalt.layers(c, id), built, naga.name, NAGA);
            recordBuild(c, id);
            EmblemGames.setSetupUnfinished(c, id, false);
            Exalt.apply(c, id, true);
        } finally {
            // failed before the new version was active: the game is as it was
            if (installing && !installed) EmblemGames.setSetupUnfinished(c, id, wasUnfinished);
            job.end();
        }
    }

    /** Puts the layer name that build made into the game's layers, in place of its layer old. */
    static void putLayer(File home, File built, String old, String name) throws IOException {
        GameImport.remove(new File(home, old));
        File layer = new File(built, name);
        // the layers of a game kept on a microSD card are there (home links to them): copied, as a move can't cross
        if (Files.isSymbolicLink(home.toPath())) GameImport.copyTree(layer, new File(home, name));
        else Files.move(layer.toPath(), new File(home, name).toPath());
    }

    private static void link(File from, File to) throws IOException {
        try { Files.createLink(to.toPath(), from.toPath()); }
        catch (IOException | UnsupportedOperationException e) { Files.copy(from.toPath(), to.toPath()); }
    }

    /** A finished setup: the game's title ID, and what the player should know about the extras, a line each. */
    static final class Result {
        final String id;
        final java.util.List<String> notes = new java.util.ArrayList<>();
        Result(String id) { this.id = id; }
    }

    /** Sets up the game the request's file is. Blocking: a worker thread. */
    static Result run(Context c, Request r, Ui ui) throws Exception {
        Uri rom = r.rom, dlc = r.dlc, update = r.update;
        File cardGames = r.toCard ? GameStorage.card(c) : null;
        if (r.toCard && cardGames == null) throw new IOException(GameStorage.NO_CARD);
        Workspace job = Workspace.begin(new File(c.getFilesDir(), "setup"));
        File setup = job.dir;
        // the game file's copy, beside where it goes on the card (the card's own volume), or in setup
        File cardSetup = null;
        String id = null;
        boolean installing = false, wasUnfinished = false;
        boolean installed = false;
        try {
            String noRoom = Space.of(c, r).problem(c);
            if (noRoom != null) throw new IOException(noRoom);
            if (cardGames != null) cardSetup = job.onCard(new File(cardGames, ".setup"));
            File from = cardSetup != null ? cardSetup : setup;
            File romFile = new File(from, "game.3ds"), dlcFile = dlc == null ? null : new File(from, "dlc.cia");
            copy(c, rom, romFile, "game", ui);
            if (dlc != null) copy(c, dlc, dlcFile, "DLC", ui);
            if (ui.cancelled()) throw new IOException("Stopped.");
            ui.say("Checking the game…");
            EmblemGames.Entry game = identify(c, Uri.fromFile(romFile), dlcFile == null ? null : Uri.fromFile(dlcFile));
            EmblemGames.checkSetup(game, r.expected);
            game = EmblemGames.setUpAs(game, r.hackKey());
            EmblemGames.register(c, game);
            id = game.id;
            boolean awakening = game.awakeningMods, first = !EmblemGames.installed(c).contains(id);
            ui.say("This is " + game.name + ".");
            // set up again: the game stays where its files are now
            File card = null;
            if (!first) {
                File current = GameStorage.cardFolder(GameImport.pointed(c, id));
                if (current != null && !current.isDirectory()) throw new IOException(GameStorage.CARD_OUT);
                if (current != null) card = current;
                else if (cardSetup != null) throw new IOException(game.name + " is set up on internal storage. Set it up there again, or move it to the microSD card from the game list.");
            } else if (cardSetup != null) card = new File(cardGames, id);
            if (card != null && cardSetup == null) throw new IOException(game.name + " is kept on the microSD card. Set it up again with the card chosen.");
            if (update == null && EmblemGames.requiredUpdate(game) != 0 && installedUpdate(c, id) == null)
                throw new IOException(EmblemGames.needsUpdate(game) + " Choose it in the Game update step. Nothing was changed.");
            File staged = null;
            if (update != null) {
                staged = new File(setup, "update.cia");
                // the picked document is copied into setup first
                File copied = new File(setup, "update-source.cia");
                copy(c, update, copied, "update", ui);
                stageUpdate(c, id, romFile, copied, staged, ui);
                // not needed for the build
                Files.delete(copied.toPath());
            }
            // the mods go in before the build, so their code is part of it; the rest once the game is installed
            if (first) GameImport.remove(Exalt.layers(c, id)); // left from a setup that didn't finish
            java.util.List<Extra> later = new java.util.ArrayList<>();
            Result result = new Result(id);
            for (Extra e : r.extras) if (!addMod(c, id, e, ui, result)) later.add(e);
            File built = build(c, id, romFile, setup, staged != null ? staged : installedUpdate(c, id), awakening, awakening && r.naga, ui);
            ui.say("Installing…");
            wasUnfinished = EmblemGames.setupUnfinished(c, id);
            EmblemGames.setSetupUnfinished(c, id, true);
            installing = true;
            GameImport.installBuilt(c, id, game.name, romFile, new File(setup, "work/title.so"), dlcFile, card);
            installed = true;
            ui.activated(id);
            if (staged != null) {
                // replaces one the game set up again had (GameImport.moveData carried it over); setup is still unfinished
                // until the build is recorded with it, so the game can't start in between
                File target = updateFile(GameImport.active(c, id));
                GameImport.mkdir(target.getParentFile());
                Files.move(staged.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            }
            if (awakening) {
                // the layers: the feet on, Naga's Tear as chosen
                File home = Exalt.layers(c, id);
                GameImport.mkdir(home);
                for (Exalt.Layer l : Exalt.list(c, id)) if (l.feet() || l.naga()) Exalt.delete(c, id, l.name);
                for (String name : new String[]{FEET, NAGA}) if (new File(built, name).isDirectory()) putLayer(home, built, name, name);
                Exalt.setOn(c, id, FEET, true);
                Exalt.setOn(c, id, NAGA, r.naga);
            }
            Exalt.firstSetup(c, id);
            EmblemGames.setLaunchFailed(c, id, false);
            EmblemGames.setCurrent(c, id);
            if (card != null) {
                // The ROM and DLC are already on the card. Keep Play gated until their mods and layers are there too.
                ui.say("Moving the game's other files to the microSD card…");
                File move = new File(GameImport.active(c, id), GameStorage.MOVING_RECORD);
                try { GameStorage.move(c, id, true, null); }
                catch (Exception e) {
                    String problem = move.isFile()
                            ? "The move to microSD was interrupted after copying the files; storage recovery can finish it."
                            : "The game file is on microSD, but its remaining files could not be moved there.";
                    throw new IOException(problem + " " + e.getMessage(), e);
                }
            }
            recordBuild(c, id);
            EmblemGames.setSetupUnfinished(c, id, false);
            Exalt.apply(c, id, true);
            for (Extra e : later) addPictures(c, id, e, ui, result);
            if (r.azahar != null) importSaves(c, id, r.azahar, ui, result);
            readArt(c, id, ui, result);
            MiiAssets.fromInstalled(c); // before its first start, which Play here goes straight to
            return result;
        } finally {
            job.end();
            // failed before the new version was active: the game is as it was
            if (installing && !installed) EmblemGames.setSetupUnfinished(c, id, wasUnfinished);
            // a first setup that failed after its game file went to the card: that copy goes too
            if (!installed && id != null && cardGames != null && !EmblemGames.installed(c).contains(id)) GameImport.remove(new File(cardGames, id));
        }
    }

    private static GameImport.Progress importing(String name, Ui ui) {
        return (bytes, files, file) -> ui.say(String.format(Locale.ROOT, "Adding %s… %.1f MB, %d files", name, bytes / 1048576.0, files));
    }

    /** Adds a picked mod to the game's layers; false for a texture pack, HD movies or loose files, which need the installed game. */
    private static boolean addMod(Context c, String id, Extra extra, Ui ui, Result result) throws Exception {
        if (ui.cancelled()) throw new IOException("Stopped.");
        String name = extraName(c, extra);
        ui.say("Checking " + name + "…");
        try (Exalt.Picked picked = Exalt.pick(c, id, extra.uri, extra.zip, true, importing(name, ui))) {
            if (picked.later) return false;
            // the first line says what came in; the rest is about adding a mod to a game already built
            result.notes.add(picked.done.split("\n", 2)[0]);
            return true;
        } catch (Exception e) {
            // before the long build, so the player can take it out or choose another
            throw new IOException(name + " can't be added: " + e.getMessage(), e);
        }
    }

    /**
     * Adds a picked texture pack or HD movies to the game just installed; the last pack picked wins where two draw the
     * same texture. The game is set up whether or not this works, so a failure is a note.
     */
    private static void addPictures(Context c, String id, Extra extra, Ui ui, Result result) {
        String name = extraName(c, extra);
        ui.say("Adding " + name + "…");
        try (Exalt.Picked picked = Exalt.pick(c, id, extra.uri, extra.zip, importing(name, ui))) {
            result.notes.add(picked.pack == null ? picked.done : GameImport.addTextures(c, picked.pack, true, importing(name, ui)));
            ModImport.showTextures(c, id);
        } catch (Exception e) {
            android.util.Log.w("EmblemDS", "Adding " + extra.uri + " to " + id, e);
            result.notes.add(name + " was not added: " + e.getMessage() + " Add it from the game's Mods page.");
        }
    }

    /** The game's pictures for the picker: its cart's label and banner, its logo and its details. */
    /** The game is set up whatever happens here: a save not found or not read is a note, and can be imported later. */
    private static void importSaves(Context c, String id, Uri azahar, Ui ui, Result result) {
        ui.say("Importing your Azahar save…");
        try { result.notes.add(SaveTransfer.importAzahar(c, id, azahar)); }
        catch (IOException e) {
            android.util.Log.w("EmblemDS", "Azahar saves for " + id, e);
            result.notes.add("Azahar saves not imported: " + e.getMessage() + " Import them later from the game's Options.");
        }
    }

    private static void readArt(Context c, String id, Ui ui, Result result) {
        ui.say("Reading the game's pictures for the game list…");
        CartArt.refresh(c, id);
        // the title logo is known for few games (Backdrop says none for the rest), so only the cart's picture is reported
        Backdrop.refresh(c, id);
        if (!CartArt.extracted(c, id)) result.notes.add("The game's picture could not be read, so the game list shows a blank cart for it.");
    }

    /** What a picked folder or archive is called. */
    static String extraName(Context c, Extra extra) {
        if (extra.zip) return displayName(c, extra.uri);
        // a tree's document ID ends in its path ("primary:Mods/Pack")
        String path = android.provider.DocumentsContract.getTreeDocumentId(extra.uri);
        return path.substring(Math.max(path.lastIndexOf('/'), path.lastIndexOf(':')) + 1);
    }
}
