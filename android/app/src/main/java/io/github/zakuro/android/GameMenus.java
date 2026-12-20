package io.github.zakuro.android;

import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Context;
import android.content.Intent;
import android.net.Uri;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import java.io.File;
import java.util.ArrayList;
import java.util.List;

/**
 * What the picker's windows offer for one installed game, over the same helpers its page and the in-game menu use:
 * <ul>
 * <li>Options (X): its saves (export, restore, Azahar, undo), its update (download, install, remove), what EmblemDS adds
 * (16:9, combat speed, No glow, Naga's Tear, HD textures; Pokémon's built-in 60 fps), its overlays, touch controls,
 * controller (with its button mapping) and audio, frame generation, New 3DS mode, its GPU driver and shaders (choose,
 * import, precompile, clear), its cheats; the picker adds the game's name, page and files;
 * <li>Mods (Y): its mods (on, off, import, remove), its HD texture pack, and HD movies for Fire Emblem.
 * </ul>
 * A job (an import, a restore) runs on a worker; while it runs the window shows only its progress (and Stop, where it
 * can stop). Files of a running game are changed only after the player agrees to end it. The picker draws the lines
 * (Lines) and passes the file pickers' results back (result).
 */
final class GameMenus {
    private static final String TAG = "EmblemDS";

    /** The lines of the open window, drawn by the picker. */
    interface Lines {
        /** A section's title, with one of the picker's icons (assets/picker) or null. */
        void heading(String text, String icon);
        void action(String label, Runnable run);
        /** A line with its state at the end (On, Off, a driver's name). */
        void setting(String label, String state, Runnable run);
        void say(String text);
    }

    /** The picker, as the menus need it. */
    interface Host {
        Activity activity();
        /** Draw the open window's lines again (keeping the pointed-at one). */
        void refresh();
        /** Draw them again with the first one pointed at, for a list that takes another's place. */
        void refill();
        /** The game's page (ExaltHome), for what only it does: setting up again, rebuilding, removing an update. */
        void openPage(String id);
        /** Start the game, as its cart would. */
        void play(String id);
        /** The game is gone: show the games that are left, and what was said. */
        void removed(String id, String said);
    }

    private static final int EXPORT_SAVES = 0x6100, RESTORE_SAVES = 0x6101, IMPORT_AZAHAR = 0x6102, PICK_DRIVER = 0x6103,
            PICK_MOD_ZIPS = 0x6104, PICK_MOD_FOLDER = 0x6105, PICK_VIDEO = 0x6106, PICK_CHEATS = 0x6107, PICK_LOSSLESS = 0x6108;

    private final Host host;
    private final Handler main = new Handler(Looper.getMainLooper());
    /** The game the open file picker is for (the window may have closed or moved on when it answers). */
    private String picking;
    /** A job running: what it is doing, and how to stop it (null: it can't be stopped). */
    private String doing;
    private Runnable stop;
    /** A question waiting for an answer, and its answers. */
    private String question;
    private final List<String> answers = new ArrayList<>();
    private final List<Runnable> answerActions = new ArrayList<>();
    /** What the last action said, shown at the top until the window changes game. */
    private String said;
    private String saidFor;
    /** The Mods window lists its mods with Remove instead of on/off. */
    private boolean removing;
    /** The Options window lists the controller bindings in place of its other lines. */
    private boolean binding;
    private ModImport.Answer pendingImport;
    /** A closing window invalidates any later questions from that import. */
    private int windowGeneration;
    /** The list of a game's mods on GameBanana, open in the Mods window in place of its own lines (null: closed). */
    private Online online;

    /** What the online list shows: the game's page, its mods, and the mod or the choice of page that is open. */
    private static final class Online {
        final String game;
        ModSearch.Site site;
        /** the search words, or null for the page's HD texture packs and all its mods */
        String words;
        List<ModSearch.Mod> packs = new ArrayList<>(), mods = new ArrayList<>();
        int page = 1;
        boolean more;
        /** a mod opened: its files */
        ModSearch.Mod mod;
        List<ModSearch.Download> files;
        /** choosing the game's page among these */
        List<ModSearch.Site> sites;
        Online(String game) { this.game = game; }
    }
    /** The cheats the open window lists, read once for its game and again after each change (the database is large). */
    private List<Cheats.Cheat> cheats = new ArrayList<>();
    private String cheatsFor, cheatsError;

    GameMenus(Host host) { this.host = host; }

    /** Whether a job is running: the picker keeps the game (and a start) as they are until it ends. */
    boolean busy() { return doing != null; }

    /** The window was closed or moved to another game. */
    void reset() {
        windowGeneration++;
        removing = false;
        binding = false;
        cheatsFor = null;
        online = null;
        dismissQuestion();
    }

    /** B steps out of a question first, then out of the button mapping or Remove mode. */
    boolean back() {
        if (question != null) dismissQuestion();
        else if (binding) { closeBindings(); return true; }
        else if (removing) removing = false;
        else if (online != null) {
            // out of a mod's files or the choice of page to the list, then out of the list
            if (online.files != null || online.sites != null) { online.mod = null; online.files = null; online.sites = null; }
            else online = null;
        }
        else return false;
        host.refresh();
        return true;
    }

    private void dismissQuestion() {
        ModImport.Answer answer = pendingImport;
        clearQuestion();
        if (answer != null) answer.cancel();
    }

    private void clearQuestion() {
        question = null;
        pendingImport = null;
        answers.clear(); answerActions.clear();
    }

    // --- the windows ------------------------------------------------------------------------------------

    /** Returns true when a job, a question or the button mapping took the whole window (the picker adds nothing of its own then). */
    boolean fillOptions(Lines out, String id) {
        if (fillState(out, id)) return true;
        Context c = host.activity();
        EmblemGames.Entry entry = EmblemGames.entry(id);
        GameSettings s = GameSettings.load(c, id);
        if (binding) { fillBindings(out, id, s); return true; }

        out.heading("Saves", "picker/icon_saves.png");
        out.action("Export saves", () -> pick(id, SaveTransfer.exportPick(id), EXPORT_SAVES));
        out.action("Restore saves from an export", () -> pick(id, SaveTransfer.restorePick(), RESTORE_SAVES));
        out.action("Import saves from Azahar", () -> pick(id, SaveTransfer.azaharPick(), IMPORT_AZAHAR));
        if (SaveTransfer.canUndo(c, id)) out.action("Undo the last restore or import",
                () -> changing(id, "Going back to your earlier saves…", () -> SaveTransfer.undo(c, id)));

        fillUpdate(out, id);

        boolean textures = hasTextures(c, id);
        // a game 3comp adds nothing to (one it doesn't know) has no such section
        if (entry.wide != null || entry.combat.length > 0 || entry.noGlow || entry.awakeningMods || entry.pokemon || textures)
            out.heading("Enhancements", "picker/icon_widescreen.png");
        if (entry.wide != null) out.setting("16:9 widescreen", onOff(Exalt.wide(s, entry)),
                () -> setting(id, t -> Exalt.setWide(t, entry, !Exalt.wide(t, entry))));
        if (entry == EmblemGames.MAJORAS_MASK && !hasUpdate(c, id))
            out.say("Its 16:9 needs update 1.1. Without it the game stays 5:3.");
        if (entry.combat.length > 0) {
            int speed = Exalt.combat(s, entry);
            out.setting("Combat", speed == 0 ? "30 fps (original)" : entry.combat[speed - 1][0],
                    () -> setting(id, t -> Exalt.setCombat(t, entry, (Exalt.combat(t, entry) + 1) % (entry.combat.length + 1))));
        }
        if (entry.noGlow) out.setting("No glow", onOff(s.enhancements.contains(NO_GLOW)), () -> setting(id, t -> {
            if (!t.enhancements.remove(NO_GLOW)) t.enhancements.add(NO_GLOW);
        }));
        if (entry.awakeningMods) {
            Exalt.Layer naga = Exalt.naga(c, id);
            if (naga == null) out.action("Naga's Tear: set the game up again to add it", () -> host.openPage(id));
            else out.setting("Naga's Tear (experimental)", onOff(naga.on), () -> changing(id, "Applying mods…", () -> {
                Exalt.setOn(c, id, naga.name, !naga.on);
                Exalt.apply(c, id);
                return naga.on ? "Naga's Tear is off." : "Naga's Tear is on. " + Sidebar.NAGA_NOTICE;
            }));
        }
        if (entry.pokemon) {
            String update = EmblemGames.supportedUpdate(entry);
            out.say(!hasUpdate(c, id) ? "60 fps is built in."
                    : update != null ? "60 fps is built in, for the cartridge release and update " + update + "."
                    : "60 fps is built in, but off while an update is installed.");
        }
        if (textures) out.setting("HD textures", onOff(s.textures), () -> setting(id, t -> t.textures = !t.textures));

        if (!GameSettings.hasSecondDisplay(c)) {
            out.heading("Screens", "picker/icon_options.png");
            choice(out, id, s, GameSettings.setting("orientation").label, "orientation");
        }
        fillOverlays(out, id, s);
        fillControls(out, id, s);
        fillMotion(out, id, s);
        fillAudio(out, id, s);

        // lsfg-vk with the player's own Lossless.dll (LosslessImport); the game reads these as it starts
        out.heading("Frame generation", "picker/icon_60fps.png");
        out.setting("Frame generation (Lossless Scaling)", onOff(s.flag("frame_generation")),
                () -> setting(id, t -> LosslessImport.setFrameGeneration(t, !t.flag("frame_generation"))));
        out.setting("Pictures per game picture", LosslessImport.name(LosslessImport.MULTIPLIERS, LosslessImport.MULTIPLIER_NAMES, s.number("frame_generation_multiplier")),
                () -> setting(id, t -> next(t, "frame_generation_multiplier", LosslessImport.MULTIPLIERS)));
        out.setting("Motion search size", LosslessImport.name(LosslessImport.FLOWS, LosslessImport.FLOW_NAMES, s.number("frame_generation_flow")),
                () -> setting(id, t -> next(t, "frame_generation_flow", LosslessImport.FLOWS)));
        out.action("Import Lossless.dll", () -> pick(id, new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                .setType("*/*").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), PICK_LOSSLESS));
        out.say(LosslessImport.state(c.getFilesDir()) + " " + LosslessImport.HINTS);

        out.heading("System", "picker/icon_console.png");
        out.setting("New 3DS mode", onOff(s.flag("new_3ds")), () -> setting(id, t -> t.values.put("new_3ds", !t.flag("new_3ds"))));

        out.heading("GPU driver and shaders", "picker/icon_driver.png");
        out.setting("Renderer", s.flag("gles_renderer") ? "OpenGL ES" : "Vulkan",
                () -> setting(id, t -> t.values.put("gles_renderer", !t.flag("gles_renderer"))));
        out.say(GameSettings.GLES_NOTE + " Applies at the next start.");
        List<String[]> drivers = Sidebar.installedDrivers(c);
        String driver = "System";
        if (s.flag("custom_driver")) for (String[] d : drivers) if (d[0].equals(s.driver)) driver = d[1].trim();
        if (!drivers.isEmpty()) out.setting("Driver", driver, () -> chooseDriver(id, drivers));
        out.action("Import a driver ZIP", () -> pick(id, new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                .setType("application/zip").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), PICK_DRIVER));
        out.action("Precompile shaders", () -> precompile(id));
        out.action("Clear shader cache", () -> clearShaders(id));

        fillCheats(out, id);
        return false;
    }

    private void fillOverlays(Lines out, String id, GameSettings s) {
        Context c = host.activity();
        out.heading("Overlays", "picker/icon_options.png");
        // the window draws "On" and "Off" as a switch, and this has more levels than that
        int level = Exalt.perfLevel(c);
        out.setting("Performance monitor (all games)", level == 0 ? "Hidden" : Exalt.PERF_LEVELS[level], () -> {
            Exalt.setPerfLevel(c, (Exalt.perfLevel(c) + 1) % Exalt.PERF_LEVELS.length);
            host.refresh();
        });
        flag(out, id, s, "Device HUD", "device_hud");
        for (String[] shown : new String[][] {{"Clock", "show_clock"}, {"Battery level", "show_battery"}}) {
            if (!s.flag("device_hud")) flag(out, id, s, shown[0], shown[1]);
            else out.setting(shown[0], "In the HUD", () -> {
                say(id, "Turn the Device HUD off to set these.");
                host.refresh();
            });
        }
        flag(out, id, s, "Detailed FPS and frame times", "show_fps");
    }

    /** The on-screen controls, then what the controller and its buttons do. */
    private void fillControls(Lines out, String id, GameSettings s) {
        Context c = host.activity();
        out.heading("Touch controls", "picker/icon_options.png");
        flag(out, id, s, "On-screen controls", "touch_controls");
        flag(out, id, s, "Hide them while a controller is connected", "touch_auto_hide");
        flag(out, id, s, "Touch screen button (One screen)", "touch_screen_button");
        flag(out, id, s, "Show pause button", "show_pause_button");
        flag(out, id, s, "Never miss a quick tap", "latch_short_presses");
        out.action("Reset touch control layout (all games)", () -> ask(
                "Reset the position, size and opacity of every game's touch controls?",
                new String[] {"Reset", "Cancel"}, new Runnable[] {() -> {
                    TouchControls.reset(c);
                    say(id, "Touch controls reset.");
                    host.refresh();
                }, null}));

        out.heading("Controller", "picker/icon_console.png");
        out.action("Button mapping", () -> { binding = true; said = null; host.refill(); });
        out.setting("Swap A/B and X/Y", onOff(s.swapsFaceButtons()), () -> setting(id, t -> t.swapFaceButtons(!t.swapsFaceButtons())));
        choice(out, id, s, "Left stick", "left_stick");
        choice(out, id, s, "Right stick", "right_stick");
        number(out, id, s, "Stick dead zone", "deadzone", GameSettings.DEADZONES, GameSettings.DEADZONE_NAMES);
        number(out, id, s, "Touch cursor speed", "cursor_speed", GameSettings.CURSOR_SPEEDS, GameSettings.CURSOR_SPEED_NAMES);
    }

    /** The handheld's own gyro and accelerometer, and the right stick in their place. */
    private void fillMotion(Lines out, String id, GameSettings s) {
        out.heading("Motion", "picker/icon_console.png");
        flag(out, id, s, "motion_enabled");
        sensitivity(out, id, s, "gyro_sensitivity");
        for (String key : new String[] {"gyro_invert_x", "gyro_invert_y", "gyro_invert_z"}) flag(out, id, s, key);
        out.say(GameSettings.MOTION_NOTE);
        flag(out, id, s, "stick_motion");
        if (!s.flag("stick_motion")) return;
        sensitivity(out, id, s, "stick_motion_sensitivity");
        flag(out, id, s, "stick_motion_gate");
        if (s.flag("stick_motion_gate")) choice(out, id, s, GameSettings.setting("tilt_button").label, "tilt_button");
        for (String key : new String[] {"reverse_tilt_x", "reverse_tilt_y"}) flag(out, id, s, key);
    }

    private void sensitivity(Lines out, String id, GameSettings s, String key) {
        number(out, id, s, GameSettings.setting(key).label, key, GameSettings.MOTION_SENSITIVITIES, GameSettings.MOTION_SENSITIVITY_NAMES);
    }

    private void fillAudio(Lines out, String id, GameSettings s) {
        out.heading("Audio", "picker/icon_options.png");
        flag(out, id, s, "Mute game audio", "mute");
        number(out, id, s, "Game volume", "volume", GameSettings.VOLUMES, GameSettings.VOLUME_NAMES);
        flag(out, id, s, "Keep sound in step with the picture", "audio_queue_managed");
        flag(out, id, s, "Low-latency sound output", "low_latency_audio");
    }

    /** One line for each action, with the buttons bound to it. */
    private void fillBindings(Lines out, String id, GameSettings s) {
        out.heading("Button mapping", "picker/icon_console.png");
        out.action("‹  Back to options", this::closeBindings);
        for (String target : ControllerBindings.targets(s)) {
            String name = SettingsDialog.label(target), keys = ControllerBindings.keys(s.controllerBindings, target);
            boolean own = s.controllerBindings.containsValue(target);
            out.setting(name, keys, () -> {
                if (!own) capture(id, target);
                else ask(name + " is on " + keys + ".", new String[] {"Add another button", "Clear", "Cancel"}, new Runnable[] {
                        () -> { host.refresh(); capture(id, target); },
                        () -> setting(id, t -> ControllerBindings.clear(target).to(t.controllerBindings)), null});
            });
        }
        out.action("Reset controller bindings", () -> ask("Clear all button bindings for this game?",
                new String[] {"Reset", "Cancel"}, new Runnable[] {() -> setting(id, t -> t.controllerBindings.clear()), null}));
    }

    private void closeBindings() {
        binding = false;
        said = null;
        host.refill();
    }

    /** Waits for a physical button and binds it to the action. */
    private void capture(String id, String target) {
        Activity c = host.activity();
        Palette palette = new Palette(c);
        ControllerBindings.capture(c, palette.dialogTheme(), target, change -> setting(id, t -> change.to(t.controllerBindings)),
                d -> { d.show(); palette.dialog(d, false); });
    }

    /** An On/Off line for a switch. */
    private void flag(Lines out, String id, GameSettings s, String label, String key) {
        out.setting(label, onOff(s.flag(key)), () -> setting(id, t -> t.values.put(key, !t.flag(key))));
    }

    /** An On/Off line under the setting's own name. */
    private void flag(Lines out, String id, GameSettings s, String key) { flag(out, id, s, GameSettings.setting(key).label, key); }

    /** A line that steps a setting through its own choices. */
    private void choice(Lines out, String id, GameSettings s, String label, String key) {
        String[] choices = GameSettings.setting(key).choices;
        out.setting(label, SettingsDialog.label((String) s.values.get(key)), () -> setting(id, t ->
                t.values.put(key, choices[(java.util.Arrays.asList(choices).indexOf(t.values.get(key)) + 1) % choices.length])));
    }

    /** A line that steps a number setting through the values offered for it. */
    private void number(Lines out, String id, GameSettings s, String label, String key, float[] choices, String[] names) {
        out.setting(label, LosslessImport.name(choices, names, s.number(key)), () -> setting(id, t -> next(t, key, choices)));
    }

    /** The game's cheats (Cheats): adding and importing first, then each one, on or off, and what cheats are. */
    private void fillCheats(Lines out, String id) {
        Context c = host.activity();
        out.heading("Cheats", "picker/icon_cheats.png");
        if (!id.equals(cheatsFor)) {
            cheatsFor = id;
            try { cheats = Cheats.list(c, id); cheatsError = null; }
            catch (Exception e) { Log.w(TAG, "Cheats of " + id, e); cheats = new ArrayList<>(); cheatsError = e.getMessage(); }
        }
        if (cheatsError != null) out.say("Could not read the cheats: " + cheatsError);
        out.action("Add a cheat", () -> addCheat(id));
        out.action("Import a cheat file (Citra or Luma)", () -> pick(id, new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                .setType("*/*").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), PICK_CHEATS));
        List<String> mine = new ArrayList<>();
        for (Cheats.Cheat cheat : cheats) if (cheat.mine) mine.add(cheat.name);
        if (!mine.isEmpty()) out.action("Remove a cheat you added", () -> removeCheat(id, mine));
        if (cheats.isEmpty() && cheatsError == null) out.say("No cheats for this game yet.");
        for (Cheats.Cheat cheat : cheats) {
            if (cheat.unsupported != null && !cheat.on) out.setting(cheat.name, "Can't run", () -> { say(id, cheat.name + " can't run: " + cheat.unsupported); host.refresh(); });
            else out.setting(cheat.name, onOff(cheat.on), () -> changeCheats(id, () -> Cheats.set(c, id, cheat.name, !cheat.on)));
        }
        out.say(Cheats.NOTE);
    }

    private interface CheatsChange { void run() throws Exception; }

    /** A change to the game's cheat file; the game reads it when it starts, so a running game needn't end. */
    private void changeCheats(String id, CheatsChange change) {
        Context c = host.activity();
        try { change.run(); say(id, id.equals(GamePicker.runningGame(c)) ? "Saved. It applies the next time the game starts." : null); }
        catch (Exception e) { Log.w(TAG, "Cheats of " + id, e); say(id, e.getMessage()); }
        cheatsFor = null;
        host.refresh();
    }

    private void addCheat(String id) {
        Context c = host.activity();
        float dp = c.getResources().getDisplayMetrics().density;
        android.widget.LinearLayout form = new android.widget.LinearLayout(c);
        form.setOrientation(android.widget.LinearLayout.VERTICAL);
        form.setPadding(Math.round(20 * dp), Math.round(8 * dp), Math.round(20 * dp), 0);
        android.widget.EditText name = new android.widget.EditText(c);
        name.setHint("Name"); name.setSingleLine(true);
        android.widget.EditText code = new android.widget.EditText(c);
        code.setHint("Code: one 00000000 00000000 per line");
        code.setTypeface(android.graphics.Typeface.MONOSPACE);
        code.setMinLines(3);
        form.addView(name); form.addView(code);
        Palette.question(c, false).setTitle("Add a cheat").setView(form)
                .setPositiveButton("Add", (d, w) -> changeCheats(id, () -> Cheats.add(c, id, name.getText().toString(), code.getText().toString())))
                .setNegativeButton("Cancel", null).show();
    }

    /** The player's own cheats to remove, as answers. */
    private void removeCheat(String id, List<String> mine) {
        Context c = host.activity();
        String[] labels = new String[mine.size() + 1];
        Runnable[] actions = new Runnable[labels.length];
        for (int i = 0; i < mine.size(); i++) {
            String name = mine.get(i);
            labels[i] = "Remove " + name;
            actions[i] = () -> changeCheats(id, () -> Cheats.remove(c, id, name));
        }
        labels[labels.length - 1] = "Cancel";
        ask("Remove which cheat?", labels, actions);
    }

    /** Asks, then removes the game with its files (GameRemoval). */
    void removeGame(String id) {
        Context c = host.activity().getApplicationContext();
        String name = EmblemGames.entry(id).name;
        ask("Remove " + name + "? Its game file, DLC, update, mods, HD textures, HD movies and save states are deleted. Your in-game saves and settings are kept."
                + (GameStorage.place(c, id) == GameStorage.Place.CARD_MISSING
                ? "\n\nIts microSD card isn't in, so the files on the card stay there." : "")
                + (id.equals(GamePicker.runningGame(c)) ? "\n\nIt is running: unsaved progress will be lost." : ""),
                // not changing: its question says save states are kept
                new String[] {"Remove", "Cancel"}, new Runnable[] {() -> run(id, "Removing " + name + "…", () -> {
                    if (id.equals(GamePicker.runningGame(c))) GamePicker.endGame(c);
                    String removed = GameRemoval.remove(c, id);
                    main.post(() -> host.removed(id, removed));
                    return removed;
                }), null});
    }

    /** The game's update, installed from a file or removed on the game's page. */
    private void fillUpdate(Lines out, String id) {
        out.heading("Game update", "picker/icon_update.png");
        out.action("Install an update from a file", () -> host.openPage(id));
        if (hasUpdate(host.activity(), id)) out.action("Remove the update", () -> host.openPage(id));
    }

    void fillMods(Lines out, String id) {
        if (fillState(out, id)) return;
        Context c = host.activity();
        if (online != null && online.game.equals(id)) { fillOnline(out, id); return; }
        List<Exalt.Layer> mods = Exalt.list(c, id);
        out.heading("Mods", "picker/icon_mods.png");
        if (removing) {
            for (Exalt.Layer mod : mods) out.action("Remove " + mod.name, () -> ask("Remove " + mod.name + "?",
                    new String[] {"Remove", "Cancel"}, new Runnable[] {() -> changing(id, "Removing " + mod.name + "…", () -> {
                        Exalt.delete(c, id, mod.name);
                        Exalt.apply(c, id);
                        return mod.name + " removed.";
                    }), null}));
            out.action("Done", () -> { removing = false; host.refresh(); });
            return;
        }
        if (mods.isEmpty()) out.say("No mods imported.");
        for (Exalt.Layer mod : mods) out.setting(mod.name, onOff(mod.on), () -> changing(id, "Applying mods…", () -> {
            Exalt.setOn(c, id, mod.name, !mod.on);
            Exalt.apply(c, id);
            return "Mods applied.";
        }));
        if (Exalt.codePending(c, id)) out.action("Rebuild for these mods", () -> host.openPage(id));
        out.action("Import from ZIP", () -> pick(id, new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*")
                .putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), PICK_MOD_ZIPS));
        out.action("Import from folder", () -> pick(id, new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE)
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PREFIX_URI_PERMISSION), PICK_MOD_FOLDER));
        if (!mods.isEmpty()) out.action("Remove a mod", () -> { removing = true; host.refresh(); });

        out.heading("Find online", "picker/icon_update.png");
        out.action("Find mods and HD textures on GameBanana", () -> openOnline(id, null));

        out.heading("HD textures", "picker/icon_hd_textures.png");
        if (hasTextures(c, id)) {
            out.setting("HD texture pack", onOff(GameSettings.load(c, id).textures), () -> setting(id, t -> t.textures = !t.textures));
            out.action("Remove the texture pack", () -> ask("Remove every imported HD picture?",
                    new String[] {"Remove", "Cancel"}, new Runnable[] {() -> changing(id, "Removing the texture pack…", () -> {
                        GameImport.removeTextures(c, id);
                        return "Texture pack removed.";
                    }), null}));
        } else out.say("No texture pack. Import one with the buttons above.");

        if (!EmblemGames.hasHdMovies(id)) return;
        out.heading("HD movies", "picker/icon_hd_movies.png");
        if (ExaltMovies.installed(c, id)) out.action("Remove the HD movies", () -> ask(
                "Remove the HD movies?",
                new String[] {"Remove", "Cancel"}, new Runnable[] {() -> changing(id, "Removing the HD movies…",
                        () -> ExaltMovies.remove(c, id) ? "HD movies removed." : "No HD movies are installed."), null}));
        String why = ExaltMovies.unavailable();
        if (why != null) out.say(why);
        else out.action("HD movies from your video", () -> pick(id, new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
                .setType("video/*").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION), PICK_VIDEO));
    }

    /** A running job or a waiting question fills the window by itself; else what was said last is at the top. */
    private boolean fillState(Lines out, String id) {
        if (question != null) {
            out.say(question);
            for (int i = 0; i < answers.size(); i++) {
                Runnable then = answerActions.get(i);
                out.action(answers.get(i), () -> { clearQuestion(); if (then != null) then.run(); else host.refresh(); });
            }
            return true;
        }
        if (doing != null) {
            out.say(doing);
            if (stop != null) out.action("Stop", stop);
            return true;
        }
        if (said != null && id.equals(saidFor)) out.say(said);
        return false;
    }

    // --- doing things ----------------------------------------------------------------------------------

    private static final String NO_GLOW = "No glow";

    private interface Job { String run() throws Exception; }
    private interface Change { void apply(GameSettings s); }

    private static String onOff(boolean on) { return on ? "On" : "Off"; }

    private static boolean hasUpdate(Context c, String id) {
        try { return ExaltSetup.installedUpdate(c, id) != null; }
        catch (java.io.IOException e) { Log.w(TAG, "Installed update of " + id, e); return false; }
    }

    private static boolean hasTextures(Context c, String id) {
        try { return GameSettings.hasTextures(GameImport.active(c, id), id); }
        catch (java.io.IOException e) { return false; } // not readable now (card out): nothing to show
    }

    private static final String DRIVER_WARNING = "Its shaders must be rebuilt for the new driver, or scenes stutter as they first appear. "
            + "Try another driver before reporting graphical problems.";

    /** The driver list as answers: the system's, then each imported one; the one in use does nothing. */
    private void chooseDriver(String id, List<String[]> drivers) {
        GameSettings s = GameSettings.load(host.activity(), id);
        String inUse = s.flag("custom_driver") ? s.driver : null;
        String[] labels = new String[drivers.size() + 2];
        Runnable[] actions = new Runnable[labels.length];
        labels[0] = "System driver" + (inUse == null ? "  ·  in use" : "");
        if (inUse != null) actions[0] = () -> askDriverChange(id, null, "the system driver");
        for (int i = 0; i < drivers.size(); i++) {
            String key = drivers.get(i)[0], name = drivers.get(i)[1].trim();
            labels[i + 1] = name + (key.equals(inUse) ? "  ·  in use" : "");
            if (!key.equals(inUse)) actions[i + 1] = () -> askDriverChange(id, key, name);
        }
        labels[labels.length - 1] = "Cancel";
        ask("Which GPU driver should " + EmblemGames.entry(id).name + " use?", labels, actions);
    }

    /** driver: an imported driver's folder name, or null for the system's. Cancel keeps the driver in use. */
    private void askDriverChange(String id, String driver, String name) {
        Context c = host.activity();
        ask("Use " + name + " for " + EmblemGames.entry(id).name + "? " + DRIVER_WARNING,
                new String[] {"Rebuild now", "Rebuild while I play", "Cancel"}, new Runnable[] {
                        () -> { useDriver(id, driver); precompile(id); },
                        () -> {
                            useDriver(id, driver);
                            // the game makes the pipelines of its earlier runs again in the background as it starts
                            if (!id.equals(GamePicker.runningGame(c))) host.play(id);
                        },
                        null});
    }

    private void useDriver(String id, String driver) {
        setting(id, t -> {
            t.values.put("custom_driver", driver != null);
            if (driver != null) t.driver = driver;
        });
    }

    /** Remakes the game's shader cache for its driver and settings (ShaderPrecompile); the game holds the cache while it runs. */
    private void precompile(String id) {
        Context c = host.activity().getApplicationContext();
        java.util.concurrent.atomic.AtomicBoolean stopped = new java.util.concurrent.atomic.AtomicBoolean();
        changing(id, "Precompiling shaders…", () -> { stopped.set(true); status("Stopping…"); },
                () -> ShaderPrecompile.run(c, id, new ExaltSetup.Ui() {
                    @Override public void say(String text) { main.post(() -> status(text)); }
                    @Override public boolean cancelled() { return stopped.get(); }
                }));
    }

    /** Asks, then deletes the game's shader cache (ShaderPrecompile.clearCache), ending the game first if it runs. */
    private void clearShaders(String id) {
        Context c = host.activity().getApplicationContext();
        ask("Clear the shader cache of " + EmblemGames.shownName(c, id) + "? Scenes can stutter until its shaders are compiled again.",
                new String[] {"Clear", "Cancel"}, new Runnable[] {
                        () -> changing(id, "Clearing the shader cache…", () -> ShaderPrecompile.clearCache(c, id)), null});
    }

    /**
     * Imports a driver ZIP; it is used only once the player has read what changing drivers means (askDriverChange),
     * which is asked only in the window it was imported from (opened).
     */
    private String importDriver(Context c, String id, Uri uri, int opened) throws Exception {
        GameSettings before = GameSettings.load(c, id);
        boolean wasCustom = before.flag("custom_driver");
        String wasDriver = before.driver;
        Launcher.installDriver(c, id, uri); // selects it
        String key = GameSettings.load(c, id).driver;
        GameSettings back = GameSettings.load(c, id);
        back.values.put("custom_driver", wasCustom);
        back.driver = wasDriver;
        back.save(c);
        String name = "the imported driver";
        for (String[] d : Sidebar.installedDrivers(c)) if (d[0].equals(key)) name = d[1].trim();
        String shown = name;
        main.post(() -> { if (opened == windowGeneration) askDriverChange(id, key, shown); });
        return "Driver imported.";
    }

    /** A setting of the game changed and saved; the game reads its settings when it starts. */
    private void setting(String id, Change change) {
        Context c = host.activity();
        GameSettings s = GameSettings.load(c, id);
        change.apply(s);
        s.save(c);
        say(id, id.equals(GamePicker.runningGame(c)) ? "Saved. It applies the next time the game starts." : null);
        host.refresh();
    }

    private void say(String id, String text) { said = text; saidFor = id; }

    /** Steps a number setting to the next of choices, round to the first (also from a value not among them). */
    private static void next(GameSettings t, String key, float[] choices) {
        t.values.put(key, choices[(LosslessImport.choice(choices, t.number(key)) + 1) % choices.length]);
    }

    private void ask(String text, String[] labels, Runnable[] actions) {
        question = text;
        answers.clear(); answerActions.clear();
        for (int i = 0; i < labels.length; i++) { answers.add(labels[i]); answerActions.add(actions[i]); }
        host.refresh();
    }

    /** Opens a file picker; its answer comes back through result, for the game id. */
    private void pick(String id, Intent intent, int request) {
        picking = id;
        try { host.activity().startActivityForResult(intent, request); }
        catch (ActivityNotFoundException e) { say(id, "No file picker is available."); host.refresh(); }
    }

    /**
     * A job that changes the game's files: first, when the game is running, the player is asked to end it (unsaved
     * progress is lost; in-game saves and save states are kept).
     */
    private void changing(String id, String doingText, Job job) { changing(id, doingText, null, job); }

    /** stopJob: what Stop does while the job runs, or null for no Stop. */
    private void changing(String id, String doingText, Runnable stopJob, Job job) {
        Context c = host.activity();
        if (!id.equals(GamePicker.runningGame(c))) { run(id, doingText, stopJob, job); return; }
        String name = EmblemGames.entry(id).name;
        ask(name + " is running. End it to change its files? Unsaved progress is lost; in-game saves and save states are kept.",
                new String[] {"End it and go on", "Cancel"}, new Runnable[] {() -> run(id, doingText, stopJob, () -> {
                    GamePicker.endGame(c.getApplicationContext());
                    return job.run();
                }), null});
    }

    /** Runs job on a worker: the window shows doingText, then what the job said (or why it failed). */
    private void run(String id, String doingText, Job job) { run(id, doingText, null, job); }

    private void run(String id, String doingText, Runnable stopJob, Job job) {
        if (doing != null) return;
        doing = doingText;
        stop = stopJob;
        host.refresh();
        new Thread(() -> {
            String result;
            try { result = job.run(); }
            catch (Exception e) {
                Log.w(TAG, doingText + " for " + id, e);
                result = e.getMessage() == null ? e.toString() : e.getMessage();
            }
            String done = result;
            main.post(() -> { doing = null; stop = null; say(id, done); host.refresh(); });
        }, "emblem-picker-job").start();
    }

    private void status(String text) { if (doing != null) { doing = text; host.refresh(); } }

    // --- the file pickers' answers ------------------------------------------------------------------------

    /** The files a file picker that takes several answered with. */
    static List<Uri> picked(Intent data) {
        List<Uri> uris = new ArrayList<>();
        if (data.getClipData() != null) for (int i = 0; i < data.getClipData().getItemCount(); i++) uris.add(data.getClipData().getItemAt(i).getUri());
        else if (data.getData() != null) uris.add(data.getData());
        return uris;
    }

    /** A file picker's answer (from the picker's onActivityResult): true when it was one of these menus'. */
    boolean result(int request, int code, Intent data) {
        if (request < EXPORT_SAVES || request > PICK_LOSSLESS) return false;
        String id = picking;
        picking = null;
        if (id == null || code != Activity.RESULT_OK || data == null) return true;
        Context c = host.activity().getApplicationContext();
        List<Uri> uris = picked(data);
        if (uris.isEmpty()) return true;
        Uri uri = uris.get(0);
        switch (request) {
            case EXPORT_SAVES: changing(id, "Exporting saves…", () -> SaveTransfer.export(c, id, uri)); break;
            case RESTORE_SAVES: changing(id, "Restoring saves…", () -> SaveTransfer.restore(c, id, uri)); break;
            case IMPORT_AZAHAR: changing(id, "Importing Azahar saves…", () -> SaveTransfer.importAzahar(c, id, uri)); break;
            case PICK_DRIVER: {
                int opened = windowGeneration;
                run(id, "Importing the driver…", () -> importDriver(c, id, uri, opened));
                break;
            }
            case PICK_VIDEO: importMovies(id, uri); break;
            case PICK_CHEATS: run(id, "Importing cheats…", () -> {
                String said = Cheats.importFrom(c, id, uri);
                main.post(() -> cheatsFor = null);
                return said;
            }); break;
            // the shaders are the app's, not the game's: nothing to end first
            case PICK_LOSSLESS: run(id, "Importing Lossless.dll…", () -> { LosslessImport.install(c, uri); return LosslessImport.DONE; }); break;
            default: importMods(id, uris, request == PICK_MOD_ZIPS); break;
        }
        return true;
    }

    private void importMods(String id, List<Uri> uris, boolean zip) { importMods(id, uris, zip, null); }

    /** after: run once the import has finished, whatever came of it (null: nothing). */
    private void importMods(String id, List<Uri> uris, boolean zip, Runnable after) {
        if (doing != null) return;
        doing = "Checking…";
        host.refresh();
        int opened = windowGeneration;
        ModImport.start(host.activity(), id, uris, zip, new ModImport.Ui() {
            @Override public void status(String text) { GameMenus.this.status(text); }

            @Override public void askClashes(String message, ModImport.Answer answer) {
                Activity activity = host.activity();
                if (opened != windowGeneration || activity.isFinishing() || activity.isDestroyed()) {
                    answer.cancel();
                    return;
                }
                pendingImport = answer;
                ask(message, new String[] {"Overwrite", "Skip", "Cancel"}, new Runnable[] {
                        () -> { answer.choose(true); host.refresh(); },
                        () -> { answer.choose(false); host.refresh(); },
                        () -> { answer.cancel(); host.refresh(); }});
            }

            @Override public void finished(List<String> messages, boolean imported, boolean failed) {
                if (after != null) after.run();
                doing = null;
                say(id, String.join("\n", messages) + (imported && !failed ? "\nIt applies the next time the game starts." : ""));
                host.refresh();
            }
        });
    }

    /** HD movies made from the player's video: many minutes, with its progress and Stop (ExaltMovies). */
    private void importMovies(String id, Uri video) {
        if (doing != null) return;
        String why = ExaltMovies.unavailable();
        if (why != null) { say(id, why); host.refresh(); return; }
        doing = "HD movies: starting…";
        stop = () -> { ExaltMovies.cancel(); status("HD movies: stopping…"); };
        host.refresh();
        ExaltMovies.importInBackground(host.activity(), id, video, new ExaltMovies.Listener() {
            @Override public void status(String text) { main.post(() -> { if (stop != null) GameMenus.this.status("HD movies: " + text); }); }

            @Override public void done(String summary, Exception failure) {
                if (failure != null) Log.w(TAG, "HD movies for " + id, failure);
                String message = failure == null ? "HD movies imported. " + summary + " They show the next time the game starts."
                        : "HD movie import failed: " + failure.getMessage();
                main.post(() -> { doing = null; stop = null; say(id, message); host.refresh(); });
            }
        });
    }

    // --- mods and HD textures found online (ModSearch) ------------------------------------------------

    /** The online list: a mod's files, the choice of the game's page, or the page's HD texture packs and mods. */
    private void fillOnline(Lines out, String id) {
        Online o = online;
        if (o.files != null) {
            out.heading(o.mod.name, "picker/icon_mods.png");
            out.say((o.mod.author.isEmpty() ? "" : "By " + o.mod.author + ". ") + (o.mod.category.isEmpty() ? "" : o.mod.category + ". ")
                    + "Mods are made for a console or for Citra: one may not fit this release of the game or 3comp.");
            if (o.files.isEmpty()) out.say("No file to download here. Its page may link to one.");
            for (ModSearch.Download file : o.files) {
                out.action(file.line() + (file.clean ? "" : "  ·  flagged by GameBanana's scan"), () -> askDownload(id, file));
                if (!file.description.isEmpty()) out.say(file.description);
            }
            out.action("Open its page in the browser", () -> browse(id, o.mod.url()));
            out.action("Back to the list", () -> { o.mod = null; o.files = null; host.refresh(); });
            return;
        }
        if (o.sites != null) {
            out.heading("Which game on GameBanana?", "picker/icon_update.png");
            if (o.sites.isEmpty()) out.say("No game was found by those words.");
            for (ModSearch.Site site : o.sites) out.action(site.name, () -> {
                ModSearch.remember(host.activity(), id, site);
                openOnline(id, null);
            });
            out.action("Search by other words", () -> askWords("Find the game on GameBanana", EmblemGames.entry(id).name, words -> findSites(id, words)));
            out.action("Back", () -> { if (o.site == null) online = null; else o.sites = null; host.refresh(); });
            return;
        }
        out.heading("GameBanana  ·  " + o.site.name, "picker/icon_update.png");
        if (o.words != null) out.say("Mods found for “" + o.words + "”.");
        else if (!o.packs.isEmpty()) {
            out.say("HD texture packs");
            for (ModSearch.Mod mod : o.packs) out.action(mod.line(), () -> openMod(id, mod));
            out.say("Other mods");
        }
        if (o.mods.isEmpty() && o.packs.isEmpty()) out.say(o.words != null ? "Nothing found." : "GameBanana has no mods for this game.");
        for (ModSearch.Mod mod : o.mods) out.action(mod.line(), () -> openMod(id, mod));
        if (o.more) out.action("More", () -> moreOnline(id));
        out.action("Search by words", () -> askWords("Search " + o.site.name + "'s mods", "", words -> openOnline(id, words)));
        if (o.words != null) out.action("All mods", () -> openOnline(id, null));
        out.action("Choose a different game", () -> findSites(id, EmblemGames.entry(id).name));
        out.action("Close the online list", () -> { online = null; host.refresh(); });
    }

    private static String reason(Exception e) { return e.getMessage() == null ? e.toString() : e.getMessage(); }

    /**
     * Runs a lookup on a worker and puts what it found into the list on the main thread, if the window is still the
     * one it was started from. The window shows doingText meanwhile.
     */
    private interface Lookup { Runnable find() throws Exception; }

    private void lookup(String id, String doingText, Lookup work) {
        if (doing != null) return;
        int opened = windowGeneration;
        run(id, doingText, () -> {
            Runnable found = work.find();
            main.post(() -> { if (opened == windowGeneration) found.run(); });
            return null;
        });
    }

    /** Opens the list for the game: its page's HD texture packs and mods, or what a search for the words finds. */
    private void openOnline(String id, String words) {
        Context c = host.activity().getApplicationContext();
        lookup(id, "Asking GameBanana…", () -> {
            ModSearch.Site site = ModSearch.site(c, id);
            if (site == null) {
                List<ModSearch.Site> sites = ModSearch.searchSites(EmblemGames.entry(id).name);
                return () -> { Online o = new Online(id); o.sites = sites; online = o; };
            }
            Online o = new Online(id);
            o.site = site;
            o.words = words;
            if (words == null) {
                o.packs = ModSearch.texturePacks(site);
                ModSearch.Page page = ModSearch.browse(site, 1);
                for (ModSearch.Mod mod : page.mods) if (!contains(o.packs, mod)) o.mods.add(mod);
                o.more = page.more;
            } else {
                ModSearch.Page page = ModSearch.search(site, words, 1);
                o.mods = page.mods;
                o.more = page.more;
            }
            return () -> online = o;
        });
    }

    private static boolean contains(List<ModSearch.Mod> mods, ModSearch.Mod mod) {
        for (ModSearch.Mod m : mods) if (m.id == mod.id) return true;
        return false;
    }

    private void moreOnline(String id) {
        Online o = online;
        if (o == null || o.site == null) return;
        int next = o.page + 1;
        lookup(id, "Asking GameBanana…", () -> {
            ModSearch.Page page = o.words == null ? ModSearch.browse(o.site, next) : ModSearch.search(o.site, o.words, next);
            return () -> {
                if (online != o) return;
                for (ModSearch.Mod mod : page.mods) if (!contains(o.packs, mod) && !contains(o.mods, mod)) o.mods.add(mod);
                o.page = next;
                o.more = page.more && !page.mods.isEmpty();
            };
        });
    }

    private void openMod(String id, ModSearch.Mod mod) {
        Online o = online;
        if (o == null) return;
        lookup(id, "Asking GameBanana…", () -> {
            List<ModSearch.Download> files = ModSearch.files(mod);
            return () -> { if (online == o) { o.mod = mod; o.files = files; } };
        });
    }

    private void findSites(String id, String words) {
        Online o = online != null ? online : new Online(id);
        lookup(id, "Asking GameBanana…", () -> {
            List<ModSearch.Site> sites = ModSearch.searchSites(words);
            return () -> { o.sites = sites; o.mod = null; o.files = null; online = o; };
        });
    }

    private interface Words { void typed(String words); }

    /** Asks for search words in a small dialog (the keyboard comes up for it). */
    private void askWords(String title, String start, Words then) {
        Activity activity = host.activity();
        android.widget.EditText input = new android.widget.EditText(activity);
        input.setSingleLine(true);
        input.setText(start);
        input.setSelectAllOnFocus(true);
        input.setFilters(new android.text.InputFilter[] {new android.text.InputFilter.LengthFilter(60)});
        android.widget.FrameLayout holder = new android.widget.FrameLayout(activity);
        int pad = Glass.dp(activity, 20);
        holder.setPadding(pad, pad / 2, pad, 0);
        holder.addView(input);
        Palette.question(activity, false).setTitle(title).setView(holder)
                .setPositiveButton("Search", (d, w) -> {
                    String words = input.getText().toString().trim();
                    if (words.length() >= 2) then.typed(words);
                    else { say(online == null ? null : online.game, "Type at least two letters."); host.refresh(); }
                })
                .setNegativeButton("Cancel", null).show();
    }

    private void browse(String id, String url) {
        try { host.activity().startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url))); }
        catch (ActivityNotFoundException e) { say(id, "No browser is available. The page is " + url); host.refresh(); }
    }

    private void askDownload(String id, ModSearch.Download file) {
        if (!file.clean) { say(id, file.file + " was flagged by GameBanana's scan, so 3comp won't download it."); host.refresh(); return; }
        if (!file.supported()) { say(id, file.file + " is not a ZIP or 7z archive. Unpack it yourself and import the folder."); host.refresh(); return; }
        if (file.size > ModSearch.MAX_DOWNLOAD) { say(id, file.file + " is too large to download here. Download it in a browser and import the file."); host.refresh(); return; }
        ask("Download " + file.line() + " from GameBanana and add it to " + EmblemGames.entry(id).name + "? A mod that changes the game's code needs the code rebuilt.",
                new String[] {"Download and add", "Cancel"}, new Runnable[] {() -> download(id, file), null});
    }

    /** Downloads the file (with its progress and Stop), then hands it to the usual import, which says what it added. */
    private void download(String id, ModSearch.Download file) {
        if (doing != null) return;
        Context c = host.activity().getApplicationContext();
        java.util.concurrent.atomic.AtomicBoolean stopped = new java.util.concurrent.atomic.AtomicBoolean();
        doing = "Downloading " + file.file + "…";
        stop = () -> { stopped.set(true); status("Stopping…"); };
        host.refresh();
        int opened = windowGeneration;
        new Thread(() -> {
            File got = null;
            String problem = null;
            try {
                got = ModSearch.download(c, file, new ModSearch.Progress() {
                    @Override public void say(String text) { main.post(() -> { if (stop != null && !stopped.get()) status(text); }); }
                    @Override public boolean cancelled() { return stopped.get(); }
                });
            } catch (Exception e) {
                Log.w(TAG, "Downloading " + file.url + " for " + id, e);
                problem = stopped.get() ? "Download stopped." : "Download failed: " + reason(e);
            }
            File archive = got;
            String why = problem;
            main.post(() -> {
                doing = null; stop = null;
                if (archive == null) { say(id, why); host.refresh(); return; }
                // the window closed or moved to another game meanwhile: nothing is added behind the player's back
                if (opened != windowGeneration) { ModSearch.clear(c); host.refresh(); return; }
                if (online != null) { online.mod = null; online.files = null; }
                importMods(id, java.util.Collections.singletonList(Uri.fromFile(archive)), true, () -> ModSearch.clear(c));
            });
        }, "emblem-mod-download").start();
    }
}
