package io.github.zakuro.android;

import android.app.AlertDialog;
import android.app.Dialog;
import android.app.Presentation;
import android.content.Context;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.view.*;
import android.widget.*;
import java.io.File;
import java.util.*;

/**
 * ExaltDS's in-game menu: a panel that slides in from the left (Back, or the controller's menu button), after Somniel's
 * sidebar. Plain Android views in a full-screen dialog over the game, which pauses while it is open.
 *
 * Grouped by what they change: overlays, screens, touch controls, the controller, fast forward, audio, enhancements,
 * graphics, system, the app and the game. Live: the overlays, the screens' layout, the controls and controller bindings,
 * fast forward, mute and volume, and the half-res bottom screen (LIVE), the resolution, and the game's name. The rest are
 * saved at once and applied by "Apply and restart" (the game reads them at start), marked AFTER_RESTART.
 */
final class Sidebar {
    static final int PICK_MOD = 0x5100, PICK_DRIVER = 0x5101, PICK_CODE = 0x5102, PICK_ZIP = 0x5103, EXPORT_SAVES = 0x5104, IMPORT_SAVES = 0x5105, PICK_VIDEO = 0x5106, PICK_CHEATS = 0x5107, PICK_LOSSLESS = 0x5108;

    private final Game game;
    private final String id;
    private float dp;
    private Dialog dialog;
    private FrameLayout root;
    private View scrim;
    private LinearLayout panel, main, mods, drivers, cheats, bindings;
    /** The Screens part of main, filled again when the layout changes (fillScreens). */
    private LinearLayout screens;
    /** The Frame generation part of main, filled again after a Lossless.dll import (fillFrameGeneration). */
    private LinearLayout frameGeneration;
    private Button editTouch;
    private ScrollView scroll;
    private boolean open, handedOff, closing, busy, movieImport;
    private GameSettings s;
    /** what this run started with, to tell which changes need a restart */
    private final String started;
    private boolean modsChanged;
    /** A cheat was turned on or off, added, imported or removed: the game reads its cheats when it starts. */
    private boolean cheatsChanged;
    private LinearLayout cheatsList;
    private TextView cheatsStatus;
    /** What the cheats page's status line counts: the listed cheats and how many of them are on. */
    private int cheatsCount, cheatsOn;
    private Button apply;
    private TextView modsStatus, driverStatus;
    private Button rebuildRow, stopMoviesRow;
    private LinearLayout modsList;
    /** The front end's look (dark or light), which the menu follows. */
    private Glass.Look look;

    Sidebar(Game game, String id) {
        this.game = game; this.id = id;
        s = GameSettings.load(game, id);
        started = snapshot(s);
    }

    /** The settings that take effect at once. */
    private static final List<String> LIVE = java.util.Arrays.asList("device_hud", "show_clock", "show_battery", "show_fps", "orientation", "fast_forward_max", "fast_forward_mode", "layout", "popup_size", "popup_place", "pip_size", "pip_place", "touch_controls", "touch_auto_hide", "touch_screen_button", "show_pause_button", "half_res_bottom", "button_mapping", "left_stick", "right_stick", "deadzone", "cursor_speed", "mute", "volume", "skip_cutscenes",
            "motion_enabled", "gyro_sensitivity", "gyro_invert_x", "gyro_invert_y", "gyro_invert_z", "stick_motion", "stick_motion_sensitivity", "stick_motion_gate", "tilt_button", "reverse_tilt_x", "reverse_tilt_y");
    /** The sizes offered for the One screen popup and Picture in picture, in percent (settings.rs POPUP_SIZES, PICTURE_SIZES). */
    private static final int[] POPUP_SIZES = {50, 60, 75, 90, 100}, PICTURE_SIZES = {25, 30, 35, 45, 60};
    /** After a setting, or a section's title, whose change waits for Apply and restart. */
    private static final String AFTER_RESTART = " (after restart)";
    private static final String DRIVERS_PAGE = "GPU driver and shaders";

    /** The settings that need a restart; the live ones are left out (each as its default, the bindings as none). */
    private static String snapshot(GameSettings s) {
        java.util.Map<String, Object> kept = new java.util.HashMap<>();
        for (GameSettings.Setting setting : GameSettings.ALL) if (LIVE.contains(setting.key)) kept.put(setting.key, s.values.put(setting.key, setting.initial));
        java.util.Map<String, String> bound = new java.util.LinkedHashMap<>(s.controllerBindings);
        s.controllerBindings.clear();
        String out = s.json() + "|" + s.textures + "|" + s.driver;
        s.controllerBindings.putAll(bound);
        for (java.util.Map.Entry<String, Object> e : kept.entrySet()) if (e.getValue() == null) s.values.remove(e.getKey()); else s.values.put(e.getKey(), e.getValue());
        return out;
    }

    static final String NAGA_NOTICE = "Robin and Chrom find Naga's Tear the next time you enter the world map, and Recall Fate "
            + "appears in the map menu during battles.\n\nNaga's Tear is experimental.";

    private void notice(String title, String message) {
        AlertDialog d = new AlertDialog.Builder(ui(), game.palette().dialogTheme()).setTitle(title).setMessage(message)
                .setPositiveButton("OK", null).create();
        show(d, false);
    }

    /** Download/3comp_logs, for bug reports (LogExporter). No call into the runtime: works while the game is hung. */
    private void saveLog() {
        toast("Saving the log…");
        new Thread(() -> {
            try { LogExporter.toast(game, "Log saved to " + LogExporter.saveCurrent(game, FlightLog.read(game, id))); }
            catch (Exception e) { android.util.Log.e("Zakuro", "Saving the log", e); LogExporter.toast(game, "Could not save the log: " + e.getMessage()); }
        }, "ExaltDS log").start();
    }

    // ---- updates (UpdatePrompt) ----

    private void checkUpdate() {
        UpdatePrompt.check(game, new UpdatePrompt.Window() {
            @Override public void say(String message) { toast(message); }
            @Override public AlertDialog.Builder question() { return new AlertDialog.Builder(ui(), game.palette().dialogTheme()); }
            @Override public void show(AlertDialog dialog) { Sidebar.this.show(dialog, false); }
        });
    }
    private int px(float v) { return Math.round(v * dp); }
    boolean isOpen() { return open; }
    /** a picker is up: the menu's window may go while the game's activity is stopped */
    private boolean picking;

    // ---- open and close ----

    void open() {
        if (open || game.isFinishing() || game.isDestroyed()) return;
        open = true; handedOff = false;
        s = GameSettings.load(game, id);
        game.useLiveSettings(s); // what the picker changed since the game started
        game.command(Game.PAUSE);
        root = null;
        showDialog();
        show(main);
        if (!android.animation.ValueAnimator.areAnimatorsEnabled()) return;
        panel.setTranslationX(-panelWidth());
        panel.animate().translationX(0).setDuration(Glass.GLIDE_MS).setInterpolator(Glass.EASE).start();
        scrim.setAlpha(0f);
        scrim.animate().alpha(1f).setDuration(Glass.GLIDE_MS).setInterpolator(Glass.EASE).start();
        // Only the first group of actions enters with the panel. Lower settings own their disabled alpha.
        for (int i = 0, delay = 0; i < main.getChildCount(); i++) {
            View row = main.getChildAt(i);
            if (!(row instanceof Button)) break;
            if (row.getVisibility() != View.VISIBLE) continue;
            Glass.rise(row, px(10), delay);
            delay = Math.min(100, delay + 15);
        }
    }

    /** Puts the built menu in a window of its own: on the bottom screen when there is one, else over the game. */
    private void showDialog() {
        dialog = newDialog();
        if (root == null) build();
        else if (root.getParent() instanceof ViewGroup) ((ViewGroup) root.getParent()).removeView(root);
        try { prepare(dialog).show(); }
        catch (WindowManager.InvalidDisplayException | WindowManager.BadTokenException refused) {
            android.util.Log.w("Zakuro", "The bottom screen refused the menu", refused);
            if (root.getParent() instanceof ViewGroup) ((ViewGroup) root.getParent()).removeView(root);
            dialog = new Dialog(game, android.R.style.Theme_Translucent_NoTitleBar_Fullscreen);
            panel.getLayoutParams().width = panelWidth();
            prepare(dialog).show();
        }
        Window w = dialog.getWindow();
        if (android.os.Build.VERSION.SDK_INT >= 33 && !(dialog instanceof Presentation))
            dialog.getOnBackInvokedDispatcher().registerOnBackInvokedCallback(android.window.OnBackInvokedDispatcher.PRIORITY_DEFAULT, this::back);
        w.setDecorFitsSystemWindows(false);
        if (w.getInsetsController() != null) {
            w.getInsetsController().hide(WindowInsets.Type.systemBars());
            w.getInsetsController().setSystemBarsBehavior(WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
        }
    }

    private Dialog prepare(Dialog d) {
        press = new Palette.Press();
        d.setContentView(root);
        d.setOnKeyListener((x, code, e) -> key(code, e));
        d.setOnDismissListener(x -> {
            if (dialog != d) return;
            dialog = null;
            press = null;
            dismissChild();
            closing = false;
            // A picker can take the window away. Its result puts the sidebar back without resuming the game.
            if (!open || picking) return;
            if (busy && !game.isFinishing() && !game.isDestroyed()) {
                showDialog();
                return;
            }
            open = false;
            if (!busy && !handedOff) game.command(Game.RESUME);
        });
        Window w = d.getWindow();
        w.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
        w.setLayout(-1, -1);
        w.addFlags(WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN | WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS);
        if (d instanceof Presentation) w.addFlags(WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE);
        w.getAttributes().layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS;
        return d;
    }

    /** Starts a picker (on the main screen); the menu comes back when its result arrives. */
    private void launch(Intent intent, int request) {
        picking = true;
        try { game.startActivityForResult(intent, request); }
        catch (RuntimeException e) { picking = false; throw e; }
    }

    /** The display of the bottom screen on a dual-screen device, where the menu goes so that it is within reach; null on one screen. */
    private Display bottom() { return game.bottomDisplay(); }

    private Dialog newDialog() {
        int theme = android.R.style.Theme_Translucent_NoTitleBar_Fullscreen;
        Display display = bottom();
        if (display != null) {
            Presentation presentation = new Presentation(game, display, theme);
            // a window of the second display; show() falls back to the main screen when the display refuses it
            return presentation;
        }
        return new Dialog(game, theme);
    }

    /** The panel is a strip of the main screen, and the whole bottom screen when the menu is there. */
    private int panelWidth() {
        Display display = bottom();
        if (display == null || !(dialog instanceof Presentation)) return Math.min(px(360), game.getWindowManager().getCurrentWindowMetrics().getBounds().width());
        android.util.DisplayMetrics metrics = new android.util.DisplayMetrics();
        display.getRealMetrics(metrics);
        return metrics.widthPixels;
    }

    /**
     * Shows a dialog the menu opened. Made from the menu's window on the bottom screen, it has to be a window of that
     * kind (a presentation, type 2037 as WindowManager defines it): an ordinary dialog's window is refused there. Like
     * the menu's, it takes no input focus there (see onKey).
     */
    private boolean show(AlertDialog d, boolean destructive) {
        if (game.isFinishing() || game.isDestroyed()) return false;
        if (dialog instanceof Presentation) {
            d.getWindow().setType(TYPE_PRESENTATION);
            d.getWindow().addFlags(WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE);
        }
        try { d.show(); }
        catch (WindowManager.InvalidDisplayException | WindowManager.BadTokenException e) {
            android.util.Log.w("Zakuro", "Menu dialog lost its window", e);
            return false;
        }
        child = d;
        game.palette().dialog(d, destructive);
        // Without input focus nothing in the dialog is focused, so A (see navigate) would do nothing until a d-pad
        // press. A list's first entry starts focused; buttons don't, so A never confirms what it hasn't shown.
        android.widget.ListView list = d.getListView();
        if (dialog instanceof Presentation && list != null) list.post(() -> { if (list.requestFocusFromTouch()) list.setSelection(0); });
        return true;
    }

    /** The child window, which also receives forwarded keys on a second display. */
    private Dialog child;

    /**
     * Keys for the menu on the bottom screen, which Game passes on. The menu's windows there take no input focus: a
     * focusable window that is touched makes the bottom screen the one keys go to, and it stays so after the menu closes,
     * so the controller and Back would reach the bottom screen's own app instead of the game. Without focus, the
     * framework moves no focus between rows either; this does. On one screen the menu's window has the keys itself.
     */
    boolean onKey(KeyEvent e) {
        if (!open || !(dialog instanceof Presentation)) return false;
        int code = e.getKeyCode();
        boolean up = e.getAction() == KeyEvent.ACTION_UP && !e.isCanceled();
        if (child != null && child.isShowing()) {
            View tree = child.getWindow().getDecorView();
            // as Back on a focused dialog: a dialog made not cancelable keeps it
            if (code == KeyEvent.KEYCODE_BACK || code == KeyEvent.KEYCODE_BUTTON_B) { if (up) child.onBackPressed(); return true; }
            return navigate(tree, e);
        }
        child = null;
        if (code == KeyEvent.KEYCODE_BUTTON_A) return navigate(root, e);
        if (key(code, e)) return true;
        return navigate(root, e);
    }

    /** Hands a key to the focused view of a window that has no input focus; moves the focus on the d-pad. */
    private boolean navigate(View tree, KeyEvent e) {
        View focused = tree.findFocus();
        int code = e.getKeyCode();
        // A confirms like the d-pad's centre (a list's item, a button, a check box)
        KeyEvent sent = code == KeyEvent.KEYCODE_BUTTON_A
                ? new KeyEvent(e.getDownTime(), e.getEventTime(), e.getAction(), KeyEvent.KEYCODE_DPAD_CENTER, e.getRepeatCount(), e.getMetaState(), e.getDeviceId(), e.getScanCode(), e.getFlags(), e.getSource())
                : e;
        if (focused != null && tree.dispatchKeyEvent(sent)) return true;
        int direction;
        switch (code) {
            case KeyEvent.KEYCODE_DPAD_UP: direction = View.FOCUS_UP; break;
            case KeyEvent.KEYCODE_DPAD_DOWN: direction = View.FOCUS_DOWN; break;
            case KeyEvent.KEYCODE_DPAD_LEFT: direction = View.FOCUS_LEFT; break;
            case KeyEvent.KEYCODE_DPAD_RIGHT: direction = View.FOCUS_RIGHT; break;
            default: return code == KeyEvent.KEYCODE_BUTTON_A || code == KeyEvent.KEYCODE_DPAD_CENTER;
        }
        if (e.getAction() != KeyEvent.ACTION_DOWN) return true;
        View next = focused == null ? null : focused.focusSearch(direction);
        if (next != null) next.requestFocusFromTouch();
        // out of touch mode, where this window stays as it gets no keys itself, and where buttons take no focus
        else if (focused == null) tree.requestFocusFromTouch();
        return true;
    }

    private static final int TYPE_PRESENTATION = 2037; // WindowManager.LayoutParams.TYPE_PRESENTATION, which is not in the SDK

    /** What dialogs the menu opens are made from: its own window's context, so that they appear on the screen it is on. */
    private android.content.Context ui() { return dialog != null ? dialog.getContext() : game; }

    private void dismissChild() {
        if (child != null) { child.dismiss(); child = null; }
    }

    void dismissNow() {
        open = false;
        dismissChild();
        if (dialog != null) dialog.dismiss();
    }

    /** The edge swipe steps out of an open dialog first, as Back does. */
    void swipedAway() {
        if (child != null && child.isShowing()) child.onBackPressed();
        else close();
    }

    /** Closes the panel; the game resumes unless an action hands the pause to a dialog of its own. */
    void close() { close(false); }
    private void close(boolean handOff) {
        if (!open || dialog == null || closing || picking) return;
        if (busy) { toast("Wait for the current operation to finish."); return; }
        closing = true;
        handedOff = handOff;
        Dialog d = dialog;
        if (!Glass.canAnimate(panel)) { d.dismiss(); return; }
        scrim.animate().alpha(0f).setDuration(Glass.QUICK_MS).setInterpolator(Glass.EASE).start();
        panel.animate().translationX(-panelWidth()).setDuration(Glass.QUICK_MS).setInterpolator(Glass.EASE)
                .withEndAction(d::dismiss).start();
    }

    private Palette.Press press;
    private boolean key(int code, KeyEvent e) {
        boolean up = e.getAction() == KeyEvent.ACTION_UP && !e.isCanceled();
        if (code == KeyEvent.KEYCODE_BACK || code == KeyEvent.KEYCODE_BUTTON_B) { if (up) back(); return true; }
        if (code == KeyEvent.KEYCODE_BUTTON_MODE || code == KeyEvent.KEYCODE_BUTTON_START || code == KeyEvent.KEYCODE_BUTTON_THUMBR) { if (up) close(); return true; }
        if (code == KeyEvent.KEYCODE_BUTTON_A) {
            if (dialog != null && press.released(dialog, e)) dialog.getCurrentFocus().performClick();
            return true;
        }
        // X does what a hold does: it takes away the pointed-at action's own buttons
        if (code == KeyEvent.KEYCODE_BUTTON_X && bindings.getVisibility() == View.VISIBLE) {
            if (up && dialog != null && dialog.getCurrentFocus() != null) dialog.getCurrentFocus().performLongClick();
            return true;
        }
        if (code == KeyEvent.KEYCODE_BUTTON_L1 || code == KeyEvent.KEYCODE_BUTTON_R1) {
            if (up) scroll.pageScroll(code == KeyEvent.KEYCODE_BUTTON_L1 ? View.FOCUS_UP : View.FOCUS_DOWN);
            return true;
        }
        return false;
    }

    // a running job keeps its page, where its progress is; close() says to wait
    private void back() { if (main.getVisibility() == View.VISIBLE || busy) close(); else show(main); }

    private void show(LinearLayout page) {
        if (page != main) finishRows();
        // back on the main page: rebuild it, so rows that depend on an import (feet, HD textures) are current
        if (page == main && main.getVisibility() != View.VISIBLE) { main.removeAllViews(); buildMain(); refreshApply(); }
        for (LinearLayout p : new LinearLayout[]{main, mods, drivers, cheats, bindings}) p.setVisibility(p == page ? View.VISIBLE : View.GONE);
        if (page == mods) refreshMods();
        if (page == bindings) fillBindings();
        if (page == cheats) refreshCheats();
        if (page == drivers) refreshDrivers();
        scroll.scrollTo(0, 0);
        View first = null;
        for (int i = 0; i < page.getChildCount() && first == null; i++) {
            View v = page.getChildAt(i);
            if (v.getVisibility() == View.VISIBLE && v.isFocusable() && v.isEnabled()) first = v;
        }
        if (first != null) { View f = first; f.post(f::requestFocusFromTouch); } // the Thor stays in touch mode; plain requestFocus shows no ring
    }

    private void finishRows() {
        for (int i = 0; i < main.getChildCount() && main.getChildAt(i) instanceof Button; i++)
            Glass.finishRise(main.getChildAt(i));
    }

    // ---- layout ----

    private void build() {
        look = Glass.look(game);
        dp = ui().getResources().getDisplayMetrics().density;
        // a swipe in from an edge closes the menu, as it opened it (the bottom screen has no system back gesture); watched, not swallowed
        EdgeSwipe swipe = new EdgeSwipe(dp, game::edgeSwipe);
        root = new FrameLayout(ui()) {
            @Override public boolean dispatchTouchEvent(MotionEvent e) { swipe.onTouch(e, getWidth()); return super.dispatchTouchEvent(e); }
            @Override protected void onDetachedFromWindow() {
                if (this == root) {
                    finishRows();
                    panel.animate().cancel(); panel.setTranslationX(0f);
                    scrim.animate().cancel(); scrim.setAlpha(1f);
                }
                super.onDetachedFromWindow();
            }
        };
        scrim = new View(ui());
        scrim.setBackgroundColor(0x99000000);
        scrim.setOnClickListener(v -> close());
        root.addView(scrim, new FrameLayout.LayoutParams(-1, -1));

        panel = new LinearLayout(ui());
        panel.setOrientation(LinearLayout.VERTICAL);
        GradientDrawable bg = new GradientDrawable(GradientDrawable.Orientation.TOP_BOTTOM, new int[]{look.panelTop(), look.panelBottom()});
        float r = px(18);
        bg.setCornerRadii(new float[]{0, 0, r, r, r, r, 0, 0});
        bg.setStroke(Math.max(1, px(1)), look.edge);
        panel.setBackground(bg);
        panel.setClipToOutline(true);
        panel.setClickable(true);
        root.addView(panel, new FrameLayout.LayoutParams(panelWidth(), -1, Gravity.START));

        String name = Glass.APP_NAME;
        TextView title = text(name, 22, look.ink);
        title.setTypeface(Glass.font(game, Glass.SEMIBOLD));
        String version = "  " + Glass.shownVersion(game);
        android.text.SpannableString ss = new android.text.SpannableString(name + version);
        // the version after the name, small and muted
        ss.setSpan(new android.text.style.RelativeSizeSpan(0.55f), name.length(), ss.length(), 0);
        ss.setSpan(new android.text.style.ForegroundColorSpan(look.muted), name.length(), ss.length(), 0);
        title.setText(Glass.withMark(game, ss));
        title.setPadding(0, 0, 0, 0);
        // the game's wordmark on the right, beside the X (read from the game's own file; absent until it is read, or where it can't be)
        ImageView logo = new ImageView(ui());
        logo.setScaleType(ImageView.ScaleType.FIT_END);
        logo.setVisibility(View.GONE);
        EmblemGames.Entry entry = EmblemGames.entry(id);
        logo.setContentDescription(entry != null ? entry.name : id);
        LinearLayout head = new LinearLayout(ui());
        head.setOrientation(LinearLayout.HORIZONTAL);
        head.setGravity(Gravity.CENTER_VERTICAL);
        head.setPadding(px(20), px(14), px(60), px(4));
        head.addView(title);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, px(28), 1f);
        lp.setMargins(px(16), px(2), 0, 0); // a little below the name's centre, within the row
        head.addView(logo, lp);
        FrameLayout header = new FrameLayout(ui());
        header.addView(head, new FrameLayout.LayoutParams(-1, -2));
        // closes the menu without a swipe
        ImageView x = new ImageView(ui());
        x.setImageDrawable(new Glyph(Glyph.Kind.CLOSE, look.ink, look.tileEdge));
        x.setBackground(focusBg());
        x.setContentDescription("Close the menu");
        x.setOnClickListener(v -> close());
        x.setPadding(px(6), px(6), px(6), px(6));
        FrameLayout.LayoutParams xp = new FrameLayout.LayoutParams(px(48), px(48), Gravity.TOP | Gravity.END);
        xp.setMargins(0, px(10), px(10), 0);
        header.addView(x, xp);
        panel.addView(header, new LinearLayout.LayoutParams(-1, -2));
        new Thread(() -> {
            android.graphics.Bitmap found = EmblemGames.isAwakening(id) ? Logo.load(game, id) : CartArt.banner(game, id);
            // an opaque banner picture (no logo in the banner) is no wordmark: the name alone then
            android.graphics.Bitmap mark = found != null && found.hasAlpha() ? found : null;
            if (mark != null) game.runOnUiThread(() -> { Glass.showMark(logo, look, mark); logo.setVisibility(View.VISIBLE); });
        }, "exalt-logo").start();
        View accent = new View(ui());
        GradientDrawable ab = new GradientDrawable();
        ab.setColor(look.cursor); ab.setCornerRadius(px(2));
        accent.setBackground(ab);
        LinearLayout.LayoutParams alp = new LinearLayout.LayoutParams(px(32), px(3));
        alp.setMargins(px(20), px(2), 0, px(8));
        panel.addView(accent, alp);

        main = column(); mods = column(); drivers = column(); cheats = column(); bindings = column();
        bindings.setVisibility(View.GONE);
        LinearLayout pages = column();
        pages.addView(main); pages.addView(mods); pages.addView(drivers); pages.addView(cheats); pages.addView(bindings);
        scroll = new ScrollView(ui());
        Glass.fadeEdges(scroll);
        scroll.setVerticalScrollBarEnabled(false);
        scroll.addView(pages);
        panel.addView(scroll, new LinearLayout.LayoutParams(-1, 0, 1f));
        buildMain(); buildMods(); buildDrivers(); buildCheats();
        refreshApply();
    }

    private void buildMain() {
        apply = row("Apply and restart", Glyph.Kind.APPLY, v -> restart(false, false));
        apply.setTextColor(look.cursor);
        apply.setTypeface(Glass.font(game, Glass.SEMIBOLD));
        main.addView(apply);
        main.addView(row("Resume", Glyph.Kind.RESUME, v -> close()));
        main.addView(row("Quick Save", Glyph.Kind.QUICK_SAVE, v -> { game.saveState(0); close(true); }));
        main.addView(row("Quick Load", Glyph.Kind.QUICK_LOAD, v -> { close(true); game.confirmLoad(); }));
        main.addView(row("Save to slot", Glyph.Kind.SLOT_SAVE, v -> { close(true); game.slotMenu(true); }));
        main.addView(row("Load from slot", Glyph.Kind.SLOT_LOAD, v -> { close(true); game.slotMenu(false); }));
        main.addView(row("Export saves", Glyph.Kind.EXPORT, v -> exportSaves()));
        main.addView(row("Import saves", Glyph.Kind.IMPORT, v -> importSaves()));
        main.addView(divider());

        // performance monitor: live
        main.addView(label("Overlays"));
        TextView perfLabel = label("Performance monitor: " + Exalt.PERF_LEVELS[Exalt.perfLevel(game)]);
        main.addView(perfLabel);
        SeekBar perf = seek(Exalt.PERF_LEVELS.length - 1, Exalt.perfLevel(game));
        perf.setContentDescription("Performance monitor");
        perf.setStateDescription(Exalt.PERF_LEVELS[perf.getProgress()]);
        perf.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar b, int p, boolean user) {
                perfLabel.setText("Performance monitor: " + Exalt.PERF_LEVELS[p]);
                b.setStateDescription(Exalt.PERF_LEVELS[p]);
                Exalt.setPerfLevel(game, p);
                game.setPerfLevel(p);
            }
            @Override public void onStartTrackingTouch(SeekBar b) { }
            @Override public void onStopTrackingTouch(SeekBar b) { }
        });
        main.addView(perf, new LinearLayout.LayoutParams(-1, px(40)));
        // the device HUD (time, battery, network) on the bottom screen: live; the picture moves down for it at the next start
        CheckBox clock = check("Clock", s.flag("show_clock"), on -> live("show_clock", on));
        CheckBox battery = check("Battery level", s.flag("show_battery"), on -> live("show_battery", on));
        main.addView(check("Device HUD", s.flag("device_hud"), on -> {
            s.values.put("device_hud", on);
            try { s.save(game); } catch (Exception e) { toast("Could not save: " + e.getMessage()); }
            game.setDeviceHud(on);
            refreshApply();
            coveredByHud(clock, "Clock", on);
            coveredByHud(battery, "Battery level", on);
        }));
        coveredByHud(clock, "Clock", s.flag("device_hud"));
        coveredByHud(battery, "Battery level", s.flag("device_hud"));
        main.addView(clock);
        main.addView(battery);
        main.addView(check("Detailed FPS and frame times", s.flag("show_fps"), on -> live("show_fps", on)));
        main.addView(divider());

        // the screens' layout and the on-screen controls: live, and kept by Game for the next start
        screens = column();
        main.addView(screens);
        fillScreens();
        if (!GameSettings.hasSecondDisplay(game)) main.addView(choiceRow(GameSettings.setting("orientation").label, "orientation"));
        else main.addView(check("Bottom screen on the second display" + AFTER_RESTART, s.flag("dual_display"), on -> { s.values.put("dual_display", on); save(); }));
        main.addView(divider());
        main.addView(label("Touch controls"));
        main.addView(check("On-screen controls", s.flag("touch_controls"), on -> touchSwitch("touch_controls", on)));
        main.addView(check("Hide them while a controller is connected", s.flag("touch_auto_hide"), on -> touchSwitch("touch_auto_hide", on)));
        main.addView(check("Touch screen button (One screen)", s.flag("touch_screen_button"), on -> touchSwitch("touch_screen_button", on)));
        editTouch = row("Edit touch controls", v -> { close(true); game.editTouchControls(); });
        editTouch.setVisibility(game.hasTouchControls() ? View.VISIBLE : View.GONE);
        main.addView(editTouch);
        main.addView(row("Reset touch control layout (all games)", v -> confirm("Reset touch controls?",
                "Resets the position, size and opacity for every game.", "Reset",
                () -> { game.resetTouchLayout(); toast("Touch controls reset."); })));
        main.addView(check("Show pause button", s.flag("show_pause_button"), on -> { game.usePauseButton(on); mirror("show_pause_button"); }));
        main.addView(check("Never miss a quick tap" + AFTER_RESTART, s.flag("latch_short_presses"), on -> { s.values.put("latch_short_presses", on); save(); }));
        main.addView(divider());

        main.addView(label("Controller"));
        main.addView(row("Button mapping", v -> show(bindings)));
        main.addView(check("Swap A/B and X/Y on a controller", s.swapsFaceButtons(), on -> { s.swapFaceButtons(on); controlsChanged(); }));
        main.addView(choiceRow("Left stick", "left_stick"));
        main.addView(choiceRow("Right stick", "right_stick"));
        main.addView(numberRow("Stick dead zone", "deadzone", GameSettings.DEADZONES, GameSettings.DEADZONE_NAMES));
        main.addView(numberRow("Touch cursor speed", "cursor_speed", GameSettings.CURSOR_SPEEDS, GameSettings.CURSOR_SPEED_NAMES));
        // Gen 7 Pokemon: Start jumps a cutscene to its end (oras-mods' overrides-gen7-skip)
        if (EmblemGames.isGen7(id)) main.addView(check("Skip cutscenes with Start", s.flag("skip_cutscenes"), on -> { s.values.put("skip_cutscenes", on); controlsChanged(); }));
        main.addView(divider());

        addMotion();
        main.addView(divider());

        // fast forward (the triggers, or the on-screen button): live
        main.addView(label("Fast Forward"));
        String[] tops = {"2×", "3×"};
        Button top = row("", null);
        top.setText("Max speed: " + tops[fastForwardMax() - FAST_FORWARD_LOWEST_MAX] + "  ▾");
        top.setOnClickListener(v -> choose("Max speed", tops, fastForwardMax() - FAST_FORWARD_LOWEST_MAX, i -> {
            s.values.put("fast_forward_max", i + FAST_FORWARD_LOWEST_MAX); fastForwardChanged(); top.setText("Max speed: " + tops[i] + "  ▾");
        }));
        main.addView(top);
        String[] modes = {"Toggle (press to step)", "Hold"};
        Button mode = row("", null);
        mode.setText("Trigger: " + modes[fastForwardHold() ? 1 : 0] + "  ▾");
        mode.setOnClickListener(v -> choose("Trigger", modes, fastForwardHold() ? 1 : 0, i -> {
            s.values.put("fast_forward_mode", i == 1 ? "hold" : "toggle"); fastForwardChanged(); mode.setText("Trigger: " + modes[i] + "  ▾");
        }));
        main.addView(mode);
        main.addView(divider());

        main.addView(label("Audio"));
        main.addView(check("Mute game audio", s.flag("mute"), on -> live("mute", on)));
        main.addView(numberRow("Game volume", "volume", GameSettings.VOLUMES, GameSettings.VOLUME_NAMES));
        main.addView(check("Keep sound in step with the picture" + AFTER_RESTART, s.flag("audio_queue_managed"), on -> { s.values.put("audio_queue_managed", on); save(); }));
        main.addView(check("Low-latency sound output" + AFTER_RESTART, s.flag("low_latency_audio"), on -> { s.values.put("low_latency_audio", on); save(); }));
        main.addView(divider());

        // what EmblemDS adds to the game, as the picker's Options window groups it
        main.addView(label("Enhancements" + AFTER_RESTART));
        // EmblemDS's Awakening-only options (overrides and layers at Awakening's addresses); 16:9, combat and HD movies
        // are each game's own, shown where its entry has them
        boolean awakening = EmblemGames.isAwakening(id);
        EmblemGames.Entry entry = EmblemGames.entry(id);
        if (entry != null && entry.combat.length > 0) {
            String[] speeds = new String[entry.combat.length + 1];
            speeds[0] = "30 fps (original)";
            for (int i = 0; i < entry.combat.length; i++) speeds[i + 1] = entry.combat[i][0];
            Button combat = row("", null);
            combat.setText("Combat: " + speeds[Exalt.combat(s, entry)] + "  ▾");
            combat.setOnClickListener(v -> choose("Combat", speeds, Exalt.combat(s, entry), i -> {
                Exalt.setCombat(s, entry, i); save(); combat.setText("Combat: " + speeds[i] + "  ▾");
            }));
            main.addView(combat);
        }
        if (entry != null && entry.wide != null) main.addView(check("16:9 widescreen", Exalt.wide(s, entry), on -> { Exalt.setWide(s, entry, on); save(); }));
        Exalt.Layer feet = Exalt.feet(game, id);
        CheckBox feetBox = check("Feet on the ground (feet mod)", feet != null && feet.on, on -> {
            Exalt.Layer f = Exalt.feet(game, id);
            if (f != null) { Exalt.setOn(game, id, f.name, on); modsChanged = true; refreshApply(); }
        });
        if (feet == null) { feetBox.setEnabled(false); feetBox.setAlpha(0.45f); feetBox.setText("Feet mod: import it in Mods / textures"); }
        if (awakening) main.addView(feetBox);
        // Naga's Tear: offers the relic to campaigns that don't have it yet (Robin and Chrom's scene on the world map).
        // A campaign that has it keeps it in its save; turning this off only stops offering it.
        Exalt.Layer naga = Exalt.naga(game, id);
        CheckBox nagaBox = check("Naga's Tear (experimental)", naga != null && naga.on, on -> {
            Exalt.Layer n = Exalt.naga(game, id);
            if (n != null) { Exalt.setOn(game, id, n.name, on); modsChanged = true; refreshApply(); }
            if (on) notice("Naga's Tear", NAGA_NOTICE);
        });
        if (naga == null) { nagaBox.setEnabled(false); nagaBox.setAlpha(0.45f); nagaBox.setText("Naga's Tear: set it up from the start page"); }
        if (awakening) main.addView(nagaBox);
        // SpotPass bonuses (exalt-mods' bonus_box.c): Nintendo's servers are gone, so the Bonus Box gets everything they
        // delivered. A save keeps what it received when this goes off.
        if (awakening) main.addView(check("Unlock bonus box content", s.flag("bonus_box"), on -> { s.values.put("bonus_box", on); save(); }));
        boolean pack = hasPack();
        CheckBox hd = check("HD textures", pack && s.textures, on -> { s.textures = on; save(); });
        if (!pack) { hd.setEnabled(false); hd.setAlpha(0.45f); hd.setText("HD textures: import a pack in Mods / textures"); }
        main.addView(hd);
        // (Recall Fate is chosen from the game's own map menu; "Replace native game code" is left out for now: setup
        // builds the game code on the device)
        main.addView(row("Mods / textures", Glyph.Kind.MODS, v -> show(mods)));
        main.addView(row("Cheats", Glyph.Kind.CHEATS, v -> show(cheats)));
        main.addView(divider());

        // the resolution and the half-res bottom screen apply at once (Game.useResolution); the driver page says its own
        main.addView(label("Graphics"));
        String[] scales = {"1× (native)", "2×", "3×", "4×"};
        CheckBox halfBottom = check("Half-res bottom screen", s.flag("half_res_bottom"), on -> {
            s.values.put("half_res_bottom", on); save(); game.useResolution(s.resolution, on);
        });
        Button res = row("", null);
        res.setText("Resolution: " + scales[s.resolution - 1] + "  ▾");
        res.setOnClickListener(v -> choose("Resolution", scales, s.resolution - 1, i -> {
            if (i + 1 == s.resolution) return; // the same one again: no new renderer
            s.resolution = i + 1; save(); res.setText("Resolution: " + scales[i] + "  ▾"); halvesAt(halfBottom, s.resolution);
            game.useResolution(s.resolution, s.flag("half_res_bottom"));
        }));
        main.addView(res);
        halvesAt(halfBottom, s.resolution);
        main.addView(halfBottom);
        main.addView(row(DRIVERS_PAGE, Glyph.Kind.GPU, v -> show(drivers)));
        main.addView(divider());

        frameGeneration = column();
        fillFrameGeneration();
        main.addView(frameGeneration);
        main.addView(divider());

        main.addView(label("System" + AFTER_RESTART));
        main.addView(check("New 3DS mode", s.flag("new_3ds"), on -> { s.values.put("new_3ds", on); save(); }));
        main.addView(divider());

        main.addView(label("App"));
        if (Exalt.is(game) && ExaltTelemetry.available(game))
            main.addView(check("Share anonymous diagnostics", ExaltTelemetry.enabled(game), on -> {
                ExaltTelemetry.setConsent(game, on);
                game.telemetry(on);
            }));
        main.addView(row("Save diagnostic log", Glyph.Kind.LOG, v -> saveLog()));
        if (ExaltUpdater.available(game)) main.addView(row("Check for updates", Glyph.Kind.UPDATE, v -> checkUpdate()));
        main.addView(divider());
        main.addView(label("Game"));
        // no glyph of its own: a blank one keeps its text in line with the rows below
        main.addView(withIcon(row("Rename game", v -> rename()), new ColorDrawable(Color.TRANSPARENT)));
        // restarted from here, not by Game.confirmRestart: switched mods have to be staged first
        main.addView(row("Restart game", Glyph.Kind.RESTART, v -> show(game.restartQuestion(ui())
                .setPositiveButton("Restart", (d, w) -> restart(false, false)).setNegativeButton("Cancel", null).create(), true)));
        main.addView(row("Return to game picker", Glyph.Kind.SWITCH, v -> { close(true); game.confirmPicker(); }));
        main.addView(row("Set up the game again", Glyph.Kind.SETUP, v -> { close(true); game.confirmHome(); }));
        Button quit = row("Quit 3comp", Glyph.Kind.QUIT, v -> { close(true); game.confirmQuit(); });
        quit.setTextColor(look.danger());
        main.addView(quit);
    }

    /**
     * Frame generation (lsfg-vk with the player's own Lossless.dll, LosslessImport). After a restart: the renderer asks
     * for the device features it needs as it starts (hardware.rs render_device).
     */
    private void fillFrameGeneration() {
        frameGeneration.removeAllViews();
        frameGeneration.addView(label("Frame generation" + AFTER_RESTART));
        frameGeneration.addView(check("Frame generation (Lossless Scaling)", s.flag("frame_generation"),
                on -> { LosslessImport.setFrameGeneration(s, on); save(); }));
        frameGeneration.addView(numberRow("Pictures per game picture", "frame_generation_multiplier", LosslessImport.MULTIPLIERS, LosslessImport.MULTIPLIER_NAMES));
        frameGeneration.addView(numberRow("Motion search size", "frame_generation_flow", LosslessImport.FLOWS, LosslessImport.FLOW_NAMES));
        frameGeneration.addView(row("Import Lossless.dll", v -> pick(PICK_LOSSLESS)));
        TextView note = text(LosslessImport.state(game.getFilesDir()) + " " + LosslessImport.HINTS, 12, look.muted);
        note.setPadding(px(20), px(4), px(20), px(12)); // in line with the section's title
        frameGeneration.addView(note);
    }

    /** The handheld's own gyro and accelerometer, and the right stick in their place: live. */
    private void addMotion() {
        main.addView(label("Motion"));
        main.addView(liveCheck("motion_enabled"));
        main.addView(sensitivityRow("gyro_sensitivity"));
        for (String key : new String[] {"gyro_invert_x", "gyro_invert_y", "gyro_invert_z"}) main.addView(liveCheck(key));
        TextView note = text(GameSettings.MOTION_NOTE, 12, look.muted);
        note.setPadding(px(20), px(4), px(20), px(4));
        main.addView(note);

        LinearLayout stick = column();
        stick.addView(sensitivityRow("stick_motion_sensitivity"));
        Button gate = choiceRow(GameSettings.setting("tilt_button").label, "tilt_button");
        stick.addView(switchOver("stick_motion_gate", gate));
        stick.addView(gate);
        for (String key : new String[] {"reverse_tilt_x", "reverse_tilt_y"}) stick.addView(liveCheck(key));
        main.addView(switchOver("stick_motion", stick));
        main.addView(stick);
    }

    /** A live switch under the setting's own name. */
    private CheckBox liveCheck(String key) { return check(GameSettings.setting(key).label, s.flag(key), on -> live(key, on)); }

    /** A live switch whose own settings show only while it is on. */
    private CheckBox switchOver(String key, View shown) {
        shown.setVisibility(s.flag(key) ? View.VISIBLE : View.GONE);
        return check(GameSettings.setting(key).label, s.flag(key), on -> {
            live(key, on);
            shown.setVisibility(on ? View.VISIBLE : View.GONE);
        });
    }

    private Button sensitivityRow(String key) {
        return numberRow(GameSettings.setting(key).label, key, GameSettings.MOTION_SENSITIVITIES, GameSettings.MOTION_SENSITIVITY_NAMES);
    }

    /** A row that chooses a number setting among choices, shown by names (a value set elsewhere shows as it is). */
    private Button numberRow(String title, String key, float[] choices, String[] names) {
        Button b = row("", null);
        b.setText(title + ": " + LosslessImport.name(choices, names, s.number(key)) + "  ▾");
        b.setOnClickListener(v -> choose(title, names, LosslessImport.choice(choices, s.number(key)), i -> {
            if (LIVE.contains(key)) live(key, choices[i]);
            else { s.values.put(key, choices[i]); save(); }
            b.setText(title + ": " + names[i] + "  ▾");
        }));
        return b;
    }

    /** A row that chooses one of a live setting's own choices. */
    private Button choiceRow(String title, String key) {
        String[] choices = GameSettings.setting(key).choices, names = names(choices);
        Button b = row("", null);
        b.setText(title + ": " + SettingsDialog.label((String) s.values.get(key)) + "  ▾");
        b.setOnClickListener(v -> choose(title, names, java.util.Arrays.asList(choices).indexOf(s.values.get(key)), i -> {
            live(key, choices[i]);
            b.setText(title + ": " + names[i] + "  ▾");
        }));
        return b;
    }

    /** A setting the running game takes at once (Game.useLiveSettings), saved for the next start too. */
    private void live(String key, Object value) {
        s.values.put(key, value);
        save();
        game.useLiveSettings(s);
    }

    /** The device HUD shows the time and the battery itself: their own switches are greyed while it is on. */
    private void coveredByHud(CheckBox box, String name, boolean hud) {
        box.setText(hud ? name + " (in the Device HUD)" : name);
        box.setEnabled(!hud);
        box.setAlpha(hud ? 0.45f : 1f);
    }

    // ---- controller bindings ----

    /** The page's rows, built again each time it opens; a row's tag is its action. */
    private void fillBindings() {
        bindings.removeAllViews();
        bindings.addView(backRow("Button mapping"));
        TextView note = text("Hold a row, or press X on it, to clear its buttons.", 12, look.muted);
        note.setPadding(px(20), px(4), px(20), px(8));
        bindings.addView(note);
        for (String target : ControllerBindings.targets(s)) {
            Button b = row("", v -> bind(target));
            b.setTag(target);
            b.setOnLongClickListener(v -> { changeBindings(ControllerBindings.clear(target)); return true; });
            bindings.addView(b);
        }
        bindings.addView(row("Reset controller bindings", v -> confirm("Reset controller bindings?",
                "Clears all button bindings for this game.", "Reset", () -> changeBindings(java.util.Map::clear))));
        labelBindings();
    }

    private void labelBindings() {
        for (int i = 0; i < bindings.getChildCount(); i++) {
            View row = bindings.getChildAt(i);
            if (row.getTag() instanceof String) {
                String target = (String) row.getTag();
                ((Button) row).setText(SettingsDialog.label(target) + " · " + ControllerBindings.keys(s.controllerBindings, target));
            }
        }
    }

    /** On the activity's window, as rename(): the menu on a second display takes no input focus, so hears no buttons. */
    private void bind(String target) {
        if (game.isFinishing() || game.isDestroyed()) return;
        ControllerBindings.capture(game, game.palette().dialogTheme(), target, this::changeBindings, d -> {
            d.show();
            child = d; // goes with the menu
            game.palette().dialog(d, false);
        });
    }

    private void changeBindings(ControllerBindings.Change change) {
        change.to(s.controllerBindings);
        save();
        game.useLiveSettings(s);
        labelBindings();
    }

    /** The layout and, for one that puts the bottom screen over the top one, its size and place. */
    private void fillScreens() {
        screens.removeAllViews();
        screens.addView(label("Screens"));
        if (game.bottomOnSecondDisplay()) {
            TextView note = text("Layouts need both screens on one display.", 12, look.muted);
            note.setPadding(px(20), px(4), px(20), px(4)); // in line with the section's title
            screens.addView(note);
            return;
        }
        String layout = game.layout();
        String[] layouts = game.layoutChoices();
        screens.addView(row("Layout: " + SettingsDialog.label(layout) + "  ▾", v -> choose("Layout", names(layouts),
                java.util.Arrays.asList(layouts).indexOf(layout), i -> { game.useLayout(layouts[i]); mirror("layout"); refillScreens(); })));
        if (layout.equals("one_screen")) insetRows(false);
        if (layout.equals("picture_in_picture")) insetRows(true);
    }

    /** The size and place of the One screen popup, or of Picture in picture. */
    private void insetRows(boolean picture) {
        String sizeKey = picture ? "pip_size" : "popup_size", placeKey = picture ? "pip_place" : "popup_place";
        String what = picture ? "Picture" : "Touch screen";
        int[] sizes = picture ? PICTURE_SIZES : POPUP_SIZES;
        int size = Math.round(s.number(sizeKey));
        String place = (String) s.values.get(placeKey);
        String[] sizeNames = new String[sizes.length];
        int at = -1;
        for (int i = 0; i < sizes.length; i++) { sizeNames[i] = sizes[i] + "%"; if (sizes[i] == size) at = i; }
        int offered = at;
        screens.addView(row(what + " size: " + size + "%  ▾", v -> choose(what + " size", sizeNames, offered, i -> {
            game.useInset(picture, sizes[i], place); mirror(sizeKey); refillScreens();
        })));
        String[] places = Game.INSET_PLACES.toArray(new String[0]);
        screens.addView(row(what + " place: " + SettingsDialog.label(place) + "  ▾", v -> choose(what + " place", names(places),
                Game.INSET_PLACES.indexOf(place), i -> { game.useInset(picture, size, places[i]); mirror(placeKey); refillScreens(); })));
    }

    /** After a choice: the rows for the new layout, with the Layout row lit, where the choice was made. */
    private void refillScreens() {
        fillScreens();
        View first = screens.getChildAt(1);
        if (first != null && first.isFocusable()) first.requestFocusFromTouch();
    }

    private static String[] names(String[] values) {
        String[] out = new String[values.length];
        for (int i = 0; i < values.length; i++) out[i] = SettingsDialog.label(values[i]);
        return out;
    }

    /** A setting Game changed and kept during play, into this copy, so that saving it for the next start keeps it. */
    private void mirror(String key) { s.values.put(key, game.setting(key)); }

    /** Swap A/B and X/Y, and Skip cutscenes, saved and applied at once (Game.useControls). */
    private void controlsChanged() {
        save();
        game.useControls(s.swapsFaceButtons(), s.flag("skip_cutscenes"));
    }

    private void touchSwitch(String key, boolean on) {
        game.useTouchSwitch(key, on);
        mirror(key);
        editTouch.setVisibility(game.hasTouchControls() ? View.VISIBLE : View.GONE);
    }

    /** The lowest top speed offered (settings.rs FAST_FORWARD_LEVELS). */
    private static final int FAST_FORWARD_LOWEST_MAX = 2;
    private int fastForwardMax() { return Math.round(s.number("fast_forward_max")); }
    private boolean fastForwardHold() { return "hold".equals(s.values.get("fast_forward_mode")); }

    private void fastForwardChanged() {
        try { s.save(game); } catch (Exception e) { toast("Could not save: " + e.getMessage()); }
        game.setFastForward(fastForwardMax(), fastForwardHold());
        refreshApply();
    }

    private boolean hasPack() {
        try { return GameSettings.hasTextures(GameImport.active(game, id), id); } catch (Exception e) { return false; }
    }

    private void save() {
        try { s.save(game); } catch (Exception e) { toast("Could not save: " + e.getMessage()); }
        refreshApply();
    }

    private void refreshApply() {
        if (apply == null) return;
        boolean pending = modsChanged || cheatsChanged || !snapshot(s).equals(started);
        apply.setVisibility(pending ? View.VISIBLE : View.GONE);
    }

    /** Saves are written already; mods are linked into place, then the game starts again with the saved settings. */
    /** importSaves: confirms the save import set aside; clearShaders: the game starts with no shader cache (Game.relaunch). */
    private void restart(boolean importSaves, boolean clearShaders) {
        if (busy || closing) return;
        busy = true;
        toast("Restarting…");
        boolean linkMods = modsChanged;
        new Thread(() -> {
            String error = null;
            try {
                Exalt.recoverMovies(GameImport.modsDir(GameImport.active(game, id), id));
                if (linkMods || Exalt.layersDirty(Exalt.layers(game, id))) Exalt.apply(game, id);
                if (importSaves) SaveArchive.confirmImport(game.getFilesDir(), id);
            } catch (Exception e) {
                if (importSaves) discardImport(game.getFilesDir());
                error = e.toString();
            }
            String failed = error;
            game.runOnUiThread(() -> {
                busy = false;
                if (failed != null) { toast("Could not restart: " + failed); return; }
                close(true);
                game.relaunch(clearShaders);
            });
        }, "exalt-apply").start();
    }

    // ---- mods and textures ----

    private void buildMods() {
        mods.addView(backRow("Mods / textures"));
        modsStatus = text("", 14, look.muted);
        modsStatus.setPadding(px(20), px(10), px(20), px(8));
        mods.addView(modsStatus);
        modsList = column();
        mods.addView(modsList);
        mods.addView(row("Import from ZIP", v -> pick(PICK_ZIP)));
        mods.addView(row("Import from folder", v -> pick(PICK_MOD)));
        rebuildRow = row("Rebuild for these mods (5-15 minutes)", v -> { close(true); game.confirmHome("Rebuild for these mods?",
                "Code patches already work, but run slower until rebuilt. The game closes: press Rebuild for these mods on the start screen. It takes 5 to 15 minutes; keep 3comp open and the device charging. Unsaved progress is lost; saves, save states, mods and textures are kept."); });
        mods.addView(rebuildRow);
        mods.addView(row("Remove a mod", v -> removeMod()));
        mods.addView(row("Remove texture pack", v -> removePack()));
        boolean movies = hasMovies();
        if (movies) mods.addView(row("HD movies from your video", v -> pickVideo()));
        if (movies) mods.addView(row("Remove HD movies", v -> removeMovies()));
        if (movies) {
            stopMoviesRow = row("Stop the HD movie import", v -> { });
            // not row's own listener, which does nothing while a job runs
            stopMoviesRow.setOnClickListener(v -> { ExaltMovies.cancel(); importStatus("HD movies: stopping…"); });
            stopMoviesRow.setVisibility(movieImport ? View.VISIBLE : View.GONE);
            mods.addView(stopMoviesRow);
        }
        TextView note = text("Mods: ZIP or 7z as downloaded (several at once is fine) or an extracted folder, holding a romfs folder, code patches (ips) or modpacks. Texture packs (PNGs) add to the installed pack." + (movies ? " HD movies: use your own video of the game's anime movies (disc rip or recording); 3comp finds each one in it, which takes a while." : "") + " Mod changes apply at the next start.", 12, look.muted);
        note.setPadding(px(20), px(8), px(20), px(12));
        mods.addView(note);
    }

    private void refreshMods() {
        modsList.removeAllViews();
        List<Exalt.Layer> layers = Exalt.list(game, id);
        for (Exalt.Layer l : layers)
            modsList.addView(check(l.name, l.on, on -> { Exalt.setOn(game, id, l.name, on); modsChanged = true; refreshApply(); }));
        if (movieImport) return; // the import shows its progress there
        boolean rebuild = Exalt.codePending(game, id);
        rebuildRow.setVisibility(rebuild ? View.VISIBLE : View.GONE);
        modsStatus.setText((layers.isEmpty() ? "No mods imported." : layers.size() + (layers.size() == 1 ? " mod." : " mods."))
                + (rebuild ? "\nCode patches are active. Rebuilding for them is optional." : "")
                + "\nHD texture pack: " + (hasPack() ? (s.textures ? "installed, on" : "installed, off") : "none")
                + (hasMovies() ? "\nHD movies: " + (ExaltMovies.installed(game, id) ? "installed" : "none") : ""));
    }

    /** Whether HD movies know this game's movies (its entry says so). */
    private boolean hasMovies() { return EmblemGames.hasHdMovies(id); }

    private void recallFate() {
        if (!Exalt.is(game)) return;
        int[] turns = game.recallTurns();
        if (turns.length == 0) { toast("Nothing to recall yet. Turns are kept from the next player phase on."); return; }
        String[] names = new String[turns.length];
        for (int i = 0; i < names.length; i++) names[i] = "Turn " + turns[i] + " · Player Phase";
        AlertDialog d = new AlertDialog.Builder(ui(), game.palette().dialogTheme()).setTitle("Recall Fate")
                // the recall first, then a plain close, which resumes the game (a hand-off would leave it paused)
                .setItems(names, (x, i) -> { game.command(Game.RECALL | turns[i] << 4); close(); })
                .setNegativeButton("Cancel", null).create();
        show(d, false);
    }

    private void removeMod() {
        List<Exalt.Layer> layers = Exalt.list(game, id);
        if (layers.isEmpty()) { toast("No mods to remove."); return; }
        String[] names = new String[layers.size()];
        for (int i = 0; i < names.length; i++) names[i] = layers.get(i).name;
        AlertDialog d = new AlertDialog.Builder(ui(), game.palette().dialogTheme()).setTitle("Remove a mod")
                .setItems(names, (x, i) -> {
                    try { Exalt.delete(game, id, names[i]); }
                    catch (IllegalStateException e) { toast(e.getMessage()); return; }
                    modsChanged = true; refreshMods(); refreshApply(); toast("Removed " + names[i] + ".");
                })
                .setNegativeButton("Cancel", null).create();
        show(d, false);
    }

    // ---- cheats ----

    private void buildCheats() {
        cheats.addView(backRow("Cheats"));
        cheatsStatus = text("", 14, look.muted);
        cheatsStatus.setPadding(px(20), px(10), px(20), px(8));
        cheats.addView(cheatsStatus);
        cheats.addView(row("Add a cheat", v -> addCheat()));
        cheats.addView(row("Import a cheat file", v -> pick(PICK_CHEATS)));
        cheats.addView(row("Remove a cheat", v -> removeCheat()));
        cheatsList = column();
        cheats.addView(cheatsList);
        TextView note = text(Cheats.NOTE, 12, look.muted);
        note.setPadding(px(20), px(8), px(20), px(12));
        cheats.addView(note);
    }

    /** The list is read off the main thread: the database is large. */
    private void refreshCheats() {
        cheatsStatus.setText("Reading the cheats…");
        cheatsList.removeAllViews();
        new Thread(() -> {
            List<Cheats.Cheat> list;
            String error = null;
            try { list = Cheats.list(game, id); }
            catch (Exception e) { list = Collections.emptyList(); error = e.getMessage(); }
            List<Cheats.Cheat> found = list;
            String failed = error;
            game.runOnUiThread(() -> { if (open) showCheats(found, failed); });
        }, "exalt-cheats").start();
    }

    private void showCheats(List<Cheats.Cheat> list, String error) {
        cheatsList.removeAllViews();
        cheatsCount = list.size();
        cheatsOn = 0;
        for (Cheats.Cheat cheat : list) {
            if (cheat.on) cheatsOn++;
            CheckBox box = check(cheat.name, cheat.on, checked -> {
                try { Cheats.set(game, id, cheat.name, checked); }
                catch (Exception e) { throw new IllegalStateException(e.getMessage()); }
                cheatsOn += checked ? 1 : -1;
                cheatsStatus.setText(cheatsSummary());
                cheatsChanged = true; refreshApply();
            });
            if (cheat.unsupported != null && !cheat.on) {
                box.setEnabled(false); box.setAlpha(0.45f);
                box.setText(cheat.name + " (can't run: " + cheat.unsupported + ")");
            }
            cheatsList.addView(box);
        }
        cheatsStatus.setText(error != null ? "Could not read the cheats: " + error : cheatsSummary());
    }

    private String cheatsSummary() {
        return cheatsCount == 0 ? "No cheats for this game yet."
                : cheatsCount + (cheatsCount == 1 ? " cheat, " : " cheats, ") + cheatsOn + " on.";
    }

    private void addCheat() {
        LinearLayout form = column();
        form.setPadding(px(20), px(8), px(20), 0);
        EditText name = new EditText(ui());
        name.setHint("Name"); name.setSingleLine(true);
        EditText code = new EditText(ui());
        code.setHint("Code: one 00000000 00000000 per line");
        code.setTypeface(android.graphics.Typeface.MONOSPACE);
        code.setMinLines(3);
        form.addView(name); form.addView(code);
        AlertDialog d = new AlertDialog.Builder(ui(), game.palette().dialogTheme()).setTitle("Add a cheat").setView(form)
                .setPositiveButton("Add", (x, w) -> {
                    try { Cheats.add(game, id, name.getText().toString(), code.getText().toString()); }
                    catch (Exception e) { toast("Not added: " + e.getMessage()); return; }
                    cheatsChanged = true; refreshApply(); refreshCheats();
                })
                .setNegativeButton("Cancel", null).create();
        show(d, false);
    }

    private void removeCheat() {
        new Thread(() -> {
            List<String> names = new ArrayList<>();
            try { for (Cheats.Cheat cheat : Cheats.list(game, id)) if (cheat.mine) names.add(cheat.name); }
            catch (Exception e) { game.runOnUiThread(() -> toast("Could not read the cheats: " + e.getMessage())); return; }
            game.runOnUiThread(() -> {
                if (!open) return;
                if (names.isEmpty()) { toast("Only cheats you added or imported can be removed."); return; }
                String[] items = names.toArray(new String[0]);
                AlertDialog d = new AlertDialog.Builder(ui(), game.palette().dialogTheme()).setTitle("Remove a cheat")
                        .setItems(items, (x, i) -> {
                            try { Cheats.remove(game, id, items[i]); }
                            catch (Exception e) { toast("Not removed: " + e.getMessage()); return; }
                            cheatsChanged = true; refreshApply(); refreshCheats(); toast("Removed " + items[i] + ".");
                        })
                        .setNegativeButton("Cancel", null).create();
                show(d, false);
            });
        }, "exalt-cheats").start();
    }

    private void importCheats(Uri uri) {
        busy = true;
        new Thread(() -> {
            String said;
            boolean imported = false;
            try { said = Cheats.importFrom(game, id, uri); imported = true; }
            catch (Exception e) { said = "Import failed: " + e.getMessage(); }
            String done = said;
            boolean changed = imported;
            game.runOnUiThread(() -> {
                busy = false;
                toast(done);
                if (changed) cheatsChanged = true;
                if (open) { refreshApply(); refreshCheats(); }
            });
        }, "exalt-cheats").start();
    }

    // ---- GPU driver ----

    private Button driverRow;

    private void buildDrivers() {
        drivers.addView(backRow(DRIVERS_PAGE));
        driverRow = row("", v -> chooseDriver());
        drivers.addView(driverRow);
        drivers.addView(row("Import driver ZIP", v -> pick(PICK_DRIVER)));
        driverStatus = text("A driver ZIP holds meta.json and the driver's .so. Import only drivers you trust: they run inside the app. Applies after Apply and restart.", 12, look.muted);
        driverStatus.setPadding(px(20), px(8), px(20), px(12));
        drivers.addView(driverStatus);
        drivers.addView(row("Clear shader cache", v -> clearShaders()));
    }

    /** The game writes its shader cache as it closes, so it is cleared as the game starts again (Game.relaunch). */
    private void clearShaders() {
        show(new AlertDialog.Builder(ui(), game.palette().dialogTheme()).setTitle("Clear the shader cache?")
                .setMessage("The game restarts, and scenes can stutter until its shaders are compiled again. Pending changes apply too. Unsaved progress is lost.")
                .setPositiveButton("Clear and restart", (d, w) -> restart(false, true)).setNegativeButton("Cancel", null).create(), true);
    }

    /**
     * The player's name for the game, shown in the picker; an empty one brings back the game's own. On the activity's
     * window, not the menu's: the menu on a second display takes no typing.
     */
    private void rename() {
        EditText field = new EditText(game);
        field.setSingleLine();
        field.setFilters(new android.text.InputFilter[]{new android.text.InputFilter.LengthFilter(GameSettings.MAX_NAME_LENGTH)});
        field.setText(EmblemGames.shownName(game, id));
        field.selectAll();
        FrameLayout inset = new FrameLayout(game);
        inset.setPadding(px(20), 0, px(20), 0);
        inset.addView(field);
        AlertDialog d = new AlertDialog.Builder(game, game.palette().dialogTheme()).setTitle("Game name").setView(inset)
                .setPositiveButton("OK", (x, w) -> { s.name = field.getText().toString(); save(); toast("Renamed: " + EmblemGames.shownName(game, id) + "."); })
                .setNegativeButton("Cancel", null).create();
        d.getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE);
        d.show();
        game.palette().dialog(d, false);
        field.requestFocus();
    }

    /** The imported GPU drivers: each one's folder name (its uuid) and its name and version. */
    static List<String[]> installedDrivers(Context context) {
        List<String[]> out = new ArrayList<>();
        File[] folders = new File(context.getFilesDir(), "drivers").listFiles(f -> f.isDirectory() && f.getName().matches("[0-9a-fA-F-]{36}"));
        if (folders != null) for (File f : folders) try {
            String library = GameSettings.driverLibrary(f);
            org.json.JSONObject meta = new org.json.JSONObject(new String(java.nio.file.Files.readAllBytes(new File(f, "meta.json").toPath()), java.nio.charset.StandardCharsets.UTF_8));
            out.add(new String[]{f.getName(), meta.optString("name", library) + " " + meta.optString("driverVersion", "")});
        } catch (Exception ignored) { }
        return out;
    }

    private void refreshDrivers() {
        String name = "System driver";
        if (s.flag("custom_driver")) for (String[] d : installedDrivers(game)) if (d[0].equals(s.driver)) name = d[1].trim();
        driverRow.setText("Driver: " + name + "  ▾");
    }

    private void chooseDriver() {
        List<String[]> list = installedDrivers(game);
        String[] names = new String[list.size() + 1];
        names[0] = "System driver";
        int at = 0;
        for (int i = 0; i < list.size(); i++) { names[i + 1] = list.get(i)[1].trim(); if (s.flag("custom_driver") && list.get(i)[0].equals(s.driver)) at = i + 1; }
        choose("GPU driver", names, at, i -> {
            s.values.put("custom_driver", i > 0);
            if (i > 0) s.driver = list.get(i - 1)[0];
            save(); refreshDrivers();
        });
    }

    // ---- file pickers (Game forwards the results) ----

    private void pick(int request) {
        Intent intent = request == PICK_MOD
                ? new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PREFIX_URI_PERMISSION)
                : new Intent(Intent.ACTION_OPEN_DOCUMENT).setType(request == PICK_CODE || request == PICK_ZIP || request == PICK_CHEATS || request == PICK_LOSSLESS ? "*/*" : "application/zip").addCategory(Intent.CATEGORY_OPENABLE).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        // archives are told apart by their first bytes (ZIP or 7z), so no type filter: file managers label them in many ways
        if (request == PICK_ZIP) intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
        try { launch(intent, request); }
        catch (android.content.ActivityNotFoundException e) { toast("No file picker is available."); }
    }

    private void exportSaves() {
        Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT).setType("application/zip").addCategory(Intent.CATEGORY_OPENABLE)
                .putExtra(Intent.EXTRA_TITLE, EmblemGames.saveZipName(id));
        try { launch(intent, EXPORT_SAVES); }
        catch (android.content.ActivityNotFoundException e) { toast("No file picker is available."); }
    }

    private void importSaves() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("*/*").addCategory(Intent.CATEGORY_OPENABLE)
                .putExtra(Intent.EXTRA_MIME_TYPES, new String[]{"application/zip", "application/x-zip-compressed", "application/x-zip", "application/octet-stream"});
        try { launch(intent, IMPORT_SAVES); }
        catch (android.content.ActivityNotFoundException e) { toast("No file picker is available."); }
    }

    /** Writes the in-game saves (the game is paused, and holds the save lock itself) to the chosen ZIP. */
    private void exportTo(Uri uri) {
        busy = true;
        toast("Exporting saves…");
        new Thread(() -> {
            String message;
            try (java.io.OutputStream out = game.getContentResolver().openOutputStream(uri, "wt")) {
                if (out == null) throw new java.io.IOException("Cannot write the chosen file.");
                SaveArchive.exportZip(game.getFilesDir(), id, out);
                message = "Saves exported.";
            } catch (Exception e) { message = "Export failed: " + e.getMessage(); }
            String done = message;
            game.runOnUiThread(() -> { busy = false; toast(done); });
        }, "exalt-saves").start();
    }

    /**
     * Copies the chosen ZIP aside as a draft; once the player confirms, Game.prepareSaves restores it at the next start,
     * before the game opens any save. A draft never confirmed is never restored.
     */
    private void importFrom(Uri uri) {
        busy = true;
        java.io.File files = game.getFilesDir();
        new Thread(() -> {
            String error = null;
            try (java.io.InputStream in = game.getContentResolver().openInputStream(uri)) {
                if (in == null) throw new java.io.IOException("Cannot read the chosen file.");
                java.nio.file.Path draft = SaveArchive.importDraft(files, id);
                try (java.io.OutputStream out = java.nio.file.Files.newOutputStream(draft)) {
                    byte[] buffer = new byte[65536]; long total = 0; int n;
                    while ((n = in.read(buffer)) != -1) {
                        total += n;
                        if (total > SaveArchive.MAX_ZIP_BYTES) throw new java.io.IOException("This file is too large to be a save export.");
                        out.write(buffer, 0, n);
                    }
                }
                SaveArchive.validateImportDraft(files, id);
            } catch (Exception e) {
                error = e.getMessage() == null ? e.toString() : e.getMessage();
                discardImport(files);
            }
            String failed = error;
            game.runOnUiThread(() -> {
                busy = false;
                if (failed != null) { toast("Import failed: " + failed); return; }
                show(new AlertDialog.Builder(ui(), game.palette().dialogTheme()).setTitle("Import saves?")
                        .setMessage("Your current in-game saves are replaced (a recovery copy is kept) and the game restarts. Save states are not touched.")
                        .setPositiveButton("Import and restart", (d, w) -> restart(true, false))
                        .setNegativeButton("Cancel", (d, w) -> discardImport(files))
                        .setOnCancelListener(d -> discardImport(files)).create(), true);
            });
        }, "exalt-saves").start();
    }

    private void discardImport(java.io.File files) {
        try { SaveArchive.discardImport(files, id); }
        catch (java.io.IOException e) { android.util.Log.w("Zakuro", "Discarding a save import draft", e); }
    }

    /** True when the result was one of the sidebar's pickers. */
    // ---- HD movies from the player's video (ExaltMovies) ----

    private void pickVideo() {
        if (busy) { toast("Another import is running."); return; }
        String why = ExaltMovies.unavailable();
        if (why != null) { toast(why); return; }
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("video/*").addCategory(Intent.CATEGORY_OPENABLE)
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        try { launch(intent, PICK_VIDEO); }
        catch (android.content.ActivityNotFoundException e) { toast("No file picker is available."); }
    }

    private void importVideo(Uri uri) {
        busy = true; movieImport = true;
        // not built yet when the picked video comes back to a new process; showMods reads movieImport then
        if (stopMoviesRow != null) stopMoviesRow.setVisibility(View.VISIBLE);
        importStatus("HD movies: starting…");
        ExaltMovies.importInBackground(game, id, uri, new ExaltMovies.Listener() {
            @Override public void status(String text) { importStatus("HD movies: " + text); }

            @Override public void done(String summary, Exception failure) {
                String message = failure == null ? "HD movies imported. " + summary + " Apply and restart to see them."
                        : "HD movie import failed: " + failure.getMessage();
                game.runOnUiThread(() -> {
                    busy = false; movieImport = false;
                    if (stopMoviesRow != null) stopMoviesRow.setVisibility(View.GONE);
                    if (failure == null) modsChanged = true;
                    toast(message);
                    if (open) { refreshMods(); refreshApply(); }
                });
            }
        });
    }

    private void removeMovies() {
        if (busy) { toast("An import is running."); return; }
        if (!ExaltMovies.installed(game, id)) { toast("No HD movies are installed."); return; }
        AlertDialog d = new AlertDialog.Builder(ui(), game.palette().dialogTheme()).setTitle("Remove HD movies")
                .setMessage("Remove the HD movies?")
                .setPositiveButton("Remove", (x, w) -> {
                    try {
                        if (ExaltMovies.remove(game, id)) { modsChanged = true; toast("HD movies removed."); }
                    } catch (java.io.IOException e) { toast(e.getMessage()); }
                    refreshMods(); refreshApply();
                })
                .setNegativeButton("Cancel", null).create();
        show(d, true);
    }

    boolean result(int request, int code, Intent data) {
        if (picking) {
            picking = false;
            // the game puts its bottom screen back when it resumes, over the menu's window: once that is done, the menu's goes on top again
            new android.os.Handler(android.os.Looper.getMainLooper()).post(() -> {
                if (!open || game.isFinishing()) return;
                if (dialog != null) { dialog.setOnDismissListener(null); dialog.dismiss(); } // dismissing is not closing: no resume, the new window follows
                showDialog();
            });
        }
        if (request == PICK_CHEATS) {
            if (code == android.app.Activity.RESULT_OK && data != null && data.getData() != null && !busy) importCheats(data.getData());
            return true;
        }
        if (request == PICK_VIDEO) {
            if (code == android.app.Activity.RESULT_OK && data != null && data.getData() != null && !busy) importVideo(data.getData());
            return true;
        }
        if (request == PICK_LOSSLESS) {
            if (code == android.app.Activity.RESULT_OK && data != null && data.getData() != null && !busy) importLossless(data.getData());
            return true;
        }
        if (request == EXPORT_SAVES || request == IMPORT_SAVES) {
            if (code == android.app.Activity.RESULT_OK && data != null && data.getData() != null && !busy) {
                if (request == EXPORT_SAVES) exportTo(data.getData()); else importFrom(data.getData());
            }
            return true;
        }
        if (request != PICK_MOD && request != PICK_ZIP && request != PICK_DRIVER && request != PICK_CODE) return false;
        if (code != android.app.Activity.RESULT_OK || data == null || busy) return true;
        List<Uri> uris = new ArrayList<>();
        if (data.getClipData() != null) for (int i = 0; i < data.getClipData().getItemCount(); i++) uris.add(data.getClipData().getItemAt(i).getUri());
        else if (data.getData() != null) uris.add(data.getData());
        if (uris.isEmpty()) return true;
        busy = true;
        if (request == PICK_MOD || request == PICK_ZIP) { importPicked(uris, request == PICK_ZIP); return true; }
        Uri uri = uris.get(0);
        toast(request == PICK_CODE ? "Replacing native game code…" : "Importing driver…");
        new Thread(() -> {
            String message;
            try {
                if (request == PICK_CODE) { GameImport.replaceCode(game, id, uri, (bytes, files, name) -> { }); message = "Native game code replaced. Apply and restart to use it."; }
                else { Launcher.installDriver(game, id, uri); message = "Driver imported and selected."; }
            } catch (Exception e) { message = "Import failed: " + e.getMessage(); }
            String done = message;
            game.runOnUiThread(() -> {
                busy = false;
                s = GameSettings.load(game, id); // the driver import saved its choice itself
                if (request == PICK_CODE && !done.startsWith("Import failed")) modsChanged = true; // shows Apply and restart
                toast(done);
                if (open) { refreshDrivers(); refreshApply(); }
            });
        }, "exalt-import").start();
        return true;
    }

    /** Translates the picked Lossless.dll's shaders on a worker (LosslessImport); the Frame generation part then says so. */
    private void importLossless(Uri uri) {
        busy = true;
        toast("Importing Lossless.dll…");
        new Thread(() -> {
            String message;
            try { LosslessImport.install(game, uri); message = LosslessImport.DONE; }
            catch (Exception e) { message = "Import failed: " + e.getMessage(); }
            String done = message;
            game.runOnUiThread(() -> {
                busy = false;
                toast(done);
                if (open) fillFrameGeneration();
            });
        }, "exalt-lossless-import").start();
    }

    private void importStatus(String text) { game.runOnUiThread(() -> { if (modsStatus != null) modsStatus.setText(text); }); }
    /** The picked folder or archives, one after another (ModImport); the clash question as one of the menu's dialogs. */
    private void importPicked(List<Uri> uris, boolean zip) {
        ModImport.start(game, id, uris, zip, new ModImport.Ui() {
            @Override public void status(String text) { importStatus(text); }

            @Override public void askClashes(String message, ModImport.Answer answer) {
                boolean[] chosen = {false};
                AlertDialog d = new AlertDialog.Builder(ui(), game.palette().dialogTheme()).setTitle("Some pictures are already installed")
                        .setMessage(message)
                        .setPositiveButton("Overwrite", (x, w) -> { chosen[0] = true; answer.choose(true); })
                        .setNeutralButton("Skip", (x, w) -> { chosen[0] = true; answer.choose(false); })
                        .setNegativeButton("Cancel", null)
                        // only a button decides: cancelling leaves part of the pack out, and the prompt pops up mid-import, where
                        // a touch outside it or the Duo's edge swipe (which also sends Back) was meant for the menu
                        .setCancelable(false).create();
                d.setOnDismissListener(x -> { if (!chosen[0]) answer.cancel(); });
                if (!show(d, true)) answer.cancel();
            }

            @Override public void finished(List<String> messages, boolean imported, boolean failed) {
                busy = false;
                s = GameSettings.load(game, id); // ModImport switched a new pack on
                if (imported) modsChanged = true;
                // a toast shows two lines: what each of several picks did, or why one failed, must stay readable
                if (messages.size() > 1 || failed) {
                    AlertDialog d = new AlertDialog.Builder(ui(), game.palette().dialogTheme()).setTitle(failed ? "Import finished with problems" : "Import finished")
                            .setMessage(String.join("\n\n", messages)).setPositiveButton("OK", null).create();
                    show(d, false);
                } else toast(String.join("\n", messages));
                if (open) { refreshMods(); refreshApply(); }
            }
        });
    }

    private void removePack() {
        if (!hasPack()) { toast("No texture pack is installed."); return; }
        AlertDialog d = new AlertDialog.Builder(ui(), game.palette().dialogTheme()).setTitle("Remove texture pack")
                .setMessage("Remove every imported HD picture?")
                .setPositiveButton("Remove", (x, w) -> {
                    if (busy) { toast("An import is running."); return; }
                    busy = true;
                    importStatus("Removing the texture pack…");
                    // thousands of pictures, maybe on a microSD card: deleting them takes long enough to freeze the screen
                    new Thread(() -> {
                        String failed = null;
                        try { GameImport.removeTextures(game, id); }
                        catch (Exception e) { failed = "Could not remove the pack: " + e.getMessage(); }
                        String problem = failed;
                        game.runOnUiThread(() -> {
                            busy = false;
                            if (problem == null) { s.textures = false; save(); modsChanged = true; toast("Texture pack removed."); }
                            else toast(problem);
                            if (open) { refreshMods(); refreshApply(); }
                        });
                    }, "exalt-remove-pack").start();
                })
                .setNegativeButton("Cancel", null).create();
        show(d, true);
    }

    // ---- widgets (after Somniel's skin, in ExaltDS colours) ----

    private interface Toggle { void on(boolean v); }
    private interface Choice { void pick(int i); }

    /** A question before something that can't be taken back, as a dialog of the menu. */
    private void confirm(String title, String message, String yes, Runnable then) {
        AlertDialog ask = new AlertDialog.Builder(ui(), game.palette().dialogTheme()).setTitle(title).setMessage(message)
                .setPositiveButton(yes, (d, w) -> then.run()).setNegativeButton("Cancel", null).create();
        if (!show(ask, true)) return;
        // on the second display nothing else brings the d-pad to a dialog's buttons; Cancel starts, so a stray A is safe
        ask.getButton(AlertDialog.BUTTON_POSITIVE).setFocusableInTouchMode(true);
        Palette.focusCancel(ask);
    }

    /** A list to choose from, as a dialog of the menu (a popup's window would take input focus on the bottom screen). */
    private void choose(String title, String[] names, int selected, Choice c) {
        AlertDialog d = new AlertDialog.Builder(ui(), game.palette().dialogTheme()).setTitle(title)
                .setSingleChoiceItems(names, selected, (x, i) -> { c.pick(i); x.dismiss(); })
                .setNegativeButton("Cancel", null).create();
        show(d, false);
    }

    private void toast(String t) { Toast.makeText(game, t, Toast.LENGTH_LONG).show(); }

    private LinearLayout column() { LinearLayout l = new LinearLayout(ui()); l.setOrientation(LinearLayout.VERTICAL); return l; }

    private TextView text(String s, int sp, int color) {
        TextView t = new TextView(ui()); t.setText(s); t.setTextSize(sp); t.setTextColor(color); t.setTypeface(Glass.font(game, Glass.REGULAR)); return t;
    }

    private TextView label(String s) {
        TextView t = text(s, 13, look.muted);
        t.setLetterSpacing(0.02f);
        t.setPadding(px(20), px(8), px(20), 0);
        return t;
    }

    private View divider() {
        View v = new View(ui());
        v.setBackgroundColor(look.tileEdge);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, Math.max(1, px(1)));
        lp.setMargins(px(20), px(6), px(20), px(6));
        v.setLayoutParams(lp);
        return v;
    }

    private LinearLayout.LayoutParams rowParams() {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, -2);
        lp.setMargins(px(8), px(1), px(8), px(1));
        return lp;
    }

    private android.graphics.drawable.Drawable focusBg() {
        return Glass.control(ui(), look, Glass.ROW_RADIUS, false);
    }

    /** A row led by one of the menu's icons. */
    private Button row(String label, Glyph.Kind icon, View.OnClickListener l) {
        return withIcon(row(label, l), new Glyph(icon, look.cursor, look.tileEdge));
    }

    /** A row with an icon at its start. */
    private Button withIcon(Button b, android.graphics.drawable.Drawable icon) {
        icon.setBounds(0, 0, px(30), px(30));
        b.setCompoundDrawables(icon, null, null, null);
        b.setCompoundDrawablePadding(px(12));
        return b;
    }

    private Button row(String label, View.OnClickListener l) {
        Button b = new Button(ui());
        b.setText(label); b.setAllCaps(false); b.setTextSize(16);
        b.setTypeface(Glass.font(game, Glass.MEDIUM));
        b.setTextColor(look.ink);
        b.setGravity(Gravity.CENTER_VERTICAL | Gravity.START);
        b.setPadding(px(14), 0, px(14), 0);
        b.setStateListAnimator(null);
        b.setBackground(focusBg());
        b.setOnClickListener(v -> {
            if (busy || closing || picking) return;
            l.onClick(v);
        });
        b.setMinHeight(px(48));
        b.setLayoutParams(rowParams());
        return b;
    }

    private Button backRow(String title) {
        Button b = row("‹  " + title, v -> show(main));
        b.setTypeface(Glass.font(game, Glass.SEMIBOLD));
        return b;
    }

    /** The half-res bottom screen takes 2x or 4x alone (zakuro_gpu::bottom_scale); at 1x and 3x its box keeps its state, greyed. */
    static void halvesAt(CompoundButton box, int resolution) {
        boolean halves = resolution == 2 || resolution == 4;
        box.setEnabled(halves);
        box.setAlpha(halves ? 1f : 0.45f);
    }

    private CheckBox check(String label, boolean on, Toggle t) {
        CheckBox c = new CheckBox(ui());
        c.setText(label); c.setTextSize(16); c.setTextColor(look.ink); c.setTypeface(Glass.font(game, Glass.REGULAR));
        c.setButtonTintList(android.content.res.ColorStateList.valueOf(look.cursor));
        c.setChecked(on);
        c.setPadding(px(8), 0, px(14), 0);
        c.setBackground(focusBg());
        c.setOnCheckedChangeListener(new CompoundButton.OnCheckedChangeListener() {
            @Override public void onCheckedChanged(CompoundButton button, boolean checked) {
                if (!busy && !closing && !picking) {
                    try { t.on(checked); return; }
                    catch (IllegalStateException e) { toast(e.getMessage()); }
                }
                button.setOnCheckedChangeListener(null);
                button.setChecked(!checked);
                button.setOnCheckedChangeListener(this);
            }
        });
        c.setMinHeight(px(48));
        c.setLayoutParams(rowParams());
        return c;
    }

    private SeekBar seek(int max, int value) {
        SeekBar s = new SeekBar(ui());
        float r = px(3);
        GradientDrawable track = new GradientDrawable(); track.setColor(look.tileEdge); track.setCornerRadius(r);
        GradientDrawable fill = new GradientDrawable(); fill.setColor(look.cursor); fill.setCornerRadius(r);
        android.graphics.drawable.LayerDrawable bar = new android.graphics.drawable.LayerDrawable(new android.graphics.drawable.Drawable[]{
                track, new android.graphics.drawable.ClipDrawable(fill, Gravity.START, android.graphics.drawable.ClipDrawable.HORIZONTAL)});
        bar.setId(0, android.R.id.background); bar.setId(1, android.R.id.progress);
        bar.setLayerHeight(0, px(6)); bar.setLayerHeight(1, px(6));
        bar.setLayerGravity(0, Gravity.CENTER_VERTICAL); bar.setLayerGravity(1, Gravity.CENTER_VERTICAL);
        s.setProgressDrawable(bar);
        GradientDrawable knob = new GradientDrawable(); knob.setShape(GradientDrawable.OVAL); knob.setColor(look.cursor); knob.setStroke(Math.max(1, px(2)), look.onAccent()); knob.setSize(px(18), px(18));
        s.setThumb(knob);
        s.setMax(max); s.setKeyProgressIncrement(1); s.setProgress(value);
        s.setPadding(px(28), px(8), px(28), px(8));
        s.setBackground(focusBg());
        return s;
    }
}
