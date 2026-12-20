package io.github.zakuro.android;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Typeface;
import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;

/**
 * A game's cartridge art for the picker, from the player's own game file (crates/zakuro-android/src/cart_art.rs): its
 * HOME Menu icon and the picture from its HOME Menu banner (the game's logo where the banner has one). Read once,
 * when the game is set up or the first time the picker shows it, and kept in files/emblem/art/&lt;title&gt;. Also
 * paints the cart's label from the icon, the art the HOME Menu shows for the cart: nothing of any game comes with
 * the app, so a game that isn't set up gets a label with just its name.
 */
final class CartArt {
    static { System.loadLibrary("zakuro_android"); }
    private CartArt() { }

    private static native String nativeExtract(String rom, String icon, String banner, String model);

    /**
     * Written once the art is read by this version: its icon, banner picture and, when the banner can be baked, its 3D
     * model (BannerView). Art read by an older version has no marker and is read again, so its model is made.
     */
    private static final String READ_MARK = "read-5";
    private static final String MODEL_FILE = "banner_model.bin";

    static File folder(Context c, String id) { return new File(c.getFilesDir(), "emblem/art/" + id); }

    /** Reads the art from the installed game again (after a new setup). Call off the main thread. */
    static void refresh(Context c, String id) {
        File folder = folder(c, id);
        GameImport.remove(folder);
        String problem = extract(c, id);
        if (problem != null) android.util.Log.w("EmblemDS", "Cart art of " + id + ": " + problem);
    }

    /** Null when written; else why not (logged by the caller). Call off the main thread. */
    static String extract(Context c, String id) {
        File version = EmblemGames.version(c, id);
        if (version == null) return "not installed";
        File rom = new File(version, "game/game.3ds");
        if (!rom.isFile()) return "no game file";
        File folder = folder(c, id);
        if (!folder.isDirectory() && !folder.mkdirs()) return "can't make " + folder;
        String problem = nativeExtract(rom.getPath(), new File(folder, "icon.bin").getPath(), new File(folder, "banner.bin").getPath(),
                new File(folder, MODEL_FILE).getPath());
        if (problem != null) return problem;
        try { new File(folder, READ_MARK).createNewFile(); }
        catch (java.io.IOException e) { return "can't mark the art read: " + e.getMessage(); }
        return null;
    }

    /** The game's icon (48x48), or null before it is read. */
    static Bitmap icon(Context c, String id) { return read(new File(folder(c, id), "icon.bin")); }
    /** The picture from the game's banner, or null (none, or not read yet). */
    static Bitmap banner(Context c, String id) { return read(new File(folder(c, id), "banner.bin")); }
    /** The game's logo from its banner when the banner has one (a picture with transparency, as Echoes'), else null. */
    static Bitmap logo(Context c, String id) {
        Bitmap banner = banner(c, id);
        if (banner == null || (banner.hasAlpha() && !opaque(banner))) return banner;
        banner.recycle();
        return null;
    }
    /** The game's baked banner model (BannerView.read), or null: none (its banner can't be baked), or not read yet. */
    static File model(Context c, String id) {
        File model = new File(folder(c, id), MODEL_FILE);
        return model.isFile() ? model : null;
    }
    static boolean extracted(Context c, String id) { return new File(folder(c, id), READ_MARK).isFile(); }

    /** w, h (little endian), RGBA. */
    private static Bitmap read(File file) {
        try {
            if (!file.isFile() || file.length() > 16L << 20) return null;
            ByteBuffer b = ByteBuffer.wrap(Files.readAllBytes(file.toPath())).order(ByteOrder.LITTLE_ENDIAN);
            int w = b.getInt(), h = b.getInt();
            if (w <= 0 || h <= 0 || w > 2048 || h > 2048 || b.remaining() < (long) w * h * 4) return null;
            int[] pixels = new int[w * h];
            for (int i = 0; i < pixels.length; i++) {
                int r = b.get() & 255, g = b.get() & 255, bl = b.get() & 255, a = b.get() & 255;
                pixels[i] = a << 24 | r << 16 | g << 8 | bl;
            }
            return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888);
        } catch (Exception e) {
            android.util.Log.w("EmblemDS", "Cart art " + file, e);
            return null;
        }
    }

    // ---- the label ----

    static final int LABEL_WIDTH = 512;
    private static final int PAPER = 0xFFF0F0EC, INK = 0xFF1B2238, MUTED = 0xFF6B7287;

    /**
     * The label: the game's HOME Menu icon filling the sticker above a strip with the cartridge's code. aspect is
     * the sticker's width over its height. Without art (not set up) the game's name stands in for the icon.
     */
    static Bitmap label(Context c, EmblemGames.Entry game, String id, float aspect) {
        int w = LABEL_WIDTH, h = Math.round(LABEL_WIDTH / aspect);
        Bitmap label = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(label);
        canvas.drawColor(PAPER);
        Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);

        Bitmap icon = id == null ? null : icon(c, id);
        if (icon != null) {
            try { fillWithIcon(canvas, icon, new RectF(0, 0, w, h * 0.86f)); }
            finally { icon.recycle(); }
        } else {
            RectF art = new RectF(w * 0.07f, h * 0.06f, w * 0.93f, h * 0.76f);
            // the name, as large as fits on up to three lines
            paint.setColor(INK);
            paint.setTypeface(Typeface.create("serif", Typeface.BOLD));
            paint.setTextAlign(Paint.Align.CENTER);
            String name = id == null ? game.name : EmblemGames.shownName(c, id);
            String[] lines = name.replace(": ", ":\n").replace("Fire Emblem ", "Fire Emblem\n").split("\n");
            float base = art.height() / (lines.length + 0.6f), widest = 0f;
            paint.setTextSize(base);
            for (String line : lines) widest = Math.max(widest, paint.measureText(line));
            shrinkText(paint, widest, art.width());
            float size = paint.getTextSize();
            float y = art.centerY() - (lines.length - 1) * size * 0.6f;
            for (String line : lines) { canvas.drawText(line, art.centerX(), y - (paint.ascent() + paint.descent()) / 2, paint); y += size * 1.2f; }
        }

        // bottom: the cart's code on the right
        paint.setColor(INK);
        paint.setTypeface(Typeface.create(Typeface.MONOSPACE, Typeface.BOLD));
        paint.setTextAlign(Paint.Align.RIGHT);
        paint.setTextSize(h * 0.055f);
        paint.setLetterSpacing(0.08f);
        String code = game.code.replace("CTR-P-", "CTR-") + "-" + game.region();
        shrinkText(paint, paint.measureText(code), w * 0.88f);
        canvas.drawText(code, w * 0.94f, h * 0.93f, paint);
        paint.setLetterSpacing(0f);
        if (id == null) {
            paint.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
            paint.setColor(MUTED);
            paint.setTextSize(h * 0.045f);
            canvas.drawText("Not set up", w * 0.94f, h * 0.85f, paint);
        }
        return label;
    }

    /** The blank cart's label, the one that adds a game: plain paper with a large + in a ring. aspect as for label. */
    static Bitmap addLabel(float aspect) {
        int w = LABEL_WIDTH, h = Math.round(LABEL_WIDTH / aspect);
        Bitmap label = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(label);
        canvas.drawColor(PAPER);
        Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        paint.setColor(MUTED);
        paint.setStyle(Paint.Style.STROKE);
        float radius = Math.min(w, h) * 0.26f, cx = w / 2f, cy = h * 0.46f;
        paint.setStrokeWidth(radius * 0.09f);
        canvas.drawCircle(cx, cy, radius, paint);
        paint.setStrokeWidth(radius * 0.16f);
        paint.setStrokeCap(Paint.Cap.ROUND);
        float arm = radius * 0.5f;
        canvas.drawLine(cx - arm, cy, cx + arm, cy, paint);
        canvas.drawLine(cx, cy - arm, cx, cy + arm, paint);
        return label;
    }

    /**
     * The icon (48x48) covering the rectangle, centred, its overflow cut off. Scaled by the smallest whole number
     * that covers it, with no filtering, so its pixels stay even and sharp rather than blurred.
     */
    private static void fillWithIcon(Canvas canvas, Bitmap icon, RectF box) {
        int scale = (int) Math.ceil(Math.max(box.width() / icon.getWidth(), box.height() / icon.getHeight()));
        float w = icon.getWidth() * scale, h = icon.getHeight() * scale;
        RectF to = new RectF(box.centerX() - w / 2, box.centerY() - h / 2, box.centerX() + w / 2, box.centerY() + h / 2);
        Paint pixels = new Paint();
        pixels.setFilterBitmap(false);
        canvas.save();
        canvas.clipRect(box);
        canvas.drawBitmap(icon, null, to, pixels);
        canvas.restore();
    }

    private static boolean opaque(Bitmap b) {
        for (int y = 0; y < b.getHeight(); y += 4) for (int x = 0; x < b.getWidth(); x += 4) if (Color.alpha(b.getPixel(x, y)) < 250) return false;
        return true;
    }

    /** The back's code, mirrored as the model's texture has its stamp (the back is seen through the texture's mirror). */
    static Bitmap backCode(String code) {
        int w = 512, h = 96;
        Bitmap b = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(b);
        canvas.scale(-1, 1, w / 2f, h / 2f);
        Paint paint = new Paint(Paint.ANTI_ALIAS_FLAG);
        paint.setColor(0xFF101012);
        paint.setTypeface(Typeface.create(Typeface.MONOSPACE, Typeface.BOLD));
        paint.setTextAlign(Paint.Align.CENTER);
        paint.setTextSize(h * 0.62f);
        paint.setLetterSpacing(0.1f);
        String text = code.replace("CTR-P-", "");
        shrinkText(paint, paint.measureText(text), w * 0.95f);
        canvas.drawText(text, w / 2f, h / 2f - (paint.ascent() + paint.descent()) / 2, paint);
        return b;
    }

    private static void shrinkText(Paint paint, float width, float available) {
        if (width > available) paint.setTextSize(paint.getTextSize() * available / width);
    }

}
