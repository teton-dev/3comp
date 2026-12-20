package io.github.zakuro.android;

import android.content.Context;
import android.graphics.PixelFormat;
import android.opengl.GLES20;
import android.opengl.GLSurfaceView;
import android.opengl.Matrix;
import android.os.SystemClock;
import android.util.Log;
import android.view.View;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;

import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

/**
 * The chosen game's HOME Menu banner as the 3DS shows it above its icons: the game's own 3D banner model, posed and
 * turning gently from side to side, drawn in the top view's space over the game's art. The model comes baked at setup
 * (CartArt, crates/zakuro-android/src/banner_model.rs: the BNR1 format, documented there): textures, then meshes in
 * draw order, each with its texture, blend mode and depth state. The banner's own animations are not
 * played. A game whose banner could not be baked has no model; the top view shows its flat banner picture instead.
 *
 * <p>A see-through GL surface over the window (nothing may be drawn over it: the top view hides it while a window is
 * open). It draws at {@link #FRAME_MS} intervals, only while shown: the turn is slow, a full frame rate would only
 * cost battery.
 */
final class BannerView extends GLSurfaceView implements GLSurfaceView.Renderer {
    private static final String TAG = "EmblemDS";
    private static final int MAGIC = 0x31524E42; // "BNR1"
    private static final long MAX_BYTES = 8L << 20;
    private static final int MAX_TEXTURES = 64;
    private static final int VERTEX_BYTES = 24; // x y z u v (f32), r g b a (u8)
    private static final int BLEND_OPAQUE = 0, BLEND_ALPHA = 1, BLEND_ADD = 2;
    /** Without its own camera, the banner is seen from the front, this narrow a view, filling this much of the view. */
    private static final float FOV_DEGREES = 30f, FILL = 0.92f;
    private static final float HOME_ASPECT = 5f / 3f; // the 3DS top screen's framing for baked cameras
    /** The turn: this far to each side and back once in this time, with a smaller nod. */
    private static final float TURN_DEGREES = 13f, NOD_DEGREES = 3f;
    private static final float TURN_SECONDS = 9f, NOD_SECONDS = 6.5f;
    private static final long FRAME_MS = 33;

    private static final String VERTEX_SHADER =
        "uniform mat4 uMatrix;\n"
        + "attribute vec3 aPosition;\n"
        + "attribute vec2 aUv;\n"
        + "attribute vec4 aColor;\n"
        + "varying vec2 vUv;\n"
        + "varying vec4 vColor;\n"
        + "void main() {\n"
        + "  vUv = aUv;\n"
        + "  vColor = aColor;\n"
        + "  gl_Position = uMatrix * vec4(aPosition, 1.0);\n"
        + "}\n";
    // uOpaque: an opaque mesh covers what is behind it whatever its texture's alpha
    private static final String FRAGMENT_SHADER =
        "precision mediump float;\n"
        + "uniform sampler2D uTexture;\n"
        + "uniform float uOpaque;\n"
        + "varying vec2 vUv;\n"
        + "varying vec4 vColor;\n"
        + "void main() {\n"
        + "  vec4 c = texture2D(uTexture, vUv) * vColor;\n"
        + "  gl_FragColor = vec4(c.rgb, max(c.a, uOpaque));\n"
        + "}\n";

    /** A banner read from its file: what the GL thread uploads and draws. */
    static final class Model {
        final List<ByteBuffer> textures = new ArrayList<>();
        final List<int[]> sizes = new ArrayList<>();
        final List<Mesh> meshes = new ArrayList<>();
        int direction;
        volatile long arrivalMs;
        /** Position, target, up, vertical fov (radians), near, far; null: none. */
        float[] camera;
        final float[] min = {Float.MAX_VALUE, Float.MAX_VALUE, Float.MAX_VALUE};
        final float[] max = {-Float.MAX_VALUE, -Float.MAX_VALUE, -Float.MAX_VALUE};
    }

    private static final class Mesh {
        int texture, blend, indexCount;
        boolean depthWrite, depthAlways;
        ByteBuffer vertices, uv, color, indices;
    }

    private final Runnable tick = this::tick;
    /** The current request, published by the main thread and never cleared by GL. */
    private volatile Model wanted;
    private boolean paused, released; // main thread only

    // GL thread only
    private Model model;
    private final int[] textureIds = new int[MAX_TEXTURES];
    private int textureCount, whiteTexture;
    private int program;
    private int matrixLocation, opaque, position, uv, color;
    private float aspect = 1f;
    private boolean fitDirty;
    private final float[] projection = new float[16], view = new float[16], turn = new float[16];
    private final float[] scratch = new float[16], matrix = new float[16];

    BannerView(Context c) {
        super(c);
        setEGLContextClientVersion(2);
        setEGLConfigChooser(8, 8, 8, 8, 16, 0);
        getHolder().setFormat(PixelFormat.TRANSLUCENT);
        setZOrderOnTop(true);
        setRenderer(this);
        setRenderMode(RENDERMODE_WHEN_DIRTY);
    }

    /**
     * Reads a baked banner (CartArt.model). Null when there is none or it can't be read (logged): the caller shows the
     * flat picture. Call on a worker thread. The resulting buffers' positions stay fixed across draws.
     */
    static Model read(File file) {
        if (file == null) return null;
        try {
            if (file.length() > MAX_BYTES) throw new IOException("larger than " + MAX_BYTES + " bytes");
            return parse(ByteBuffer.wrap(Files.readAllBytes(file.toPath())).order(ByteOrder.LITTLE_ENDIAN));
        } catch (IOException | RuntimeException e) {
            Log.w(TAG, "Banner model " + file + " not shown: " + e);
            return null;
        }
    }

    private static Model parse(ByteBuffer b) throws IOException {
        if (b.getInt() != MAGIC) throw new IOException("not a BNR1 file");
        int textureCount = b.getInt(), meshCount = b.getInt(), hasCamera = b.getInt();
        if (textureCount < 0 || textureCount > MAX_TEXTURES || meshCount < 0 || meshCount > 1024) throw new IOException("bad counts " + textureCount + "/" + meshCount);
        Model m = new Model();
        if (hasCamera != 0) {
            m.camera = new float[12];
            for (int i = 0; i < 12; i++) m.camera[i] = b.getFloat();
        }
        for (int t = 0; t < textureCount; t++) {
            int w = b.getInt(), h = b.getInt();
            if (w <= 0 || h <= 0 || w > 2048 || h > 2048) throw new IOException("bad texture size " + w + "x" + h);
            m.sizes.add(new int[] {w, h});
            m.textures.add(direct(b, w * h * 4));
        }
        for (int i = 0; i < meshCount; i++) {
            Mesh mesh = new Mesh();
            mesh.texture = b.getInt();
            mesh.blend = b.get();
            mesh.depthWrite = b.get() != 0;
            mesh.depthAlways = b.get() != 0;
            b.get();
            int vertexCount = b.getInt();
            mesh.indexCount = b.getInt();
            if (mesh.texture < -1 || mesh.texture >= textureCount || mesh.blend < BLEND_OPAQUE || mesh.blend > BLEND_ADD
                    || vertexCount < 0 || vertexCount > 65536 || mesh.indexCount < 0 || mesh.indexCount % 3 != 0)
                throw new IOException("bad mesh " + i);
            int start = b.position();
            for (int v = 0; v < vertexCount; v++) {
                for (int k = 0; k < 3; k++) {
                    float p = b.getFloat(start + v * VERTEX_BYTES + k * 4);
                    m.min[k] = Math.min(m.min[k], p);
                    m.max[k] = Math.max(m.max[k], p);
                }
            }
            mesh.vertices = direct(b, vertexCount * VERTEX_BYTES);
            mesh.indices = direct(b, mesh.indexCount * 2);
            for (int k = 0; k < mesh.indexCount; k++) {
                if ((mesh.indices.getShort(k * 2) & 0xFFFF) >= vertexCount) throw new IOException("index past the vertices in mesh " + i);
            }
            if (mesh.indexCount > 0) {
                mesh.uv = mesh.vertices.duplicate().position(12);
                mesh.color = mesh.vertices.duplicate().position(20);
            }
            if (i + 1 < meshCount) b.position((b.position() + 3) & ~3);
            m.meshes.add(mesh);
        }
        if (m.meshes.isEmpty() || m.min[0] > m.max[0]) throw new IOException("no geometry");
        return m;
    }

    /** The next n bytes of b, copied into a direct buffer in the native order (as GL reads them). */
    private static ByteBuffer direct(ByteBuffer b, int n) {
        ByteBuffer slice = b.slice().order(ByteOrder.LITTLE_ENDIAN);
        slice.limit(n);
        b.position(b.position() + n);
        ByteBuffer out = ByteBuffer.allocateDirect(n).order(ByteOrder.nativeOrder());
        out.put(slice).flip();
        return out;
    }

    /** Shows a banner read by {@link #read} (null: none), and starts or stops drawing with it. */
    void show(Model read, int side) {
        if (read != null) {
            read.direction = side;
            read.arrivalMs = side != 0 && !paused && Glass.motionScale() > 0f ? SystemClock.uptimeMillis() : 0;
        }
        wanted = read;
        if (released && read != null) {
            released = false;
            resume();
        } else {
            if (!paused) requestRender();
            updateTick();
        }
    }

    void pause() {
        if (paused) return;
        if (wanted != null) wanted.arrivalMs = 0;
        paused = true;
        updateTick();
        onPause();
    }

    void resume() {
        if (released || !paused) return;
        paused = false;
        onResume();
        updateTick();
    }

    private boolean canTick() {
        return !paused && wanted != null && isShown() && getWindowVisibility() == VISIBLE;
    }

    private void updateTick() {
        removeCallbacks(tick);
        if (canTick()) scheduleTick();
    }

    private void tick() {
        if (!canTick()) return;
        requestRender();
        scheduleTick();
    }

    private void scheduleTick() {
        float scale = Glass.motionScale();
        if (scale == 0f) return;
        long start = wanted.arrivalMs;
        if (start != 0 && SystemClock.uptimeMillis() - start < Glass.SWING_MS * scale) postOnAnimation(tick);
        else postDelayed(tick, FRAME_MS);
    }

    @Override
    protected void onAttachedToWindow() {
        super.onAttachedToWindow();
        if (paused) onPause(); // GLSurfaceView can start a new thread on reattach
        updateTick();
    }

    @Override
    protected void onDetachedFromWindow() {
        removeCallbacks(tick);
        if (wanted != null) wanted.arrivalMs = 0;
        super.onDetachedFromWindow();
    }

    @Override
    protected void onVisibilityChanged(View changedView, int visibility) {
        super.onVisibilityChanged(changedView, visibility);
        updateTick();
    }

    @Override
    protected void onWindowVisibilityChanged(int visibility) {
        super.onWindowVisibilityChanged(visibility);
        updateTick();
    }

    /** The picker is letting go of its pictures: the model goes, and the GL context with its textures. */
    void release() {
        wanted = null;
        released = true;
        pause();
    }

    @Override
    public void onSurfaceCreated(GL10 unused, EGLConfig config) {
        // a new context: every texture of the last one is gone
        textureCount = 0;
        model = null;
        program = CartStage.link(VERTEX_SHADER, FRAGMENT_SHADER);
        if (program == 0) return;
        matrixLocation = GLES20.glGetUniformLocation(program, "uMatrix");
        opaque = GLES20.glGetUniformLocation(program, "uOpaque");
        position = GLES20.glGetAttribLocation(program, "aPosition");
        uv = GLES20.glGetAttribLocation(program, "aUv");
        color = GLES20.glGetAttribLocation(program, "aColor");
        GLES20.glUseProgram(program);
        GLES20.glUniform1i(GLES20.glGetUniformLocation(program, "uTexture"), 0);
        int[] id = new int[1];
        GLES20.glGenTextures(1, id, 0);
        whiteTexture = id[0];
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, whiteTexture);
        ByteBuffer white = ByteBuffer.allocateDirect(4).put(new byte[] {-1, -1, -1, -1});
        white.flip();
        GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, 1, 1, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, white);
        filter();
        GLES20.glDisable(GLES20.GL_CULL_FACE);
    }

    @Override
    public void onSurfaceChanged(GL10 unused, int width, int height) {
        GLES20.glViewport(0, 0, width, height);
        aspect = width > 0 && height > 0 ? (float) width / height : 1f;
        fitDirty = true;
    }

    @Override
    public void onDrawFrame(GL10 unused) {
        GLES20.glClearColor(0f, 0f, 0f, 0f);
        GLES20.glDepthMask(true);
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT | GLES20.GL_DEPTH_BUFFER_BIT);
        if (program == 0) return;
        Model next = wanted;
        if (model != next) {
            use(next);
            fitDirty = true;
        }
        if (model == null) return;
        if (fitDirty) {
            fit();
            fitDirty = false;
        }
        float scale = Glass.motionScale();
        long now = SystemClock.uptimeMillis(), start = model.arrivalMs;
        double seconds = scale == 0f ? 0 : now / (1000.0 * scale);
        float remaining = start == 0 || scale == 0f ? 0f : Math.max(0f, 1f - (now - start) / (Glass.SWING_MS * scale));
        remaining *= remaining;
        float yaw = TURN_DEGREES * (float) Math.sin(2 * Math.PI * seconds / TURN_SECONDS);
        float size = 1f - 0.12f * remaining;
        float cx = (model.min[0] + model.max[0]) / 2f, cy = (model.min[1] + model.max[1]) / 2f, cz = (model.min[2] + model.max[2]) / 2f;
        // turned about its own middle
        Matrix.setIdentityM(turn, 0);
        Matrix.translateM(turn, 0, cx, cy, cz);
        Matrix.scaleM(turn, 0, size, size, size);
        Matrix.rotateM(turn, 0, yaw + (model.direction * 30f - yaw) * remaining, 0f, 1f, 0f);
        Matrix.rotateM(turn, 0, NOD_DEGREES * (float) Math.sin(2 * Math.PI * seconds / NOD_SECONDS), 1f, 0f, 0f);
        Matrix.translateM(turn, 0, -cx, -cy, -cz);
        Matrix.multiplyMM(scratch, 0, view, 0, turn, 0);
        Matrix.multiplyMM(matrix, 0, projection, 0, scratch, 0);

        GLES20.glUseProgram(program);
        GLES20.glUniformMatrix4fv(matrixLocation, 1, false, matrix, 0);
        GLES20.glEnableVertexAttribArray(position);
        GLES20.glEnableVertexAttribArray(uv);
        GLES20.glEnableVertexAttribArray(color);
        GLES20.glEnable(GLES20.GL_DEPTH_TEST);
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
        for (int i = 0; i < model.meshes.size(); i++) {
            Mesh mesh = model.meshes.get(i);
            if (mesh.indexCount == 0) continue;
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, mesh.texture < 0 ? whiteTexture : textureIds[mesh.texture]);
            GLES20.glDepthMask(mesh.depthWrite);
            // the banners' other materials ask for LESS, but coplanar layers (Awakening's dark logo backing, then its
            // face) need a later layer to win a tie. An approximation: TODO(unknown): how the 3DS orders such layers
            GLES20.glDepthFunc(mesh.depthAlways ? GLES20.GL_ALWAYS : GLES20.GL_LEQUAL);
            GLES20.glUniform1f(opaque, mesh.blend == BLEND_OPAQUE ? 1f : 0f);
            if (mesh.blend == BLEND_OPAQUE) GLES20.glDisable(GLES20.GL_BLEND);
            else {
                GLES20.glEnable(GLES20.GL_BLEND);
                // the surface is composited premultiplied: colour goes in multiplied by its alpha, and an added glow
                // leaves the alpha as it was (it lights what is behind the view too)
                if (mesh.blend == BLEND_ALPHA)
                    GLES20.glBlendFuncSeparate(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA, GLES20.GL_ONE, GLES20.GL_ONE_MINUS_SRC_ALPHA);
                else GLES20.glBlendFuncSeparate(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE, GLES20.GL_ZERO, GLES20.GL_ONE);
            }
            GLES20.glVertexAttribPointer(position, 3, GLES20.GL_FLOAT, false, VERTEX_BYTES, mesh.vertices);
            GLES20.glVertexAttribPointer(uv, 2, GLES20.GL_FLOAT, false, VERTEX_BYTES, mesh.uv);
            GLES20.glVertexAttribPointer(color, 4, GLES20.GL_UNSIGNED_BYTE, true, VERTEX_BYTES, mesh.color);
            GLES20.glDrawElements(GLES20.GL_TRIANGLES, mesh.indexCount, GLES20.GL_UNSIGNED_SHORT, mesh.indices);
        }
        GLES20.glDisable(GLES20.GL_BLEND);
        GLES20.glDepthMask(true);
        GLES20.glDisableVertexAttribArray(position);
        GLES20.glDisableVertexAttribArray(uv);
        GLES20.glDisableVertexAttribArray(color);
    }

    /** Replaces the applied model and its textures in this context. */
    private void use(Model next) {
        if (textureCount > 0) GLES20.glDeleteTextures(textureCount, textureIds, 0);
        textureCount = next == null ? 0 : next.textures.size();
        if (textureCount > 0) GLES20.glGenTextures(textureCount, textureIds, 0);
        for (int t = 0; t < textureCount; t++) {
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, textureIds[t]);
            int[] size = next.sizes.get(t);
            GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, size[0], size[1], 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, next.textures.get(t));
            filter();
        }
        model = next;
    }

    private void fit() {
        if (model.camera != null) {
            float[] cam = model.camera;
            double fov = cam[9];
            if (aspect < HOME_ASPECT) fov = 2 * Math.atan(Math.tan(fov / 2) * HOME_ASPECT / aspect);
            Matrix.perspectiveM(projection, 0, (float) Math.toDegrees(fov), aspect, cam[10], cam[11]);
            Matrix.setLookAtM(view, 0, cam[0], cam[1], cam[2], cam[3], cam[4], cam[5], cam[6], cam[7], cam[8]);
            return;
        }
        float halfWidth = (model.max[0] - model.min[0]) / 2f, halfHeight = (model.max[1] - model.min[1]) / 2f;
        float halfDepth = (model.max[2] - model.min[2]) / 2f;
        // Bound the extents for every angle of the nod, then the turn (the order applied to vertices).
        float nod = (float) Math.sin(Math.toRadians(NOD_DEGREES)), yaw = (float) Math.sin(Math.toRadians(TURN_DEGREES));
        float height = halfHeight + halfDepth * nod, nodDepth = halfDepth + halfHeight * nod;
        float width = halfWidth + nodDepth * yaw, depth = nodDepth + halfWidth * yaw;
        float tan = (float) Math.tan(Math.toRadians(FOV_DEGREES / 2));
        float front = 0.02f + Math.max(height / tan, width / (tan * aspect)) / FILL;
        float distance = depth + front;
        float cx = (model.min[0] + model.max[0]) / 2f, cy = (model.min[1] + model.max[1]) / 2f, cz = (model.min[2] + model.max[2]) / 2f;
        Matrix.perspectiveM(projection, 0, FOV_DEGREES, aspect, front - 0.01f, distance + depth + 0.01f);
        Matrix.setLookAtM(view, 0, cx, cy, cz + distance, cx, cy, cz, 0f, 1f, 0f);
    }

    private static void filter() {
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
    }
}
