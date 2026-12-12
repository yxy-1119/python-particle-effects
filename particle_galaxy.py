import pygame
import moderngl
import numpy as np
import math
from pygame.locals import *

# ---------------- 参数配置 ----------------
NUM_BG = 30000
NUM_GAL = 150000
NUM_NEAR = 90000
NUM_ERUPT = 70000

CAM_DIST = 15.0
FOV = 62.0
DIVE_PERIOD = 9.0
PITCH_MIN = math.radians(10)
PITCH_MAX = math.radians(80)
BG = (0.004, 0.008, 0.022)
EXPOSURE = 1.0
SPEED = 0.35  # 相机倍率

# ---------------- 初始化 ----------------
pygame.init()
screen = pygame.display.set_mode((0, 0), DOUBLEBUF | OPENGL | FULLSCREEN)
W, H = screen.get_size()
pygame.display.set_caption("粒子螺旋风暴")
pygame.mouse.set_visible(False)

ctx = moderngl.create_context()
ctx.enable(moderngl.BLEND)
ctx.blend_func = moderngl.ONE, moderngl.ONE

# ---------------- 着色器 ----------------
vs = """
#version 330
uniform mat4 mvp;
uniform mat4 u_mvp_prev;
uniform float time;
uniform float u_dt;
in vec3 in_position;
in vec2 in_corner;
in float in_size;
out vec3 v_color;
out vec2 v_corner;
out float v_depth;

const float MAXR = 8.0;
const float ROT = 0.22;
const vec3 C0 = vec3(0.60, 1.00, 0.98);
const vec3 C1 = vec3(0.15, 0.85, 1.00);
const vec3 C2 = vec3(0.05, 0.45, 0.98);
const vec3 C3 = vec3(0.10, 0.18, 0.70);

vec3 col_by_r(float r) {
    float t = clamp(r / MAXR, 0.0, 1.0);
    if (t < 0.33) return mix(C0, C1, t / 0.33);
    if (t < 0.66) return mix(C1, C2, (t - 0.33) / 0.33);
    return mix(C2, C3, (t - 0.66) / 0.34);
}

vec3 gal_pos(vec3 ip, float t) {
    float br = ip.x, arm = ip.y, off = ip.z;
    float c = fract(sin(ip.x * 78.233 + ip.y * 12.989) * 43758.5453);
    float r = mod(br + t * 1.5 + c * 0.1, MAXR);
    float th = r * 1.3 + arm + off + t * ROT;
    float s = fract(sin(br * 12.989 + arm * 78.233 + off * 37.719) * 43758.5453);
    float ry = (s - 0.5) * 1.5;
    float thick = exp(-r / 4.0) * 3.0;
    return vec3(r * cos(th), ry * thick, r * sin(th));
}

void main() {
    vec3 wp;
    vec3 col;
    float sz = in_size;
    vec2 off2 = in_corner * sz * 0.012;

    if (in_position.x < 50.0) {
        // 星系盘
        wp = gal_pos(in_position, time);
        vec3 pwp = gal_pos(in_position, time - u_dt);
        float r = length(wp.xz);
        float ss = 0.55 + 0.45 * smoothstep(0.0, 2.0, r);
        off2 = in_corner * sz * ss * 0.012;

        vec4 sp = mvp * vec4(wp, 1.0);
        vec4 spp = mvp * vec4(pwp, 1.0);
        vec2 v = (sp.xy - spp.xy) / max(u_dt, 1e-4);
        float vn = length(v);
        if (vn > 1e-4) {
            vec2 d = normalize(v);
            vec2 o = vec2(-d.y, d.x);
            float st = clamp(vn * 0.75, 1.0, 3.0);
            off2 = d * (in_corner.y * st * sz * ss * 0.012)
                 + o * (in_corner.x * sz * ss * 0.012);
        }

        col = col_by_r(r);
        col *= 0.22 + 0.78 * smoothstep(0.0, 1.8, r);
        col *= smoothstep(MAXR, MAXR - 0.5, r) * smoothstep(0.0, 0.4, r);

    } else if (in_position.x < 250.0) {
        // 远景星
        wp = in_position - vec3(100.0, 0.0, 0.0);
        col = vec3(0.55, 0.90, 1.00);

    } else if (in_position.x < 500.0) {
        // 近景星
        wp = in_position - vec3(350.0, 0.0, 0.0);
        col = vec3(0.55, 0.88, 1.00) * 0.9;

        vec4 cur = mvp * vec4(wp, 1.0);
        vec4 prv = u_mvp_prev * vec4(wp, 1.0);
        vec2 v = (cur.xy - prv.xy) / max(u_dt, 1e-4);
        float vn = length(v);
        if (vn > 1e-4) {
            vec2 d = normalize(v);
            vec2 o = vec2(-d.y, d.x);
            float st = clamp(vn * 2.5, 1.0, 14.0);
            off2 = d * (in_corner.y * st * sz * 0.012)
                 + o * (in_corner.x * sz * 0.012);
        }

    } else {
        // 喷流粒子
        float br = in_position.x - 500.0;
        float arm = in_position.y;
        float off = in_position.z;

        float bth = br * 1.3 + arm + off + time * ROT;
        float s0 = fract(sin(br * 12.989 + arm * 78.233 + off * 37.719) * 43758.5453);
        float by = (s0 - 0.5) * exp(-br / 4.0) * 1.5;
        vec3 bp = vec3(br * cos(bth), by, br * sin(bth));

        float s1 = fract(sin(br * 43.123 + arm * 91.456 + off * 17.789) * 15731.743);
        float s2 = fract(sin(br * 67.456 + arm * 23.123 + off * 89.456) * 95341.271);
        float s3 = fract(sin(br * 89.456 + arm * 55.789 + off * 11.234) * 71357.461);
        float s4 = fract(sin(br * 21.789 + arm * 13.456 + off * 71.234) * 34567.891);

        float h = 0.15 + 0.75 * s1;
        float oth = bth + (s2 - 0.5) * 1.2;
        float sh = sqrt(max(1.0 - h * h, 0.0));
        vec3 dir = vec3(sh * cos(oth), h, sh * sin(oth));

        float speed = 2.0 + 3.0 * s3;
        float life = 1.2 + 0.8 * s4;
        float age = mod(time + s3 * life, life);
        float lt = age / life;

        wp = bp + dir * speed * age - vec3(0.0, 3.0 * age * age, 0.0);
        float fade = smoothstep(0.0, 0.05, lt) * smoothstep(1.0, 0.7, lt);
        col = col_by_r(br) * fade;

        float dt = 0.01;
        vec3 wp2 = bp + dir * speed * (age + dt)
                 - vec3(0.0, 3.0 * (age + dt) * (age + dt), 0.0);
        vec4 a = mvp * vec4(wp, 1.0);
        vec4 b = mvp * vec4(wp2, 1.0);
        vec2 v = (b.xy - a.xy) / dt;
        float vn = length(v);
        if (vn > 1e-4) {
            vec2 d = normalize(v);
            vec2 o = vec2(-d.y, d.x);
            float st = clamp(vn * 0.4, 1.0, 4.0);
            off2 = d * (in_corner.y * st * sz * fade * 0.012)
                 + o * (in_corner.x * sz * fade * 0.012);
        } else {
            off2 = in_corner * sz * fade * 0.012;
        }
    }

    vec4 fp = mvp * vec4(wp, 1.0);
    fp.xy += off2;
    gl_Position = fp;
    v_color = col;
    v_corner = in_corner;
    v_depth = wp.z;
}
"""

fs = """
#version 330
in vec3 v_color;
in vec2 v_corner;
in float v_depth;
out vec4 fragColor;

void main() {
    float d = length(v_corner);
    if (d > 1.0) discard;
    float a = smoothstep(1.0, 0.0, d);
    float df = 1.0 - smoothstep(-5.0, 15.0, v_depth);
    fragColor = vec4(v_color * (0.5 + 0.5 * df), a * (0.55 + 0.35 * df));
}
"""

quad_vs = """
#version 330
in vec2 in_xy;
out vec2 v_uv;

void main() {
    v_uv = in_xy * 0.5 + 0.5;
    gl_Position = vec4(in_xy, 0.0, 1.0);
}
"""

tone_fs = """
#version 330
in vec2 v_uv;
uniform sampler2D hdr_tex;
uniform float exposure;
out vec4 fragColor;

void main() {
    vec3 c = texture(hdr_tex, v_uv).rgb * exposure;
    fragColor = vec4(c / (c + 1.0), 1.0);
}
"""

prog = ctx.program(vertex_shader=vs, fragment_shader=fs)
tone = ctx.program(vertex_shader=quad_vs, fragment_shader=tone_fs)

# ---------------- 数据生成 ----------------
# 远星（挂 x=100 后面，着色器里减掉）
r = np.random.uniform(25, 50, NUM_BG)
th = np.random.uniform(0, 2 * np.pi, NUM_BG)
ph = np.arccos(np.random.uniform(-1, 1, NUM_BG))
bgx = r * np.sin(ph) * np.cos(th) + 100.0
bgy = r * np.sin(ph) * np.sin(th)
bgz = r * np.cos(ph)
bg_sz = np.random.uniform(1.0, 2.5, NUM_BG)

# 星系盘，u^0.75 让中心密一点
u = np.random.uniform(0, 1, NUM_GAL)
gr = np.maximum(8.0 * u ** 0.75, 0.05)
ga = np.random.randint(0, 3, NUM_GAL) * (2 * np.pi / 3)
go = np.random.normal(0, 0.35, NUM_GAL)
gal_sz = np.random.uniform(1.5, 3.5, NUM_GAL)

# 近景星，均匀铺球面，半径拉一下
nr = np.random.uniform(1.5, 18.0, NUM_NEAR) ** 1.15
nth = np.random.uniform(0, 2 * np.pi, NUM_NEAR)
nph = np.arccos(np.random.uniform(-1, 1, NUM_NEAR))
nx = nr * np.sin(nph) * np.cos(nth)
ny = nr * np.sin(nph) * np.sin(nth)
nz = nr * np.cos(nph)
near_sz = np.random.uniform(0.8, 1.8, NUM_NEAR)

# 喷流种子
er = np.random.uniform(1.0, 8.0, NUM_ERUPT)
ea = np.random.randint(0, 3, NUM_ERUPT) * (2 * np.pi / 3)
eo = np.random.normal(0, 0.35, NUM_ERUPT)
erupt_sz = np.random.uniform(1.2, 2.8, NUM_ERUPT)

# 拼到一起，用 x 分段：<50 盘, <250 远星, <500 近景, >=500 喷流
xs = np.concatenate([bgx, gr, nx + 250.0, er + 500.0])
ys = np.concatenate([bgy, ga, ny, ea])
zs = np.concatenate([bgz, go, nz, eo])
szs = np.concatenate([bg_sz, gal_sz, near_sz, erupt_sz])

corners = np.array(
    [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]],
    dtype='f4'
)
N = len(xs)
buf = np.empty((N * 6, 6), dtype='f4')
buf[:, 0] = np.repeat(xs, 6)
buf[:, 1] = np.repeat(ys, 6)
buf[:, 2] = np.repeat(zs, 6)
buf[:, 3:5] = np.tile(corners, (N, 1))
buf[:, 5] = np.repeat(szs, 6)

vbo = ctx.buffer(buf.tobytes())
vao = ctx.vertex_array(
    prog,
    [(vbo, '3f 2f 1f', 'in_position', 'in_corner', 'in_size')]
)

quad = np.array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1], dtype='f4')
quad_vbo = ctx.buffer(quad.tobytes())
quad_vao = ctx.vertex_array(tone, [(quad_vbo, '2f', 'in_xy')])


def make_hdr(w, h):
    # 挨个试，有的驱动不支持 f2，退化到 f4 / 默认
    for dt in ('f2', 'f4', None):
        try:
            t = ctx.texture((w, h), 4, dtype=dt) if dt else ctx.texture((w, h), 4)
            return ctx.framebuffer(color_attachments=[t]), t
        except Exception:
            pass
    raise RuntimeError("no hdr fbo")


hdr_fbo, hdr_tex = make_hdr(W, H)


def make_mvp(yaw, pitch, dist, asp):
    # 相机绕原点转，永远看向原点
    ex = dist * math.cos(pitch) * math.sin(yaw)
    ey = dist * math.sin(pitch)
    ez = dist * math.cos(pitch) * math.cos(yaw)
    eye = np.array([ex, ey, ez], dtype='f4')

    ln = np.linalg.norm(eye)
    if ln < 1e-6:
        eye = np.array([0, 0, 1e-6], dtype='f4')
        ln = 1e-6

    z = eye / ln
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)

    v = np.eye(4, dtype='f4')
    v[0, :3] = x
    v[1, :3] = y
    v[2, :3] = z
    v[0, 3] = -x.dot(eye)
    v[1, 3] = -y.dot(eye)
    v[2, 3] = -z.dot(eye)

    f = 1.0 / math.tan(math.radians(FOV) / 2)
    nn, ff = 0.05, 100.0
    p = np.array([
        [f / asp, 0, 0, 0],
        [0, f, 0, 0],
        [0, 0, (ff + nn) / (nn - ff), (2 * ff * nn) / (nn - ff)],
        [0, 0, -1, 0]
    ], dtype='f4')

    return np.ascontiguousarray((p @ v).T)


def dive(t):
    ph = (t % DIVE_PERIOD) / DIVE_PERIOD
    return math.cos(ph * 2 * math.pi)


def cam_dist(t):
    d = CAM_DIST * dive(t)
    if abs(d) < 0.02:
        return 0.02 if d >= 0 else -0.02
    return d


def draw_hdr():
    ctx.clear(*BG, 1.0)
    ctx.enable(moderngl.BLEND)
    ctx.blend_func = moderngl.ONE, moderngl.ONE
    vao.render(moderngl.TRIANGLES)


def tonemap(src_tex):
    ctx.disable(moderngl.BLEND)
    src_tex.use(0)
    tone['hdr_tex'].value = 0
    tone['exposure'].value = EXPOSURE
    quad_vao.render(moderngl.TRIANGLES)


# ---------------- 主循环 ----------------
prev_mvp = None
clock = pygame.time.Clock()
t0 = pygame.time.get_ticks()
last_t = 0.0
sdt = 1 / 60

yaw = 0.0
pitch = math.radians(35)
drag = False
lpos = (0, 0)

running = True
print("左键拖调俯仰 | ESC 退出 (SPEED=%s)" % SPEED)

while running:
    for e in pygame.event.get():
        if e.type == pygame.QUIT:
            running = False
        elif e.type == KEYDOWN:
            if e.key == K_ESCAPE:
                running = False
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            drag = True
            lpos = e.pos
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
            drag = False
        elif e.type == pygame.MOUSEMOTION and drag:
            pitch += (e.pos[1] - lpos[1]) * 0.005
            pitch = max(PITCH_MIN, min(PITCH_MAX, pitch))
            lpos = e.pos

    t = (pygame.time.get_ticks() - t0) / 1000.0
    raw = max(t - last_t, 1 / 240)
    last_t = t
    sdt = sdt * 0.9 + raw * 0.1

    # 相机走慢速时间，星系和喷流还是原速
    cam_t = t * SPEED
    dist = cam_dist(cam_t)

    prog['time'].value = t
    prog['u_dt'].value = sdt

    cur = make_mvp(yaw, pitch, dist, W / H)
    if prev_mvp is None:
        prev_mvp = cur
    prog['mvp'].write(cur.tobytes())
    prog['u_mvp_prev'].write(prev_mvp.tobytes())
    prev_mvp = cur

    hdr_fbo.use()
    draw_hdr()

    ctx.screen.use()
    tonemap(hdr_tex)

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
