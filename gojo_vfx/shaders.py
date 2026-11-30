"""All GLSL.  Plain strings so the project has no external shader files to lose.

Conventions
  * "fx space" = pixels of the HDR effect buffers, origin BOTTOM-left (OpenGL), y up.
  * every field is evaluated in a bounding quad around its emitter (cheap) and written with
    MAX blending into the persistent "trail" buffer AND the per-frame "energy" buffer (MRT).
"""

HEADER = "#version 330\n"

# --------------------------------------------------------------------------- noise / helpers
COMMON = r"""
#define PI 3.14159265359
#define TAU 6.28318530718
#ifndef FBM_OCT
#define FBM_OCT 5
#endif
// 1 for x<=inner, 0 for x>=outer.  (Reversed smoothstep() edges are UNDEFINED in GLSL; never use them.)
float fall(float inner, float outer, float x){ return 1. - smoothstep(inner, outer, x); }
mat2 rot(float a){ float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }
float hash11(float p){ p = fract(p * .1031); p *= p + 33.33; p *= p + p; return fract(p); }
float hash21(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * .1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float hash31(vec3 p3){ p3 = fract(p3 * .1031); p3 += dot(p3, p3.zyx + 31.32); return fract((p3.x + p3.y) * p3.z); }
float vnoise2(vec2 p){
    vec2 i = floor(p), f = fract(p);
    vec2 u = f * f * f * (f * (f * 6. - 15.) + 10.);
    return mix(mix(hash21(i), hash21(i + vec2(1, 0)), u.x),
               mix(hash21(i + vec2(0, 1)), hash21(i + vec2(1, 1)), u.x), u.y);
}
float vnoise3(vec3 p){
    vec3 i = floor(p), f = fract(p);
    vec3 u = f * f * f * (f * (f * 6. - 15.) + 10.);
    float a = hash31(i),                 b = hash31(i + vec3(1, 0, 0));
    float c = hash31(i + vec3(0, 1, 0)), d = hash31(i + vec3(1, 1, 0));
    float e = hash31(i + vec3(0, 0, 1)), g = hash31(i + vec3(1, 0, 1));
    float h = hash31(i + vec3(0, 1, 1)), k = hash31(i + vec3(1, 1, 1));
    return mix(mix(mix(a, b, u.x), mix(c, d, u.x), u.y), mix(mix(e, g, u.x), mix(h, k, u.x), u.y), u.z);
}
// fractal noise, ~0..1, domain rotated per octave to hide the lattice
float fbm3(vec3 p, int oct){
    float s = 0., a = .5, n = 0.;
    mat2 R = mat2(0.8, -0.6, 0.6, 0.8);
    for (int i = 0; i < FBM_OCT; i++){
        if (i >= oct) break;
        s += a * vnoise3(p); n += a;
        p.xy = R * p.xy * 2.03; p.z = p.z * 2.01 + 3.1; p.x += 1.7; p.y += 9.2;
        a *= .5;
    }
    return s / n;
}

vec3 fireRamp(float h){
    vec3 c = mix(vec3(.02, 0., 0.), vec3(.55, 0., .02), smoothstep(0., .35, h));
    c = mix(c, vec3(1., .05, .035), smoothstep(.30, .80, h));
    c = mix(c, vec3(1., .26, .09),  smoothstep(.80, 1.5, h));
    c = mix(c, vec3(1., .78, .58),  smoothstep(1.6, 2.7, h));
    return c * (.3 + h) * smoothstep(0., .08, h);
}
vec3 iceRamp(float h){
    vec3 c = mix(vec3(0., .02, .12), vec3(.03, .12, .75), smoothstep(0., .35, h));
    c = mix(c, vec3(.05, .45, 1.), smoothstep(.30, .80, h));
    c = mix(c, vec3(.20, .85, 1.), smoothstep(.80, 1.4, h));
    c = mix(c, vec3(.88, .97, 1.), smoothstep(1.5, 2.6, h));
    return c * (.3 + h) * smoothstep(0., .08, h);
}
vec3 violetRamp(float h){
    vec3 c = mix(vec3(.04, 0., .14), vec3(.30, .02, .75), smoothstep(0., .35, h));
    c = mix(c, vec3(.62, .10, 1.), smoothstep(.30, .80, h));
    c = mix(c, vec3(1., .22, .95), smoothstep(.80, 1.4, h));
    c = mix(c, vec3(1., .86, 1.), smoothstep(1.5, 2.7, h));
    return c * (.3 + h) * smoothstep(0., .08, h);
}

// Branching electrical bolts radiating from the origin.  p in core radii, returns HDR intensity.
// Bolts re-seed `rate` times per second so they flicker and jump like real discharges.
float bolts(vec2 p, float t, float seed, int count, float rmin, float rmax, float w, float rate, float jag){
    float acc = 0.;
    for (int i = 0; i < 10; i++){
        if (i >= count) break;
        float fi = float(i);
        float slot = floor(t * rate + fi * .37);
        float h = hash11(fi * 17.13 + slot * 3.71 + seed * 11.);
        float on = step(.32, hash11(h * 91.7 + fi));
        if (on < .5) continue;
        float a0 = h * TAU;
        vec2 u = vec2(cos(a0), sin(a0)), n = vec2(-u.y, u.x);
        float s = dot(p, u), l = dot(p, n);
        if (s < rmin * .6) continue;
        float tt = slot * 1.13 + fi * 7.7 + seed * 5.;
        float len = mix(rmin + .7, rmax, hash11(h * 7.7 + 3.3));
        if (s > len * 1.15) continue;
        float off = (vnoise2(vec2(s * 2.2, tt)) - .5) * jag * (.3 + .5 * s)
                  + (vnoise2(vec2(s * 6.5, tt * 1.7 + 4.)) - .5) * jag * .28;
        float d = abs(l - off);
        float rng = smoothstep(rmin * .6, rmin, s) * (1. - smoothstep(len * .65, len, s));
        float core = exp(-(d * d) / (w * w)) * 1.6 + .10 * w / (d + w);
        acc += rng * core * (.6 + .4 * hash11(h * 3.3));
        // fork
        float sb = mix(rmin + .3, len * .6, hash11(h * 13.1));
        if (s > sb){
            float ob = (vnoise2(vec2(sb * 2.2, tt)) - .5) * jag * (.3 + .5 * sb)
                     + (vnoise2(vec2(sb * 6.5, tt * 1.7 + 4.)) - .5) * jag * .28;
            float slope = (hash11(h * 5.5) - .5) * 1.5;
            float lb = ob + (s - sb) * slope + (vnoise2(vec2(s * 5., tt + 9.)) - .5) * jag * .3;
            float db = abs(l - lb);
            float rng2 = smoothstep(sb, sb + .1, s) * (1. - smoothstep(len * .85, len * 1.1, s));
            acc += rng2 * (exp(-(db * db) / (w * w * .8)) * 1.1) * .6;
        }
    }
    return acc;
}

// thin glowing iso-lines of a noise field = web of fine filaments
float web(vec2 p, float t, float seed, float scale, float width){
    float n = fbm3(vec3(p * scale, t * 1.4 + seed), 3);
    float d = abs(n - .5);
    float l = 1. - smoothstep(0., width, d);
    return l * l;
}
"""

# --------------------------------------------------------------------------- quad vertex shader
VS_QUAD = HEADER + r"""
in vec2 in_pos;
uniform vec2 res;
uniform vec2 q_center;
uniform vec2 q_half;
void main(){
    vec2 p = q_center + in_pos * q_half;
    gl_Position = vec4(p / res * 2. - 1., 0., 1.);
}
"""

# --------------------------------------------------------------------------- energy fields
FIELD_HEAD = HEADER + COMMON + r"""
layout(location = 0) out vec4 o_trail;
layout(location = 1) out vec4 o_energy;
uniform vec2  res;
uniform vec2  q_center;
uniform float time;
uniform float f_radius;   // core radius in fx px
uniform float f_amt;
uniform float f_charge;
uniform float f_form;
uniform float f_seed;
uniform float f_detail;   // 0 on intermediate motion-blur stamps: skip bolts / filaments (no comb pattern)
uniform float gain;
vec3 g_bolt = vec3(0.);   // discharges: written to the per-frame energy only, never into the persistent trail
"""

FIELD_RED = FIELD_HEAD + r"""
vec3 redField(vec2 p, float t, float ch, float seed, float R){
    float r = length(p), a = atan(p.y, p.x + 1e-6);
    // turbulent body: differential rotation + domain warp + fbm
    float sw = (1.6 + 1.3 * ch) * t / (.5 + r * r);
    vec2 q = rot(sw * .35) * p;
    vec3 w3 = vec3(q * 1.7, t * .8 + seed);
    vec2 wp = vec2(vnoise3(w3), vnoise3(w3 + vec3(7.1, 3.7, 1.3))) - .5;
    q += wp * (.9 + .5 * ch);
    float n  = fbm3(vec3(q * 2.4, t * 1.3 + seed * 3.), 5);
    float n2 = fbm3(vec3(rot(-t * .9) * p * 4., t * 2.1 + 9.), 4);
    float nc = clamp((n - .5) * 2.4 + .5, 0., 1.);
    float bound = 1. + .30 * (n - .5) * 2. + .08 * sin(a * 5. + t * 3. + n * 6.);
    float dens = fall(bound * .60, bound, r);                  // dense body, turbulent edge
    float veins = .45 + 1.45 * nc;                                    // dark crimson cells <-> scarlet veins
    float heat = dens * veins * (1. + .75 * ch) + .25 * pow(dens, 3.);
    vec3 col = fireRamp(heat) * 1.7;
    col += vec3(1., .80, .55) * (5. + 5. * ch) * exp(-r * r * 15.) * (.8 + .4 * n2);     // white-hot centre
    // flame tongues licking outward
    float tong = fbm3(vec3(a * 1.2 + t * .7, r * 2.6 - t * 2.4, seed), 4);
    float tm = smoothstep(.45, .9, tong) * fall(.9, 1.9, r) * smoothstep(.5, 1., r);
    col += vec3(1., .10, .03) * tm * 1.5 * (.6 + ch);
    // volumetric corona
    col += vec3(.9, .04, .02) * exp(-r * 1.7) * (.35 + .4 * n2) * (.9 + .6 * ch);
    // branching discharges + fine filaments
    float w = max(.016, 1.7 / R);
    float bl = bolts(p, t, seed, 4 + int(ch * 3.), 1.0, 3.3, w, 9. + 6. * ch, .8);
    g_bolt += vec3(1., .42, .30) * bl * (1.1 + .8 * ch) * f_detail;
    float wb = web(p, t, seed, 2.6, .02) * smoothstep(1.0, 1.6, r) * fall(1.8, 3., r);
    g_bolt += vec3(1., .25, .15) * wb * .12 * (.5 + ch) * f_detail;
    return col;
}
void main(){
    vec2 p = (gl_FragCoord.xy - q_center) / f_radius;
    float r = length(p);
    vec3 c = redField(p, time, f_charge, f_seed, f_radius);
    float wnd = f_amt * gain * (1. - smoothstep(3.3, 4.4, r));
    o_trail = vec4(c * wnd, 1.); o_energy = vec4((c + g_bolt) * wnd, 1.);
}
"""

FIELD_BLUE = FIELD_HEAD + r"""
vec3 blueField(vec2 p, float t, float ch, float seed, float R){
    float r = length(p), a = atan(p.y, p.x + 1e-6);
    float coreR = .74;
    float sphere = fall(coreR * .55, coreR + .08, r);
    float sw = 2.2 * t / (.4 + r * 1.6);
    vec2 q = rot(sw * .25) * p;
    float n  = fbm3(vec3(q * 3.2, t * 1.2 + seed), 5);
    float nn = fbm3(vec3(q * 7. + n * 1.5, t * 2.), 3);
    float nc = clamp((n - .5) * 2.4 + .5, 0., 1.);
    float heat = sphere * (.30 + 1.25 * nc) * (1. + .65 * ch) + sphere * .22 * nn;
    vec3 col = iceRamp(heat) * 1.6;
    col += vec3(.80, .95, 1.) * (5. + 4. * ch) * exp(-r * r * 16.) * (.8 + .4 * nn);   // icy-white centre
    // orbital plasma streams: log-spiral arms with differential (Keplerian-like) rotation
    float rr = max(r, .05);
    float omega = 2.6 / (pow(rr, 1.1) + .25);
    float ph = a - omega * t * .6 + 2.4 * log(rr);
    float nt = fbm3(vec3(ph * 1.6, rr * 3.2, t * .9 + seed), 4);
    float arm = pow(.5 + .5 * cos(ph * 3.), 3. - 1.6 * nt);
    float win = smoothstep(.6, 1.0, r) * (1. - smoothstep(2.1, 3.5, r));
    col += vec3(.15, .60, 1.) * arm * win * (.6 + 1.5 * nt) * 1.7 * (.8 + .5 * ch);
    // second, thinner counter-rotating stream layer
    float ph2 = a + omega * t * .35 - 3.1 * log(rr);
    float arm2 = pow(.5 + .5 * cos(ph2 * 5. + nt * 4.), 6.);
    col += vec3(.45, .85, 1.) * arm2 * win * smoothstep(.7, 1.1, r) * 1.2;
    // unstable Einstein-ring-like lensing arc
    float er = 1.2 + .05 * sin(a * 7. + t * 3.) + .07 * (n - .5);
    float rq = (r - er) / (.05 + .02 * nn);
    float ring = exp(-rq * rq);
    col += vec3(.55, .90, 1.) * ring * (.8 + .6 * nn) * (.8 + .6 * ch);
    // corona
    col += vec3(.04, .22, 1.) * exp(-(r - .45) * 1.9) * (.30 + .30 * nn) * smoothstep(.2, .7, r) * (.7 + .4 * ch);
    // blue-white filaments
    float w = max(.014, 1.5 / R);
    float bl = bolts(p, t, seed + 3., 3 + int(ch * 2.), 1.0, 3., w, 8. + 5. * ch, .6);
    g_bolt += vec3(.55, .85, 1.) * bl * (1.0 + .6 * ch) * f_detail;
    return col;
}
void main(){
    vec2 p = (gl_FragCoord.xy - q_center) / f_radius;
    float r = length(p);
    vec3 c = blueField(p, time, f_charge, f_seed, f_radius);
    float wnd = f_amt * gain * (1. - smoothstep(3.3, 4.4, r));
    o_trail = vec4(c * wnd, 1.); o_energy = vec4((c + g_bolt) * wnd, 1.);
}
"""

FIELD_PURPLE = FIELD_HEAD + r"""
vec3 purpleField(vec2 p, float t, float ch, float form, float seed, float R){
    float r = length(p), a = atan(p.y, p.x + 1e-6);
    // three counter-rotating turbulent layers
    vec2 q1 = rot(t * 1.1) * p;
    vec2 q2 = rot(-t * .7) * p * 1.8;
    vec2 q3 = rot(t * 2. / (.6 + r)) * p * 3.;
    float n1 = fbm3(vec3(q1 * 2., t * .9 + seed), 5);
    float n2 = fbm3(vec3(q2 * 2. + n1, t * 1.4), 4);
    float n3 = fbm3(vec3(q3 + n2 * 1.2, t * 2.2), 3);
    float nc = clamp((n1 - .5) * 2.4 + .5, 0., 1.);
    float bound = 1. + .24 * (n1 - .5) * 2. + .10 * (n3 - .5) * 2. + .05 * sin(a * 7. + t * 4.);
    float dens = fall(bound * .60, bound, r);
    float pulse = 1. + (.12 + .22 * ch) * sin(t * 7.) + .08 * sin(t * 13. + 1.3);
    float heat = dens * (.30 + 1.0 * nc + .35 * n2 * n3) * (.75 + .5 * form) * (1. + .7 * ch) * pulse + .2 * pow(dens, 3.);
    vec3 col = violetRamp(heat) * 1.55;
    col += vec3(1., .85, 1.) * (5. + 6. * ch) * form * exp(-r * r * 13.) * pulse * (.8 + .4 * n3);   // white-pink centre
    // swirling violet filaments (ridged noise)
    float rid = 1. - abs(2. * fbm3(vec3(rot(t * .6 / (.5 + r)) * p * 3.2, t * 1.7 + 4.), 4) - 1.);
    col += vec3(.75, .25, 1.) * pow(rid, 6.) * fall(.35, 1.6, r) * (.6 + 1.1 * ch);
    // expanding pressure waves
    for (int k = 0; k < 3; k++){
        float ph = fract(t * (.55 + .25 * ch) + float(k) / 3.);
        float rr = mix(.9, 3.6, ph);
        float rw = (r - rr) / (.07 + .05 * ph);
        col += vec3(.65, .25, 1.) * exp(-rw * rw) * (1. - ph) * (.25 + .5 * ch);
    }
    // volumetric corona
    col += vec3(.55, .08, .95) * exp(-r * 1.5) * (.4 + .4 * n2) * (.9 + .7 * ch);
    // chaotic branching lightning + fine filaments
    float w = max(.016, 1.7 / R);
    float bl = bolts(p, t, seed, 6 + int(ch * 4.), .9, 3.6, w, 12. + 8. * ch, 1.0);
    g_bolt += vec3(.95, .55, 1.) * bl * (1.2 + 1. * ch) * f_detail;
    float wb = web(p, t, seed, 2.4, .02) * smoothstep(.9, 1.5, r) * fall(1.8, 3.2, r);
    g_bolt += vec3(.8, .35, 1.) * wb * .35 * (.7 + ch) * f_detail;
    return col;
}
void main(){
    vec2 p = (gl_FragCoord.xy - q_center) / f_radius;
    float r = length(p);
    vec3 c = purpleField(p, time, f_charge, f_form, f_seed, f_radius);
    float wnd = f_amt * gain * (1. - smoothstep(3.6, 4.8, r));
    o_trail = vec4(c * wnd, 1.); o_energy = vec4((c + g_bolt) * wnd, 1.);
}
"""

# projectile trail: polyline of up to 40 points, newest first.  (x, y, age_seconds, arclength_px)
FIELD_TRAIL = HEADER + COMMON + r"""
layout(location = 0) out vec4 o_trail;
layout(location = 1) out vec4 o_energy;
uniform vec2  res;
uniform float time;
uniform float gain;
uniform vec4  tr[40];
uniform int   tr_n;
uniform float tr_w;      // half width at the head, fx px
uniform float tr_life;
uniform float tr_amt;
void main(){
    vec2 px = gl_FragCoord.xy;
    float best = 0., bestH = 0., bage = 1., bs = 0., bn = 0., bw = tr_w;
    for (int i = 0; i < 39; i++){
        if (i + 1 >= tr_n) break;
        vec2 a = tr[i].xy, b = tr[i + 1].xy;
        vec2 ab = b - a;
        float L2 = dot(ab, ab) + 1e-3;
        float h = clamp(dot(px - a, ab) / L2, 0., 1.);
        vec2 q = a + ab * h;
        vec2 dv = px - q;
        float d = length(dv);
        float age = mix(tr[i].z, tr[i + 1].z, h) / tr_life;
        float w = tr_w * (1. - .78 * age);
        float g = exp(-d * d / (w * w)) * (1. - age);
        float gH = exp(-d * d / (w * w * 5.)) * (1. - age) * (1. - age);
        bestH = max(bestH, gH);
        if (g > best){
            best = g; bage = age; bw = w;
            bs = mix(tr[i].w, tr[i + 1].w, h);
            vec2 nrm = normalize(vec2(-ab.y, ab.x) + 1e-5);
            bn = dot(dv, nrm);
        }
    }
    // turbulence along the path (position along trail + lateral offset => organic streaks)
    vec2 tp = vec2(bs / tr_w * .35 - time * 2.6, bn / bw * 1.3);
    float n1 = fbm3(vec3(tp, time * 1.3), 4);
    float n2 = fbm3(vec3(tp * 2.3 + 5., time * 2.1), 3);
    float heat = best * (.5 + 1.7 * n1) * (1.1 - .55 * bage);
    vec3 col = violetRamp(heat);
    col += vec3(.55, .12, .95) * bestH * (.5 + .7 * n2) * .55;
    // brighten the head
    col *= 1. + 1.2 * (1. - smoothstep(0., .25, bage));
    col *= tr_amt * gain;
    o_trail = vec4(col, 1.); o_energy = vec4(col, 1.);
}
"""

# shockwave ring (mode 0) / flash disc (mode 1)
FIELD_RING = HEADER + COMMON + r"""
layout(location = 0) out vec4 o_trail;
layout(location = 1) out vec4 o_energy;
uniform vec2  res;
uniform vec2  q_center;
uniform float time;
uniform float gain;
uniform float sh_r, sh_th, sh_amp;
uniform vec3  sh_col;
uniform int   sh_mode;
void main(){
    vec2 v = gl_FragCoord.xy - q_center;
    float r = length(v), a = atan(v.y, v.x + 1e-6);
    vec3 c;
    if (sh_mode == 0){
        float x = (r - sh_r) / sh_th;
        float br = .55 + .9 * vnoise2(vec2(a * 3.2, time * 2.5 + sh_r * .013));
        float ring = exp(-x * x) * br;
        float tail = fall(sh_r - sh_th * 7., sh_r, r) * smoothstep(0., max(sh_r * .5, 1e-3), r) * .12;
        float sp = web(vec2(a * 1.5, (r - sh_r) / sh_th * .15), time, 1., 2.5, .05) * exp(-x * x * .08) * .6;
        c = sh_col * sh_amp * (ring * 3.2 + tail + sp);
    } else {
        float x = r / sh_r;
        c = sh_col * sh_amp * (exp(-x * x * 2.5) * 3. + exp(-x * 3.) * .35);
    }
    c *= gain;
    o_trail = vec4(c, 1.); o_energy = vec4(c, 1.);
}
"""

# --------------------------------------------------------------------------- history / trails
FS_FULL_VS = HEADER + r"""
in vec2 in_pos;
out vec2 v_uv;
void main(){ v_uv = in_pos * .5 + .5; gl_Position = vec4(in_pos, 0., 1.); }
"""

FS_DECAY = HEADER + r"""
layout(location = 0) out vec4 o_trail;
layout(location = 1) out vec4 o_energy;
in vec2 v_uv;
uniform sampler2D prev;
uniform float decay;
void main(){
    vec3 c = texture(prev, v_uv).rgb * decay;
    c = max(c - 0.0015, 0.);
    o_trail = vec4(c, 1.); o_energy = vec4(c, 1.);
}
"""

# --------------------------------------------------------------------------- particles
PARTICLE_UPDATE = HEADER + COMMON + r"""
in vec4 in_a;   // pos.xy, vel.xy   (fx px, y up)
in vec4 in_b;   // life, maxlife, size, kind
in vec4 in_c;   // rgb tint, brightness
out vec4 out_a;
out vec4 out_b;
out vec4 out_c;

uniform float dt, time, pscale;
uniform int   frame;
uniform ivec4 bounds;          // end index of groups 0..3, group 4 = the rest
uniform vec4  E_pos[5];        // xy position, zw velocity
uniform vec4  E_par[5];        // x respawn rate (1/s), y core radius, z power, w unused
uniform vec4  E_col[5];        // rgb tint, brightness
uniform vec4  tgt;             // xy convergence target, z strength
uniform vec4  burst;           // xy position, z probability, w speed
uniform vec4  burst_col;

uint hu(uint x){ x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
uint S;
float rnd(){ S = hu(S + 0x9e3779b9u); return float(S >> 8) * (1. / 16777216.); }

vec2 curl(vec2 p, float t){
    float e = .02;
    float n1 = vnoise3(vec3(p.x, p.y + e, t)), n2 = vnoise3(vec3(p.x, p.y - e, t));
    float n3 = vnoise3(vec3(p.x + e, p.y, t)), n4 = vnoise3(vec3(p.x - e, p.y, t));
    return vec2(n1 - n2, -(n3 - n4)) / (2. * e);
}

void main(){
    int id = gl_VertexID;
    int g = id < bounds.x ? 0 : (id < bounds.y ? 1 : (id < bounds.z ? 2 : (id < bounds.w ? 3 : 4)));
    S = hu(uint(id) * 747796405u + uint(frame) * 2891336453u + 12345u);
    vec4 a = in_a, b = in_b, c = in_c;
    float life = b.x - dt;
    vec2 c0 = E_pos[g].xy, ev = E_pos[g].zw;
    float R = max(E_par[g].y, 1.);
    float pw = E_par[g].z;

    if (life > 0.){
        vec2 pos = a.xy, vel = a.zw;
        vec2 rv = pos - c0; float rl = length(rv) + 1e-3; vec2 rd = rv / rl;
        vec2 tg = vec2(-rd.y, rd.x);
        vec2 acc = vec2(0.);
        float drag = 1.2;
        if (g == 0){            // RED: turbulent embers, buoyant
            acc += curl(pos / (R * 1.3), time * .7) * R * 6.;
            acc += vec2(0., R * 2.2);
            drag = 1.3;
        } else if (g == 1){     // BLUE: gravity-well inspiral
            float k = 7.5 * R * R * R / (rl * rl + .09 * R * R);
            acc += -rd * k * (1. - .6 * tgt.z) + tg * R * 1.4 * (R / rl);
            acc += curl(pos / (R * 2.), time * .5) * R * 1.4;
            drag = .25;
            if (rl < .42 * R) life = 0.;
        } else if (g == 2){     // PURPLE: swirl + chaos, loosely bound
            acc += tg * R * (3. + 4. * pw) + (-rd) * R * 3.2 + curl(pos / (R * 1.1), time * 1.1) * R * 9.;
            drag = 1.4;
        } else if (g == 3){     // PROJECTILE sparks
            acc += curl(pos / (R * 1.4), time * 1.3) * R * 8.;
            drag = 2.0;
        } else {                // BURST: lingering debris
            acc += curl(pos / 90., time * .6) * 180.;
            drag = 1.5;
        }
        if (tgt.z > 0. && g < 2){
            vec2 to = tgt.xy - pos; float dl = length(to) + 1e-3;
            acc += to / dl * tgt.z * (2600. * pscale + 6. * dl);
            if (dl < 14. * pscale) life = 0.;
        }
        vel += acc * dt;
        vel *= exp(-drag * dt);
        pos += vel * dt;
        // NOTE: brightness is stored once at spawn and never modified here (modifying it per frame compounds
        // exponentially).  Infall "heating" of BLUE dust is derived from speed in the draw shader instead.
        out_a = vec4(pos, vel); out_b = vec4(life, b.y, b.z, b.w); out_c = c;
        return;
    }

    // dead -> maybe respawn
    float p_spawn = (g == 4) ? burst.z : E_par[g].x * dt;
    if (rnd() < p_spawn){
        float ang = rnd() * TAU;
        vec2 dir = vec2(cos(ang), sin(ang)), tgd = vec2(-dir.y, dir.x);
        float r1 = rnd(), r2 = rnd(), r3 = rnd();
        vec3 tint = E_col[g].rgb; float br = E_col[g].a;
        vec2 pos, vel; float ml, sz;
        if (g == 0){
            pos = c0 + dir * R * (.95 + .55 * r1);
            float sp = R * (1.5 + 4. * r2 * r2) * (.7 + .8 * pw);
            vec2 d = normalize(dir + vec2(0., .55));
            if (tgt.z > 0.) d = normalize(mix(d, normalize(tgt.xy - pos + 1e-4), clamp(tgt.z * 1.2, 0., 1.)));
            vel = d * sp + ev * .35;
            ml = (.35 + 1.1 * pow(r3, 1.5)) * (.75 + .5 * pw);
            sz = (1.0 + 1.7 * r2 * r2) * pscale * (.8 + .4 * pw);
            br *= 1. + 3. * r3 * r3 * r3;
        } else if (g == 1){
            float rr = R * (1.8 + 3.8 * r1);
            pos = c0 + dir * rr;
            float vt = R * (1.5 + 1.0 * r2) * sqrt(R / rr) * 2.6;
            vel = tgd * vt - dir * vt * .12 + ev * .2;
            if (tgt.z > 0.) vel += normalize(tgt.xy - pos + 1e-4) * R * 3. * tgt.z;
            ml = .9 + 1.4 * r3;
            sz = (1.0 + 1.5 * r2 * r2) * pscale;
            br *= .8 + 1.2 * r3;
        } else if (g == 2){
            pos = c0 + dir * R * (1.0 + .9 * r1);
            vel = tgd * R * (2. + 3. * r2) * (.5 + pw) + dir * R * (1. + 3. * pow(r3, 3.));
            ml = .4 + 1.1 * r3;
            sz = (1.0 + 2.0 * r2 * r2) * pscale;
            tint = mix(tint, vec3(1., .2, .9), r2 * .6);
            br *= 1. + 2.5 * r3 * r3;
        } else if (g == 3){
            pos = c0 + dir * R * .8 * sqrt(r1);
            vel = -ev * (.03 + .22 * r2) + tgd * R * (1. + 5. * r3) * (r2 - .5) * 2. + dir * R * 1.5 * r3;
            ml = .3 + 1.1 * r3;
            sz = (1.2 + 2.2 * r2 * r2) * pscale;
            br *= 1. + 2.5 * r1 * r1;
        } else {
            pos = burst.xy + dir * 4. * pscale * r1;
            float sp = burst.w * (.04 + pow(r2, 2.2));
            vel = dir * sp;
            ml = .6 + 1.3 * r3;
            sz = (1.0 + 2.2 * r1 * r1) * pscale;
            tint = mix(burst_col.rgb, vec3(1.), r3 * .12);
            br = 1.1 + 2.0 * r2;
        }
        out_a = vec4(pos, vel); out_b = vec4(ml, ml, sz, float(g)); out_c = vec4(tint, br);
    } else {
        out_a = vec4(0.); out_b = vec4(0., 1., 0., float(g)); out_c = vec4(0.);
    }
}
"""

PARTICLE_VS = HEADER + r"""
in vec2 in_corner;
in vec4 in_a;
in vec4 in_b;
in vec4 in_c;
uniform vec2 res;
uniform float stretch;
uniform float pgain;
uniform float pscale;
out vec2 v_uv;
out vec3 v_col;
void main(){
    float life = in_b.x, ml = in_b.y;
    if (life <= 0.){ gl_Position = vec4(2., 2., 2., 1.); v_uv = vec2(0.); v_col = vec3(0.); return; }
    float age = 1. - life / ml;
    float fade = smoothstep(0., .06, age) * pow(1. - age, 1.4);
    float size = in_b.z;
    vec2 vel = in_a.zw; float sp = length(vel);
    vec2 dir = sp > 1e-3 ? vel / sp : vec2(1., 0.);
    vec2 perp = vec2(-dir.y, dir.x);
    float hl = size * (1. + min(sp * stretch, 7.));
    vec2 pos = in_a.xy + dir * in_corner.x * hl * 2. + perp * in_corner.y * size * 2.;
    gl_Position = vec4(pos / res * 2. - 1., 0., 1.);
    v_uv = in_corner;
    vec3 hot = mix(mix(in_c.rgb, vec3(1., .92, .85), .18) * 1.1, in_c.rgb, smoothstep(0., .3, age));
    float heat = in_b.w > .5 && in_b.w < 1.5 ? 1. + min(sp * .004 / max(pscale, .25), 1.6) : 1.;   // BLUE dust heats up as it falls in
    v_col = hot * in_c.a * heat * fade * pgain;
}
"""

PARTICLE_FS = HEADER + r"""
in vec2 v_uv;
in vec3 v_col;
layout(location = 0) out vec4 o;
void main(){
    float g = exp(-dot(v_uv, v_uv) * 4.);
    o = vec4(v_col * g, 1.);
}
"""

# --------------------------------------------------------------------------- hand mask (approximate hand matte from landmarks)
HAND_MASK = HEADER + r"""
layout(location = 0) out vec4 o;
in vec2 v_uv;
uniform vec2 res;       // this target
uniform vec2 full;      // fx size (landmarks are in fx px)
uniform vec2 lm[42];    // 2 hands x 21 landmarks, fx px, y up
uniform vec2 hsz;       // hand size per hand (fx px)
uniform vec2 hon;       // 1 if hand present
float seg(vec2 p, vec2 a, vec2 b, float ra, float rb){
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / (dot(ba, ba) + 1e-4), 0., 1.);
    float r = mix(ra, rb, h);
    return length(pa - ba * h) - r;
}
void main(){
    vec2 p = v_uv * full;
    float m = 0.;
    for (int hnd = 0; hnd < 2; hnd++){
        if (hon[hnd] < .5) continue;
        float s = hsz[hnd];
        int o0 = hnd * 21;
        float d = 1e5;
        // palm
        d = min(d, seg(p, lm[o0 + 0], lm[o0 + 5],  s * .22, s * .17));
        d = min(d, seg(p, lm[o0 + 0], lm[o0 + 9],  s * .22, s * .17));
        d = min(d, seg(p, lm[o0 + 0], lm[o0 + 13], s * .22, s * .16));
        d = min(d, seg(p, lm[o0 + 0], lm[o0 + 17], s * .20, s * .14));
        d = min(d, seg(p, lm[o0 + 5], lm[o0 + 17], s * .20, s * .17));
        d = min(d, seg(p, lm[o0 + 0], lm[o0 + 1],  s * .22, s * .15));
        // thumb
        d = min(d, seg(p, lm[o0 + 1], lm[o0 + 2], s * .15, s * .13));
        d = min(d, seg(p, lm[o0 + 2], lm[o0 + 3], s * .13, s * .12));
        d = min(d, seg(p, lm[o0 + 3], lm[o0 + 4], s * .12, s * .10));
        // fingers
        for (int f = 0; f < 4; f++){
            int b = o0 + 5 + f * 4;
            float k = (f == 3) ? .85 : 1.;
            d = min(d, seg(p, lm[b],     lm[b + 1], s * .125 * k, s * .11 * k));
            d = min(d, seg(p, lm[b + 1], lm[b + 2], s * .11 * k,  s * .10 * k));
            d = min(d, seg(p, lm[b + 2], lm[b + 3], s * .10 * k,  s * .085 * k));
        }
        m = max(m, 1. - smoothstep(-s * .03, s * .045, d));
    }
    o = vec4(m, 0., 0., 1.);
}
"""

# --------------------------------------------------------------------------- distortion (gravitational lens, heat haze, shock refraction)
DISTORT = HEADER + COMMON + r"""
layout(location = 0) out vec4 o;
in vec2 v_uv;
uniform vec2  res, full;
uniform float time;
uniform float strength;
uniform vec4  d_a[4];       // x, y, radius, amt   (0 red, 1 blue, 2 purple, 3 projectile head)
uniform vec4  d_b[4];       // charge, form, 0, 0
uniform vec4  d_w[8];       // shock x, y, radius, amp(px)
uniform vec4  d_w2[8];      // thickness, 0, 0, 0
uniform int   n_w;
uniform vec4  tr[40];
uniform int   tr_n;
uniform float tr_w;
uniform float tr_life;
uniform float tr_amt;

// "content is pulled toward the source": we sample the background from FURTHER out than the pixel.
vec2 lens(vec2 v, float R, float amt, float swirl){
    float r = length(v) / R;
    vec2 dir = v / (length(v) + 1e-3);
    float prof = (r / (r * r + .35)) * fall(1.8, 7., r);
    vec2 d = dir * prof * R * .55 * amt;
    d += vec2(-dir.y, dir.x) * R * swirl * amt * exp(-r * .55) * smoothstep(0., .7, r);
    return d;
}

void main(){
    vec2 px = v_uv * full;
    vec2 d = vec2(0.);
    // RED: rising heat shimmer
    if (d_a[0].w > .01){
        vec2 v = px - d_a[0].xy; float R = d_a[0].z; float r = length(v) / R;
        float f = d_a[0].w * fall(.9, 5.5, r) * smoothstep(.2, .9, r);
        vec2 q = px / (R * 1.1) + vec2(0., -time * 1.4);
        vec2 nz = vec2(vnoise3(vec3(q, time * .6)), vnoise3(vec3(q + 17., time * .6))) - .5;
        d += nz * R * .55 * f * (1. + .7 * d_b[0].x);
        d += vec2(0., R * .12) * f;
    }
    // BLUE: gravitational lensing
    if (d_a[1].w > .01){
        vec2 v = px - d_a[1].xy;
        d += lens(v, d_a[1].z, d_a[1].w * (1. + .5 * d_b[1].x), .35 + .25 * sin(time * .8));
    }
    // PURPLE: heavier lens + pulsing ripple + chaotic shimmer
    if (d_a[2].w > .01){
        vec2 v = px - d_a[2].xy; float R = d_a[2].z; float r = length(v) / R;
        float am = d_a[2].w * (1. + .6 * d_b[2].x);
        d += lens(v, R, am * 1.5, .6);
        vec2 dir = v / (length(v) + 1e-3);
        d += dir * R * .10 * am * sin(r * 7. - time * 6.) * fall(1.2, 5., r) * smoothstep(.4, 1., r);
        vec2 q = px / (R * .9);
        vec2 nz = vec2(vnoise3(vec3(q, time * 1.1)), vnoise3(vec3(q + 9., time * 1.1))) - .5;
        d += nz * R * .35 * am * fall(1., 4.5, r);
    }
    // PROJECTILE head: lens + bow shock
    if (d_a[3].w > .01){
        vec2 v = px - d_a[3].xy;
        d += lens(v, d_a[3].z, d_a[3].w * 1.3, .4);
    }
    // PROJECTILE wake: turbulent refraction along the whole path
    if (tr_n > 1 && tr_amt > .01){
        vec2 acc = vec2(0.);
        for (int i = 0; i < 40; i++){
            if (i >= tr_n) break;
            vec2 v = px - tr[i].xy;
            float age = tr[i].z / tr_life;
            float sg = tr_w * (1.5 + 1.2 * age);
            float w = exp(-dot(v, v) / (sg * sg)) * (1. - age);
            acc += (v / (length(v) + 1e-3)) * w;
        }
        vec2 q = px / (tr_w * 1.6);
        vec2 nz = vec2(vnoise3(vec3(q, time * 2.)), vnoise3(vec3(q + 3., time * 2.))) - .5;
        d += (acc * tr_w * .22 + nz * tr_w * .5 * clamp(length(acc), 0., 1.)) * tr_amt;
    }
    // SHOCKWAVES: derivative-of-gaussian ring => refracted rim
    for (int i = 0; i < 8; i++){
        if (i >= n_w) break;
        vec2 v = px - d_w[i].xy; float r = length(v);
        float x = (r - d_w[i].z) / d_w2[i].x;
        d += (v / (r + 1e-3)) * (-2. * x * exp(-x * x)) * d_w[i].w;
    }
    d *= strength;
    o = vec4(d / full, 0., 1.);
}
"""

# --------------------------------------------------------------------------- bloom
BLOOM_DOWN = HEADER + r"""
layout(location = 0) out vec4 o;
in vec2 v_uv;
uniform sampler2D src;
uniform vec2 texel;      // 1 / src size
uniform int  first;
vec3 S(vec2 uv){ return texture(src, uv).rgb; }
float kw(vec3 c){ return 1. / (1. + dot(c, vec3(.2126, .7152, .0722))); }
void main(){
    vec2 t = texel;
    vec3 a = S(v_uv + t * vec2(-2, -2)), b = S(v_uv + t * vec2(0, -2)), c = S(v_uv + t * vec2(2, -2));
    vec3 d = S(v_uv + t * vec2(-2,  0)), e = S(v_uv),                     f = S(v_uv + t * vec2(2,  0));
    vec3 g = S(v_uv + t * vec2(-2,  2)), h = S(v_uv + t * vec2(0,  2)), i = S(v_uv + t * vec2(2,  2));
    vec3 j = S(v_uv + t * vec2(-1, -1)), k = S(v_uv + t * vec2(1, -1));
    vec3 l = S(v_uv + t * vec2(-1,  1)), m = S(v_uv + t * vec2(1,  1));
    vec3 r;
    if (first == 1){      // Karis average: tames single-pixel fireflies
        vec3 g0 = (a + b + d + e) * .25, g1 = (b + c + e + f) * .25, g2 = (d + e + g + h) * .25, g3 = (e + f + h + i) * .25;
        vec3 g4 = (j + k + l + m) * .25;
        r = g0 * kw(g0) * .125 + g1 * kw(g1) * .125 + g2 * kw(g2) * .125 + g3 * kw(g3) * .125 + g4 * kw(g4) * .5;
        r /= (kw(g0) * .125 + kw(g1) * .125 + kw(g2) * .125 + kw(g3) * .125 + kw(g4) * .5);
    } else {
        r = e * .125 + (a + c + g + i) * .03125 + (b + d + f + h) * .0625 + (j + k + l + m) * .125;
    }
    o = vec4(r, 1.);
}
"""

BLOOM_UP = HEADER + r"""
layout(location = 0) out vec4 o;
in vec2 v_uv;
uniform sampler2D hi;     // same-level downsampled image
uniform sampler2D lo;     // accumulated lower level (smaller)
uniform vec2 texel_lo;
uniform float w_hi;
uniform int has_lo;
void main(){
    vec3 c = texture(hi, v_uv).rgb * w_hi;
    if (has_lo == 1){
        vec2 t = texel_lo * 1.0;
        vec3 s = texture(lo, v_uv).rgb * 4.;
        s += texture(lo, v_uv + t * vec2(-1, 0)).rgb * 2. + texture(lo, v_uv + t * vec2(1, 0)).rgb * 2.;
        s += texture(lo, v_uv + t * vec2(0, -1)).rgb * 2. + texture(lo, v_uv + t * vec2(0, 1)).rgb * 2.;
        s += texture(lo, v_uv + t * vec2(-1, -1)).rgb + texture(lo, v_uv + t * vec2(1, -1)).rgb;
        s += texture(lo, v_uv + t * vec2(-1, 1)).rgb + texture(lo, v_uv + t * vec2(1, 1)).rgb;
        c += s / 16.;
    }
    o = vec4(c, 1.);
}
"""

# --------------------------------------------------------------------------- composite
COMPOSITE = HEADER + COMMON + r"""
layout(location = 0) out vec4 o;
in vec2 v_uv;
uniform sampler2D cam;       // RGB8, BGR swizzled, row 0 = top of the image
uniform sampler2D disp;
uniform sampler2D energy;
uniform sampler2D bloom;
uniform sampler2D wide;
uniform sampler2D hmask;
uniform vec2  res;           // output size
uniform float time;
uniform float exposure, bloom_gain, spill_gain, chroma_gain, mirror, dbg;
uniform vec4  L_pos[5];      // x, y (output px, y up), radius px, intensity
uniform vec4  L_col[5];      // rgb, 0
uniform float flash;
uniform vec2  flash_pos;

vec3 s2l(vec3 c){ return pow(c, vec3(2.2)); }
vec3 l2s(vec3 c){ return pow(max(c, 0.), vec3(1. / 2.2)); }
// Hue-preserving shoulder: identity for normal footage, compresses highlights WITHOUT clipping
// channels independently (so scarlet stays scarlet instead of turning orange-yellow-white).
vec3 shoulder(vec3 x){
    float pk = max(x.r, max(x.g, x.b));
    float a = .72;
    float m = pk < a ? pk : a + (1. - a) * (pk - a) / ((pk - a) + (1. - a));
    return x * (m / max(pk, 1e-4));
}

void main(){
    vec2 px = v_uv * res;
    vec2 d = texture(disp, v_uv).xy;
    float mk = texture(hmask, v_uv).r;

    // chromatic aberration only near strong energy
    vec2 cav = vec2(0.); float cai = 0.;
    vec3 Esum = vec3(0.); vec3 fog = vec3(0.);
    for (int i = 0; i < 5; i++){
        float I = L_pos[i].w; if (I < .002) continue;
        vec2 v = px - L_pos[i].xy; float dist = length(v);
        float R = L_pos[i].z;
        float fall = 1. / (1. + (dist / R) * (dist / R));
        Esum += L_col[i].rgb * I * fall * sqrt(fall);
        fog  += L_col[i].rgb * I * exp(-dist / (R * 2.6)) * .06;
        if (i < 4){
            float w = I * exp(-(dist * dist) / (R * R * 2.));
            cav += normalize(v + 1e-3) * w; cai += w;
        }
    }
    vec2 ca = cav * (1.6 * chroma_gain) / res;
    vec2 uv0 = v_uv + d;
    vec2 uvR = uv0 + ca, uvB = uv0 - ca;
    vec2 m = vec2(mirror > .5 ? 1. : 0., 1.);
    // camera texture: flip vertically (row 0 = top); mirror horizontally for the selfie view
    #define CAMUV(u) vec2(mirror > .5 ? 1. - (u).x : (u).x, 1. - (u).y)
    vec3 camc = vec3(texture(cam, CAMUV(uvR)).r, texture(cam, CAMUV(uv0)).g, texture(cam, CAMUV(uvB)).b);
    vec3 lin = s2l(camc) * exposure;

    // light spill: multiplicative on the footage (so it lights what is really there), boosted on the hand
    vec3 lit = lin * (1. + spill_gain * Esum * (2.2 + 2.4 * mk)) + spill_gain * Esum * .045 * (.4 + mk);

    vec3 en = texture(energy, v_uv).rgb;
    vec3 bl = texture(bloom, v_uv).rgb * bloom_gain;
    vec3 wd = texture(wide, v_uv).rgb * bloom_gain;
    bl = bl * (1. - .22 * mk);                          // keep hand detail readable under the glow
    vec3 hdr = lit + en + bl + wd * .32 + fog * spill_gain;

    // flash
    if (flash > .001){
        vec2 v = px - flash_pos; float r = length(v) / res.y;
        hdr += vec3(1., .82, 1.) * flash * (exp(-r * r * 40.) * 1.6 + exp(-r * 4.) * .25);
        hdr *= 1. + flash * .08;
    }

    // blown-out energy -> white
    float pk = max(hdr.r, max(hdr.g, hdr.b));
    vec3 mapped = shoulder(hdr);
    // only genuinely over-exposed energy bleeds to white (hot core), the rest keeps its colour
    mapped = mix(mapped, vec3(max(mapped.r, max(mapped.g, mapped.b))), smoothstep(3., 12., pk) * .85);
    vec3 col = l2s(mapped);
    // triangular dither against banding in the dark glows
    float n = hash21(gl_FragCoord.xy + fract(time) * 91.7) + hash21(gl_FragCoord.xy * 1.37 + 7.1) - 1.;
    col += n / 255.;
    if (dbg > .5) col = mix(col, vec3(mk), .85);
    if (dbg > 1.5) col = vec3(.5 + d * 40., 0.5) ;
    o = vec4(col, 1.);
}
"""

# --------------------------------------------------------------------------- blit / hud / debug lines
BLIT = HEADER + r"""
in vec2 in_pos;
uniform vec4 rect;      // x0,y0,x1,y1 in NDC
out vec2 v_uv;
void main(){
    v_uv = in_pos * .5 + .5;
    vec2 p = mix(rect.xy, rect.zw, v_uv);
    gl_Position = vec4(p, 0., 1.);
}
"""
BLIT_FS = HEADER + r"""
in vec2 v_uv;
uniform sampler2D tex;
uniform float alpha;
layout(location = 0) out vec4 o;
void main(){ vec4 c = texture(tex, v_uv); o = vec4(c.rgb, c.a * alpha); }
"""
LINES_VS = HEADER + r"""
in vec2 in_pos;
uniform vec2 res;
void main(){ gl_Position = vec4(in_pos / res * 2. - 1., 0., 1.); gl_PointSize = 7.; }
"""
LINES_FS = HEADER + r"""
uniform vec4 color;
layout(location = 0) out vec4 o;
void main(){ o = color; }
"""
