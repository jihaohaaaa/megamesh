const PI: f32 = 3.1415926535897932384626433832795;
const INV_PI: f32 = 1.0 / PI;
const WORKGROUP_SIZE: u32 = 64u;

struct Params {
    input_width: u32,
    input_height: u32,
    face_size: u32,
    sample_count: u32,
    mip_level: u32,
    mip_count: u32,
    distribution: u32,
    dispatch_width: u32,
    lod_bias: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
};

@group(0) @binding(0) var<storage, read> input_pixels: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> output_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> lut_pixels: array<u32>;
@group(0) @binding(3) var<storage, read> params: Params;

// Standard cube-map face layout: inverse of the Vulkan/OpenGL face-selection
// table (Vulkan Table 31 / OpenGL 4.6 Table 8.19), faces ordered +X, -X, +Y,
// -Y, +Z, -Z.  uv = (2*s-1, 2*t-1) is the per-face texel coordinate; the
// returned vec3 is the cube-frame direction that texel represents.
fn uv_to_xyz(face: u32, uv: vec2<f32>) -> vec3<f32> {
    if face == 0u {
        // +X: sc = -rz, tc = -ry
        return vec3<f32>(1.0, -uv.y, -uv.x);
    }
    if face == 1u {
        // -X: sc = +rz, tc = -ry
        return vec3<f32>(-1.0, -uv.y, uv.x);
    }
    if face == 2u {
        // +Y: sc = +rx, tc = +rz
        return vec3<f32>(uv.x, 1.0, uv.y);
    }
    if face == 3u {
        // -Y: sc = +rx, tc = -rz
        return vec3<f32>(uv.x, -1.0, -uv.y);
    }
    if face == 4u {
        // +Z: sc = +rx, tc = -ry
        return vec3<f32>(uv.x, -uv.y, 1.0);
    }
    // -Z: sc = -rx, tc = -ry
    return vec3<f32>(-uv.x, -uv.y, -1.0);
}

// Standard equirectangular reading: u is longitude via atan2(dir.z, dir.x),
// v is latitude with row 0 = +Y (zenith/sky).  Together with the standard
// layout above, this produces exactly the same texel content as the previous
// implementation, which differed from this form only by a Y reflection in
// both stages (M0 = (x, -y, z), M0 * M0 = identity).  Consumers that sample
// this cube with an engine transform such as (x, z, -y) are unaffected.
fn dir_to_uv(dir: vec3<f32>) -> vec2<f32> {
    return vec2<f32>(
        0.5 + 0.5 * atan2(dir.z, dir.x) * INV_PI,
        0.5 - asin(clamp(dir.y, -1.0, 1.0)) * INV_PI,
    );
}

fn sample_panorama(dir: vec3<f32>) -> vec3<f32> {
    let uv = dir_to_uv(normalize(dir));
    let x = clamp(uv.x * f32(params.input_width - 1u), 0.0, f32(params.input_width - 1u));
    let y = clamp(uv.y * f32(params.input_height - 1u), 0.0, f32(params.input_height - 1u));
    let x0 = u32(floor(x));
    let y0 = u32(floor(y));
    let x1 = min(x0 + 1u, params.input_width - 1u);
    let y1 = min(y0 + 1u, params.input_height - 1u);
    let tx = fract(x);
    let ty = fract(y);
    let c00 = input_pixels[y0 * params.input_width + x0].rgb;
    let c10 = input_pixels[y0 * params.input_width + x1].rgb;
    let c01 = input_pixels[y1 * params.input_width + x0].rgb;
    let c11 = input_pixels[y1 * params.input_width + x1].rgb;
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = bits_in;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

fn make_tbn(normal: vec3<f32>) -> mat3x3<f32> {
    var bitangent = vec3<f32>(0.0, 1.0, 0.0);
    let ndot_up = dot(normal, bitangent);
    if 1.0 - abs(ndot_up) <= 0.0000001 {
        if ndot_up > 0.0 {
            bitangent = vec3<f32>(0.0, 0.0, 1.0);
        } else {
            bitangent = vec3<f32>(0.0, 0.0, -1.0);
        }
    }
    let tangent = normalize(cross(bitangent, normal));
    bitangent = cross(normal, tangent);
    return mat3x3<f32>(tangent, bitangent, normal);
}

fn sample_lobe(i: u32, n: u32, normal: vec3<f32>, roughness_in: f32, distribution: u32) -> vec3<f32> {
    let xi = hammersley(i, n);
    let phi = 2.0 * PI * xi.x;
    var cos_theta: f32;
    var sin_theta: f32;
    let roughness = clamp(roughness_in, 0.001, 1.0);

    if distribution == 2u {
        let alpha = roughness * roughness;
        cos_theta = sqrt((1.0 - xi.y) / (1.0 + (alpha * alpha - 1.0) * xi.y));
        sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
    } else if distribution == 3u {
        let alpha = roughness * roughness;
        sin_theta = pow(xi.y, alpha / (2.0 * alpha + 1.0));
        cos_theta = sqrt(max(0.0, 1.0 - sin_theta * sin_theta));
    } else {
        cos_theta = sqrt(1.0 - xi.y);
        sin_theta = sqrt(xi.y);
    }

    let local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    let sample_dir = normalize(make_tbn(normal) * local);
    if distribution == 2u || distribution == 3u {
        return normalize(2.0 * dot(normal, sample_dir) * sample_dir - normal);
    }
    return sample_dir;
}

fn filter_color(normal: vec3<f32>) -> vec3<f32> {
    if params.distribution == 0u {
        return sample_panorama(normal);
    }

    let roughness = select(0.0, f32(params.mip_level) / f32(max(params.mip_count - 1u, 1u)), params.mip_count > 1u);
    var color = vec3<f32>(0.0);
    var weight = 0.0;
    for (var i = 0u; i < params.sample_count; i = i + 1u) {
        let sample_dir = sample_lobe(i, params.sample_count, normal, roughness, params.distribution);
        let ndotl = max(dot(normal, sample_dir), 0.0);
        if ndotl > 0.0 {
            let w = select(ndotl, 1.0, params.distribution == 2u || params.distribution == 3u);
            color = color + sample_panorama(sample_dir) * w;
            weight = weight + w;
        }
    }
    if weight <= 0.0 {
        return vec3<f32>(0.0);
    }
    return color / weight;
}

fn importance_sample_ggx(xi: vec2<f32>, roughness: f32) -> vec3<f32> {
    let alpha = max(roughness * roughness, 0.0001);
    let phi = 2.0 * PI * xi.x;
    let cos_theta = sqrt((1.0 - xi.y) / (1.0 + (alpha * alpha - 1.0) * xi.y));
    let sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
    return vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
}

fn geometry_schlick_ggx(ndot: f32, roughness: f32) -> f32 {
    let k = (roughness * roughness) * 0.5;
    return ndot / max(ndot * (1.0 - k) + k, 0.0001);
}

fn geometry_smith(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
}

fn integrate_ggx_brdf(ndotv_in: f32, roughness: f32) -> vec2<f32> {
    let ndotv = clamp(ndotv_in, 0.001, 1.0);
    let view = vec3<f32>(sqrt(max(0.0, 1.0 - ndotv * ndotv)), 0.0, ndotv);
    var scale = 0.0;
    var bias = 0.0;

    for (var i = 0u; i < params.sample_count; i = i + 1u) {
        let half_vector = importance_sample_ggx(hammersley(i, params.sample_count), roughness);
        let light = normalize(2.0 * dot(view, half_vector) * half_vector - view);
        let ndotl = max(light.z, 0.0);
        let ndoth = max(half_vector.z, 0.0);
        let vdoth = max(dot(view, half_vector), 0.0);
        if ndotl > 0.0 {
            let geometry = geometry_smith(ndotv, ndotl, roughness);
            let geometry_visible = geometry * vdoth / max(ndoth * ndotv, 0.0001);
            let fresnel = pow(1.0 - vdoth, 5.0);
            scale = scale + (1.0 - fresnel) * geometry_visible;
            bias = bias + fresnel * geometry_visible;
        }
    }

    return vec2<f32>(scale, bias) / f32(params.sample_count);
}

fn lut_color(uv: vec2<f32>) -> vec3<f32> {
    let ndotv = clamp(uv.x, 0.0, 1.0);
    let roughness = clamp(uv.y, 0.0, 1.0);
    if params.distribution == 3u {
        return vec3<f32>(roughness, ndotv, roughness * ndotv);
    }
    let ggx = integrate_ggx_brdf(ndotv, roughness);
    return vec3<f32>(ggx.x, ggx.y, 0.0);
}

fn pack_rgb8(color: vec3<f32>) -> u32 {
    let c = clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0;
    return u32(round(c.r)) | (u32(round(c.g)) << 8u) | (u32(round(c.b)) << 16u);
}

@compute @workgroup_size(WORKGROUP_SIZE)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let pixels_per_face = params.face_size * params.face_size;
    let total_pixels = pixels_per_face * 6u;
    let index = id.x + id.y * params.dispatch_width;
    if index >= total_pixels {
        return;
    }

    let face = index / pixels_per_face;
    let local = index - face * pixels_per_face;
    let x = local % params.face_size;
    let y = local / params.face_size;
    let uv = (vec2<f32>(f32(x) + 0.5, f32(y) + 0.5) / f32(params.face_size)) * 2.0 - 1.0;
    let direction = normalize(uv_to_xyz(face, uv));
    output_pixels[index] = vec4<f32>(filter_color(direction), 1.0);

    if (params.distribution == 2u || params.distribution == 3u) && params.mip_level == 0u && face == 0u {
        let lut_uv = vec2<f32>(f32(x) + 0.5, f32(y) + 0.5) / f32(params.face_size);
        lut_pixels[local] = pack_rgb8(lut_color(lut_uv));
    }
}
