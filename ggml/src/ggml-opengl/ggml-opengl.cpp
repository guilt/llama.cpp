#ifndef GL_GLEXT_PROTOTYPES
#define GL_GLEXT_PROTOTYPES
#endif

#include "ggml-opengl.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>

#include <algorithm>
#include <cstring>
#include <vector>

#ifndef EGL_PLATFORM_SURFACELESS_MESA
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#endif

namespace {

using gen_framebuffers_t          = void (APIENTRY *)(GLsizei, GLuint *);
using bind_framebuffer_t          = void (APIENTRY *)(GLenum, GLuint);
using framebuffer_texture_2d_t    = void (APIENTRY *)(GLenum, GLenum, GLenum, GLuint, GLint);
using check_framebuffer_status_t  = GLenum (APIENTRY *)(GLenum);
using delete_framebuffers_t       = void (APIENTRY *)(GLsizei, const GLuint *);

struct gl_context {
    EGLDisplay display = EGL_NO_DISPLAY;
    EGLContext context = EGL_NO_CONTEXT;
    EGLSurface surface = EGL_NO_SURFACE;
    EGLConfig  config  = nullptr;

    GLuint program = 0;
    GLuint vbo     = 0;
    GLuint tex_a   = 0;
    GLuint tex_b   = 0;
    GLuint tex_out = 0;
    GLuint fbo     = 0;

    GLint loc_a          = -1;
    GLint loc_b          = -1;
    GLint loc_tex_width  = -1;
    GLint loc_a_height   = -1;
    GLint loc_b_height   = -1;
    GLint loc_k0         = -1;

    gen_framebuffers_t         gen_framebuffers         = nullptr;
    bind_framebuffer_t         bind_framebuffer         = nullptr;
    framebuffer_texture_2d_t   framebuffer_texture_2d   = nullptr;
    check_framebuffer_status_t check_framebuffer_status = nullptr;
    delete_framebuffers_t      delete_framebuffers      = nullptr;

    GLint max_tex      = 0;
    GLint max_viewport = 0;
};

template<typename T>
static T load_proc(const char * name) {
    return reinterpret_cast<T>(eglGetProcAddress(name));
}

static bool gl_has_extension(const char * name) {
    const char * extensions = reinterpret_cast<const char *>(glGetString(GL_EXTENSIONS));
    return extensions != nullptr && std::strstr(extensions, name) != nullptr;
}

static GLuint compile_shader(GLenum type, const char * source) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);

    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (ok != GL_TRUE) {
        char log[4096] = {};
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        GGML_LOG_ERROR("%s: shader compile failed:\n%s\n", __func__, log);
        glDeleteShader(shader);
        return 0;
    }

    return shader;
}

static bool load_framebuffer_functions(gl_context * ctx) {
    ctx->gen_framebuffers         = load_proc<gen_framebuffers_t>("glGenFramebuffers");
    ctx->bind_framebuffer         = load_proc<bind_framebuffer_t>("glBindFramebuffer");
    ctx->framebuffer_texture_2d   = load_proc<framebuffer_texture_2d_t>("glFramebufferTexture2D");
    ctx->check_framebuffer_status = load_proc<check_framebuffer_status_t>("glCheckFramebufferStatus");
    ctx->delete_framebuffers      = load_proc<delete_framebuffers_t>("glDeleteFramebuffers");

    if (ctx->gen_framebuffers == nullptr) {
        ctx->gen_framebuffers         = load_proc<gen_framebuffers_t>("glGenFramebuffersEXT");
        ctx->bind_framebuffer         = load_proc<bind_framebuffer_t>("glBindFramebufferEXT");
        ctx->framebuffer_texture_2d   = load_proc<framebuffer_texture_2d_t>("glFramebufferTexture2DEXT");
        ctx->check_framebuffer_status = load_proc<check_framebuffer_status_t>("glCheckFramebufferStatusEXT");
        ctx->delete_framebuffers      = load_proc<delete_framebuffers_t>("glDeleteFramebuffersEXT");
    }

    return ctx->gen_framebuffers != nullptr &&
           ctx->bind_framebuffer != nullptr &&
           ctx->framebuffer_texture_2d != nullptr &&
           ctx->check_framebuffer_status != nullptr &&
           ctx->delete_framebuffers != nullptr;
}

static bool make_program(gl_context * ctx) {
    static const char * vertex_source = R"(
#version 110
attribute vec2 a_pos;
void main() {
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
)";

    static const char * fragment_source = R"(
#version 110
uniform sampler2D u_a;
uniform sampler2D u_b;
uniform float u_tex_width;
uniform float u_a_height;
uniform float u_b_height;
uniform float u_k0;

void main() {
    vec2 out_pos = floor(gl_FragCoord.xy);
    float sum = 0.0;
    for (int i = 0; i < 64; ++i) {
        float tx = u_k0 + float(i);
        vec4 a = texture2D(u_a, vec2((tx + 0.5) / u_tex_width, (out_pos.x + 0.5) / u_a_height));
        vec4 b = texture2D(u_b, vec2((tx + 0.5) / u_tex_width, (out_pos.y + 0.5) / u_b_height));
        sum += dot(a, b);
    }
    gl_FragColor = vec4(sum, 0.0, 0.0, 1.0);
}
)";

    GLuint vs = compile_shader(GL_VERTEX_SHADER, vertex_source);
    if (vs == 0) {
        return false;
    }

    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fragment_source);
    if (fs == 0) {
        glDeleteShader(vs);
        return false;
    }

    GLuint program = glCreateProgram();
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glBindAttribLocation(program, 0, "a_pos");
    glLinkProgram(program);

    glDeleteShader(vs);
    glDeleteShader(fs);

    GLint ok = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (ok != GL_TRUE) {
        char log[4096] = {};
        glGetProgramInfoLog(program, sizeof(log), nullptr, log);
        GGML_LOG_ERROR("%s: program link failed:\n%s\n", __func__, log);
        glDeleteProgram(program);
        return false;
    }

    ctx->program        = program;
    ctx->loc_a          = glGetUniformLocation(program, "u_a");
    ctx->loc_b          = glGetUniformLocation(program, "u_b");
    ctx->loc_tex_width  = glGetUniformLocation(program, "u_tex_width");
    ctx->loc_a_height   = glGetUniformLocation(program, "u_a_height");
    ctx->loc_b_height   = glGetUniformLocation(program, "u_b_height");
    ctx->loc_k0         = glGetUniformLocation(program, "u_k0");

    return ctx->loc_a >= 0 && ctx->loc_b >= 0 &&
           ctx->loc_tex_width >= 0 && ctx->loc_a_height >= 0 && ctx->loc_b_height >= 0 &&
           ctx->loc_k0 >= 0;
}

static void delete_gl_objects(gl_context * ctx) {
    if (ctx->display == EGL_NO_DISPLAY || ctx->context == EGL_NO_CONTEXT) {
        return;
    }

    eglMakeCurrent(ctx->display, ctx->surface, ctx->surface, ctx->context);

    if (ctx->fbo != 0) {
        ctx->delete_framebuffers(1, &ctx->fbo);
    }
    if (ctx->tex_a != 0) {
        glDeleteTextures(1, &ctx->tex_a);
    }
    if (ctx->tex_b != 0) {
        glDeleteTextures(1, &ctx->tex_b);
    }
    if (ctx->tex_out != 0) {
        glDeleteTextures(1, &ctx->tex_out);
    }
    if (ctx->vbo != 0) {
        glDeleteBuffers(1, &ctx->vbo);
    }
    if (ctx->program != 0) {
        glDeleteProgram(ctx->program);
    }

    eglMakeCurrent(ctx->display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
}

static void destroy_context(gl_context * ctx) {
    delete_gl_objects(ctx);

    if (ctx->display != EGL_NO_DISPLAY) {
        if (ctx->context != EGL_NO_CONTEXT) {
            eglDestroyContext(ctx->display, ctx->context);
        }
        if (ctx->surface != EGL_NO_SURFACE) {
            eglDestroySurface(ctx->display, ctx->surface);
        }
        eglTerminate(ctx->display);
    }

    *ctx = gl_context {};
}

static bool try_display(gl_context * ctx, EGLDisplay display) {
    if (display == EGL_NO_DISPLAY) {
        return false;
    }

    EGLint major = 0;
    EGLint minor = 0;
    if (!eglInitialize(display, &major, &minor)) {
        return false;
    }

    const EGLint config_attributes[] = {
        EGL_SURFACE_TYPE,    EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
        EGL_RED_SIZE,        8,
        EGL_GREEN_SIZE,      8,
        EGL_BLUE_SIZE,       8,
        EGL_ALPHA_SIZE,      8,
        EGL_DEPTH_SIZE,      0,
        EGL_STENCIL_SIZE,    0,
        EGL_NONE,
    };

    EGLConfig config = nullptr;
    EGLint    count  = 0;
    if (!eglChooseConfig(display, config_attributes, &config, 1, &count) || count < 1) {
        eglTerminate(display);
        return false;
    }

    if (!eglBindAPI(EGL_OPENGL_API)) {
        eglTerminate(display);
        return false;
    }

    const EGLint pbuffer_attributes[] = {
        EGL_WIDTH, 16,
        EGL_HEIGHT, 16,
        EGL_NONE,
    };

    EGLSurface surface = eglCreatePbufferSurface(display, config, pbuffer_attributes);
    if (surface == EGL_NO_SURFACE) {
        eglTerminate(display);
        return false;
    }

    EGLContext context = eglCreateContext(display, config, EGL_NO_CONTEXT, nullptr);
    if (context == EGL_NO_CONTEXT) {
        eglDestroySurface(display, surface);
        eglTerminate(display);
        return false;
    }

    if (!eglMakeCurrent(display, surface, surface, context)) {
        eglDestroyContext(display, context);
        eglDestroySurface(display, surface);
        eglTerminate(display);
        return false;
    }

    ctx->display = display;
    ctx->config  = config;
    ctx->surface = surface;
    ctx->context = context;
    return true;
}

static bool create_context(gl_context * ctx) {
    auto query_devices = load_proc<PFNEGLQUERYDEVICESEXTPROC>("eglQueryDevicesEXT");
    auto get_platform  = load_proc<PFNEGLGETPLATFORMDISPLAYEXTPROC>("eglGetPlatformDisplayEXT");
    auto query_string  = load_proc<PFNEGLQUERYDEVICESTRINGEXTPROC>("eglQueryDeviceStringEXT");

    if (query_devices != nullptr && get_platform != nullptr) {
        EGLDeviceEXT devices[16] = {};
        EGLint n_devices = 0;
        if (query_devices(16, devices, &n_devices)) {
            EGLDeviceEXT software = EGL_NO_DEVICE_EXT;
            for (EGLint i = 0; i < n_devices; ++i) {
                const char * extensions = query_string != nullptr
                    ? query_string(devices[i], EGL_EXTENSIONS)
                    : nullptr;
                const bool is_software = extensions != nullptr && std::strstr(extensions, "EGL_MESA_device_software") != nullptr;
                if (is_software) {
                    software = devices[i];
                    continue;
                }

                EGLDisplay display = get_platform(EGL_PLATFORM_DEVICE_EXT, devices[i], nullptr);
                if (try_display(ctx, display)) {
                    return true;
                }
            }

            if (software != EGL_NO_DEVICE_EXT) {
                EGLDisplay display = get_platform(EGL_PLATFORM_DEVICE_EXT, software, nullptr);
                if (try_display(ctx, display)) {
                    return true;
                }
            }
        }
    }

    if (get_platform != nullptr) {
        EGLDisplay display = get_platform(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
        if (try_display(ctx, display)) {
            return true;
        }
    }

    return try_display(ctx, eglGetDisplay(EGL_DEFAULT_DISPLAY));
}

static bool init_gl(gl_context * ctx) {
    if (!create_context(ctx)) {
        GGML_LOG_ERROR("%s: failed to create a headless EGL OpenGL context\n", __func__);
        return false;
    }

    const char * vendor  = reinterpret_cast<const char *>(glGetString(GL_VENDOR));
    const char * renderer = reinterpret_cast<const char *>(glGetString(GL_RENDERER));
    const char * version = reinterpret_cast<const char *>(glGetString(GL_VERSION));
    const char * glsl    = reinterpret_cast<const char *>(glGetString(GL_SHADING_LANGUAGE_VERSION));

    GGML_LOG_INFO("%s: GL_VENDOR=%s GL_RENDERER=%s GL_VERSION=%s GLSL=%s\n",
                  __func__,
                  vendor   != nullptr ? vendor   : "(null)",
                  renderer != nullptr ? renderer : "(null)",
                  version  != nullptr ? version  : "(null)",
                  glsl     != nullptr ? glsl     : "(null)");

    if (glsl == nullptr) {
        GGML_LOG_ERROR("%s: OpenGL shaders are not available\n", __func__);
        destroy_context(ctx);
        return false;
    }

    if (!gl_has_extension("GL_ARB_texture_float")) {
        GGML_LOG_ERROR("%s: GL_ARB_texture_float is required\n", __func__);
        destroy_context(ctx);
        return false;
    }

    if (!load_framebuffer_functions(ctx)) {
        GGML_LOG_ERROR("%s: framebuffer objects are required\n", __func__);
        destroy_context(ctx);
        return false;
    }

    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &ctx->max_tex);

    GLint viewport[2] = { 0, 0 };
    glGetIntegerv(GL_MAX_VIEWPORT_DIMS, viewport);
    ctx->max_viewport = std::min(viewport[0], viewport[1]);

    if (ctx->max_tex <= 0 || ctx->max_viewport <= 0) {
        GGML_LOG_ERROR("%s: invalid OpenGL limits\n", __func__);
        destroy_context(ctx);
        return false;
    }

    if (!make_program(ctx)) {
        destroy_context(ctx);
        return false;
    }

    static const GLfloat quad[] = {
        -1.0f, -1.0f,
         1.0f, -1.0f,
        -1.0f,  1.0f,
         1.0f,  1.0f,
    };

    glGenBuffers(1, &ctx->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, ctx->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);

    glGenTextures(1, &ctx->tex_a);
    glGenTextures(1, &ctx->tex_b);
    glGenTextures(1, &ctx->tex_out);

    for (GLuint tex : { ctx->tex_a, ctx->tex_b, ctx->tex_out }) {
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }

    ctx->gen_framebuffers(1, &ctx->fbo);

    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);

    return true;
}

struct upload_result {
    int64_t groups_padded = 0;
    int64_t chunks        = 0;
};

static upload_result upload_plane(GLuint texture, const ggml_tensor * tensor,
                                  int64_t i02, int64_t i03, int64_t row_start, int64_t k, int64_t rows) {
    upload_result result;

    result.groups_padded = ((k + 3) / 4 + 63) / 64 * 64;
    result.chunks        = result.groups_padded / 64;

    const int64_t row_stride = static_cast<int64_t>(tensor->nb[1]);
    const char * base = static_cast<const char *>(tensor->data)
                      + i02 * static_cast<int64_t>(tensor->nb[2])
                      + i03 * static_cast<int64_t>(tensor->nb[3])
                      + row_start * row_stride;

    const size_t row_values = static_cast<size_t>(result.groups_padded) * 4;
    std::vector<float> data(row_values * static_cast<size_t>(rows), 0.0f);

    if (tensor->type == GGML_TYPE_F32) {
        for (int64_t row = 0; row < rows; ++row) {
            const char * src = base + row * row_stride;
            std::memcpy(data.data() + row * row_values, src, static_cast<size_t>(k) * sizeof(float));
        }
    } else {
        const ggml_type_traits * traits = ggml_get_type_traits(tensor->type);
        GGML_ASSERT(traits->to_float != nullptr);

        for (int64_t row = 0; row < rows; ++row) {
            const char * src = base + row * row_stride;
            traits->to_float(src, data.data() + row * row_values, k);
        }
    }

    glBindTexture(GL_TEXTURE_2D, texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F,
                 static_cast<GLsizei>(result.groups_padded),
                 static_cast<GLsizei>(rows), 0,
                 GL_RGBA, GL_FLOAT, data.data());

    return result;
}

static void compute_mul_mat(gl_context * ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);
    GGML_ASSERT(ne00 == ne10);

    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const int64_t max_side = std::min<int64_t>(ctx->max_tex, ctx->max_viewport);
    const int64_t max_area = 4 * 1024 * 1024;

    int64_t tile_w = std::min<int64_t>(ne0, max_side);
    int64_t tile_h = std::min<int64_t>(ne1, std::max<int64_t>(1, max_area / std::max<int64_t>(tile_w, 1)));
    tile_h = std::min(tile_h, max_side);

    std::vector<float> tile;
    std::vector<float> readback;

    for (int64_t i13 = 0; i13 < ne13; ++i13) {
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            const int64_t i03 = i13 / r3;
            const int64_t i02 = i12 / r2;

            for (int64_t x0 = 0; x0 < ne0; x0 += tile_w) {
                const int64_t tw = std::min(tile_w, ne0 - x0);

                const upload_result up_a = upload_plane(ctx->tex_a, src0, i02, i03, x0, ne00, tw);
                const int64_t groups_padded = up_a.groups_padded;
                const int64_t chunks        = up_a.chunks;

                for (int64_t y0 = 0; y0 < ne1; y0 += tile_h) {
                    const int64_t th = std::min(tile_h, ne1 - y0);

                    const upload_result up_b = upload_plane(ctx->tex_b, src1, i12, i13, y0, ne10, th);
                    GGML_ASSERT(up_a.groups_padded == up_b.groups_padded);

                    tile.assign(static_cast<size_t>(tw * th), 0.0f);
                    readback.resize(static_cast<size_t>(tw * th) * 4);

                    glBindTexture(GL_TEXTURE_2D, ctx->tex_out);
                    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F,
                                 static_cast<GLsizei>(tw), static_cast<GLsizei>(th), 0,
                                 GL_RGBA, GL_FLOAT, nullptr);

                    ctx->bind_framebuffer(GL_FRAMEBUFFER, ctx->fbo);
                    ctx->framebuffer_texture_2d(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ctx->tex_out, 0);
                    if (ctx->check_framebuffer_status(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
                        GGML_ABORT("%s: incomplete framebuffer\n", __func__);
                    }

                    glViewport(0, 0, static_cast<GLsizei>(tw), static_cast<GLsizei>(th));
                    glUseProgram(ctx->program);
                    glUniform1i(ctx->loc_a, 0);
                    glUniform1i(ctx->loc_b, 1);
                    glUniform1f(ctx->loc_tex_width, static_cast<GLfloat>(groups_padded));
                    glUniform1f(ctx->loc_a_height, static_cast<GLfloat>(tw));
                    glUniform1f(ctx->loc_b_height, static_cast<GLfloat>(th));

                    glActiveTexture(GL_TEXTURE0);
                    glBindTexture(GL_TEXTURE_2D, ctx->tex_a);
                    glActiveTexture(GL_TEXTURE1);
                    glBindTexture(GL_TEXTURE_2D, ctx->tex_b);

                    glBindBuffer(GL_ARRAY_BUFFER, ctx->vbo);
                    glEnableVertexAttribArray(0);
                    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, nullptr);

                    for (int64_t chunk = 0; chunk < chunks; ++chunk) {
                        glUniform1f(ctx->loc_k0, static_cast<GLfloat>(chunk * 64));
                        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                        glReadPixels(0, 0, static_cast<GLsizei>(tw), static_cast<GLsizei>(th),
                                     GL_RGBA, GL_FLOAT, readback.data());

                        for (int64_t i = 0; i < tw * th; ++i) {
                            tile[static_cast<size_t>(i)] += readback[static_cast<size_t>(i) * 4];
                        }
                    }

                    for (int64_t y = 0; y < th; ++y) {
                        char * dst_row = static_cast<char *>(dst->data)
                                       + i12 * static_cast<int64_t>(dst->nb[2])
                                       + i13 * static_cast<int64_t>(dst->nb[3])
                                       + (y0 + y) * static_cast<int64_t>(dst->nb[1]);

                        for (int64_t x = 0; x < tw; ++x) {
                            float * out = reinterpret_cast<float *>(dst_row + (x0 + x) * static_cast<int64_t>(dst->nb[0]));
                            *out = tile[static_cast<size_t>(y * tw + x)];
                        }
                    }
                }
            }
        }
    }

    ctx->bind_framebuffer(GL_FRAMEBUFFER, 0);
    glUseProgram(0);
    glActiveTexture(GL_TEXTURE0);
}

} // namespace

struct ggml_backend_opengl_context {
    gl_context gl;
};

static const char * ggml_backend_opengl_name(ggml_backend_t backend) {
    GGML_UNUSED(backend);
    return "OPENGL";
}

static void ggml_backend_opengl_free(ggml_backend_t backend) {
    auto * ctx = static_cast<ggml_backend_opengl_context *>(backend->context);
    destroy_context(&ctx->gl);
    delete ctx;
    delete backend;
}

static enum ggml_status ggml_backend_opengl_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    auto * ctx = static_cast<ggml_backend_opengl_context *>(backend->context);

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_tensor * node = cgraph->nodes[i];

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        switch (node->op) {
            case GGML_OP_MUL_MAT:
                compute_mul_mat(&ctx->gl, node);
                break;

            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
                break;

            default:
                GGML_ABORT("%s: unsupported op %s\n", __func__, ggml_op_desc(node));
        }
    }

    return GGML_STATUS_SUCCESS;
}

static ggml_guid_t ggml_backend_opengl_guid() {
    static ggml_guid guid = { 0x9f, 0x24, 0x7b, 0x0d, 0xc3, 0x42, 0x4a, 0xde, 0x9e, 0x71, 0x33, 0x0a, 0x16, 0x50, 0x92, 0x6c };
    return &guid;
}

static ggml_backend_t ggml_backend_opengl_init(void) {
    auto * ctx = new ggml_backend_opengl_context;

    if (!init_gl(&ctx->gl)) {
        delete ctx;
        return nullptr;
    }

    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_opengl_guid(),
        /* .iface   = */ {},
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_opengl_reg(), 0),
        /* .context = */ ctx,
    };

    backend->iface.get_name       = ggml_backend_opengl_name;
    backend->iface.free           = ggml_backend_opengl_free;
    backend->iface.graph_compute  = ggml_backend_opengl_graph_compute;

    return backend;
}

static const char * ggml_backend_opengl_device_get_name(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "OPENGL0";
}

static const char * ggml_backend_opengl_device_get_description(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return "OpenGL (headless EGL, GLSL 1.10)";
}

static void ggml_backend_opengl_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_UNUSED(dev);
    *free  = 0;
    *total = 0;
}

static enum ggml_backend_dev_type ggml_backend_opengl_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_opengl_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = ggml_backend_opengl_device_get_name(dev);
    props->description = ggml_backend_opengl_device_get_description(dev);
    props->type        = ggml_backend_opengl_device_get_type(dev);
    ggml_backend_opengl_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                = */ false,
        /* .host_buffer          = */ false,
        /* .buffer_from_host_ptr = */ true,
        /* .events               = */ false,
        /* .mmap_support         = */ true,
    };
}

static ggml_backend_t ggml_backend_opengl_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(dev);
    GGML_UNUSED(params);
    return ggml_backend_opengl_init();
}

static ggml_backend_buffer_type_t ggml_backend_opengl_device_get_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cpu_buffer_type();
}

static ggml_backend_buffer_t ggml_backend_opengl_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_UNUSED(dev);
    GGML_UNUSED(max_tensor_size);
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

static bool ggml_backend_opengl_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;

        case GGML_OP_MUL_MAT:
            if (src0 == nullptr || src1 == nullptr) {
                return false;
            }
            if (src1->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
                return false;
            }
            if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(op)) {
                return false;
            }
            if (src0->ne[0] != src1->ne[0] || op->ne[0] != src0->ne[1] || op->ne[1] != src1->ne[1]) {
                return false;
            }
            if (src0->ne[2] <= 0 || src0->ne[3] <= 0 || src1->ne[2] <= 0 || src1->ne[3] <= 0) {
                return false;
            }
            if (src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) {
                return false;
            }
            if (src0->type != GGML_TYPE_F32) {
                const ggml_type_traits * traits = ggml_get_type_traits(src0->type);
                if (traits->to_float == nullptr || src0->ne[0] % ggml_blck_size(src0->type) != 0) {
                    return false;
                }
            }
            return true;

        default:
            return false;
    }
}

static bool ggml_backend_opengl_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    return ggml_backend_buft_is_host(buft);
}

static const ggml_backend_device_i ggml_backend_opengl_device_i = {
    /* .get_name             = */ ggml_backend_opengl_device_get_name,
    /* .get_description      = */ ggml_backend_opengl_device_get_description,
    /* .get_memory           = */ ggml_backend_opengl_device_get_memory,
    /* .get_type             = */ ggml_backend_opengl_device_get_type,
    /* .get_props            = */ ggml_backend_opengl_device_get_props,
    /* .init_backend         = */ ggml_backend_opengl_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_opengl_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ ggml_backend_opengl_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_opengl_device_supports_op,
    /* .supports_buft        = */ ggml_backend_opengl_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static const char * ggml_backend_opengl_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return "OpenGL";
}

static size_t ggml_backend_opengl_reg_get_device_count(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return 1;
}

static ggml_backend_dev_t ggml_backend_opengl_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(index == 0);
    GGML_UNUSED(index);

    static ggml_backend_device device = {
        /* .iface   = */ ggml_backend_opengl_device_i,
        /* .reg     = */ nullptr,
        /* .context = */ nullptr,
    };
    device.reg = reg;
    return &device;
}

static const ggml_backend_reg_i ggml_backend_opengl_reg_i = {
    /* .get_name         = */ ggml_backend_opengl_reg_get_name,
    /* .get_device_count = */ ggml_backend_opengl_reg_get_device_count,
    /* .get_device       = */ ggml_backend_opengl_reg_get_device,
    /* .get_proc_address = */ nullptr,
};

ggml_backend_reg_t ggml_backend_opengl_reg(void) {
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_opengl_reg_i,
        /* .context     = */ nullptr,
    };
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_opengl_reg)
