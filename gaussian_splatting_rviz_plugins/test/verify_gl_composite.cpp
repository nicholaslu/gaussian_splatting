// Runs gsplat_composite.{vert,frag} on a row of pixels for every conversion in
// composite_test_cases.hpp, headless through EGL, and requires it to agree with
// convertColor(), its CPU reference.

#include <GL/glew.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "composite_test_cases.hpp"

using namespace gaussian_splatting_rviz_plugins;  // NOLINT
using namespace gaussian_splatting_rviz_plugins::verification;  // NOLINT

namespace
{

// A context that still has GLSL 1.20, as Ogre's does.
bool makeContext()
{
  EGLDisplay display = EGL_NO_DISPLAY;
  const auto query_devices = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(
    eglGetProcAddress("eglQueryDevicesEXT"));
  const auto platform_display = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
    eglGetProcAddress("eglGetPlatformDisplayEXT"));
  if (query_devices && platform_display) {
    EGLDeviceEXT devices[8];
    EGLint count = 0;
    if (query_devices(8, devices, &count) && count > 0) {
      display = platform_display(EGL_PLATFORM_DEVICE_EXT, devices[0], nullptr);
    }
  }
  if (display == EGL_NO_DISPLAY) {
    display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  }
  if (display == EGL_NO_DISPLAY || !eglInitialize(display, nullptr, nullptr) ||
    !eglBindAPI(EGL_OPENGL_API))
  {
    return false;
  }
  const EGLint attributes[] = {
    EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 3,
    EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT, EGL_NONE};
  const EGLContext context =
    eglCreateContext(display, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, attributes);
  if (context == EGL_NO_CONTEXT ||
    !eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context))
  {
    return false;
  }
  glewExperimental = GL_TRUE;
  // GLEW built for GLX has no display to query here, but loads GL all the same.
  const GLenum status = glewInit();
  return (status == GLEW_OK || status == GLEW_ERROR_NO_GLX_DISPLAY) && glCreateShader != nullptr;
}

bool attach(GLuint program, GLenum type, const std::string & path)
{
  std::ifstream file(path);
  const std::string source((std::istreambuf_iterator<char>(file)), {});
  const char * text = source.c_str();
  const GLuint shader = glCreateShader(type);
  glShaderSource(shader, 1, &text, nullptr);
  glCompileShader(shader);
  GLint ok = 0;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[4096] = "";
    glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
    std::fprintf(stderr, "%s:\n%s\n", path.c_str(), log);
    return false;
  }
  glAttachShader(program, shader);
  return true;
}

GLuint makeTexture(GLsizei width, const void * data)
{
  GLuint texture = 0;
  glGenTextures(1, &texture);
  glBindTexture(GL_TEXTURE_2D, texture);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, width, 1, 0, GL_RGBA, GL_FLOAT, data);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  return texture;
}

}  // namespace

int main(int argc, char ** argv)
{
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s ogre_media/materials/programs/GLSL\n", argv[0]);
    return 2;
  }
  if (!makeContext()) {
    std::printf("no OpenGL context through EGL; skipped\n");
    return 77;
  }
  const std::string directory = argv[1];
  const GLuint program = glCreateProgram();
  if (!attach(program, GL_VERTEX_SHADER, directory + "/gsplat_composite.vert") ||
    !attach(program, GL_FRAGMENT_SHADER, directory + "/gsplat_composite.frag"))
  {
    return 1;
  }
  glBindAttribLocation(program, 0, "vertex");
  glBindAttribLocation(program, 1, "uv0");
  glLinkProgram(program);
  glUseProgram(program);

  const std::vector<std::array<float, 4>> pixels = compositePixels();
  const GLsizei width = static_cast<GLsizei>(pixels.size());
  const GLuint output = makeTexture(width, nullptr);
  GLuint framebuffer = 0;
  glGenFramebuffers(1, &framebuffer);
  glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, output, 0);
  glDrawBuffer(GL_COLOR_ATTACHMENT0);
  glReadBuffer(GL_COLOR_ATTACHMENT0);
  glViewport(0, 0, width, 1);
  makeTexture(width, pixels.data());

  const auto location = [&](const char * name) {return glGetUniformLocation(program, name);};
  glUniform1i(location("splat_texture"), 0);
  int failures = 0;
  float worst = 0.0f;
  for (const ColorConversion & c : compositeConversions()) {
    glUniform4fv(location("to_bt709_r"), 1, c.to_bt709_r);
    glUniform4fv(location("to_bt709_g"), 1, c.to_bt709_g);
    glUniform4fv(location("to_bt709_b"), 1, c.to_bt709_b);
    glUniform4fv(location("luminance"), 1, c.luminance);
    glUniform1f(location("convert"), c.convert);
    glUniform1f(location("encoding"), c.encoding);
    glUniform1f(location("nits_scale"), c.nits_scale);
    glUniform1f(location("exposure"), c.exposure);
    glUniform1f(location("ceiling"), c.ceiling);
    glUniform1f(location("shoulder"), c.shoulder);
    glUniform1f(location("extended"), c.extended);
    glBegin(GL_TRIANGLES);
    for (int i = 0; i < 3; ++i) {
      const float x = i == 1 ? 3.0f : -1.0f;
      const float y = i == 2 ? 3.0f : -1.0f;
      glVertexAttrib2f(1, 0.5f + 0.5f * x, 0.5f + 0.5f * y);
      glVertexAttrib4f(0, x, y, 0.0f, 1.0f);
    }
    glEnd();
    std::vector<std::array<float, 4>> result(pixels.size());
    glReadPixels(0, 0, width, 1, GL_RGBA, GL_FLOAT, result.data());
    worst = std::max(worst, compareComposite(c, pixels, result, failures));
  }
  const GLenum error = glGetError();
  std::printf(
    "OpenGL composite: %zu pixels, %zu conversions, largest difference %.5f, %d failures, "
    "GL error 0x%x\n", pixels.size(), compositeConversions().size(), worst, failures, error);
  return failures == 0 && error == GL_NO_ERROR ? 0 : 1;
}
