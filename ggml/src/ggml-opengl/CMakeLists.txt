find_package(OpenGL REQUIRED COMPONENTS OpenGL EGL)

ggml_add_backend_library(ggml-opengl
                         ggml-opengl.cpp
                         ../../include/ggml-opengl.h)

target_link_libraries(ggml-opengl PRIVATE OpenGL::GL OpenGL::EGL)
