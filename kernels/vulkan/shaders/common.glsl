// Shared by every Glint Vulkan shader. Float buffers are stored as FT (float16 with -DF16,
// else float32); arithmetic is float32 unless a shader says otherwise.
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#ifdef F16
#define FT float16_t
#define FV4 f16vec4
#else
#define FT float
#define FV4 vec4
#endif
