// MX_HD marks functions that host code and device code use.
#pragma once
#ifdef __CUDACC__
#define MX_HD __host__ __device__
#else
#define MX_HD
#endif
